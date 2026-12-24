#include "drex/execution/weight_prep.hpp"

#include "drex/common/mmap_file.hpp"
#include "drex/kernels/cpu/tile/compact_panels.hpp"
#include "drex/models/model_base.hpp"
#include "drex/profiler/workload.hpp"
#include "drex/tuner/joint_tuner.hpp"
#include "drex/tuner/strategy.hpp"
#include "drex/tuner/strategy_store.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <map>
#include <new>
#include <set>

namespace drex {
namespace {

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Layouts that were faster on every machine measured so far; used when nothing can be measured
bool packed_by_default(WeightFormat f) { return tile::compact_format(f) != WeightFormat::Empty; }

std::size_t packed_size(const QuantLinearWeight& w, WeightFormat layout) {
    const QuantLinearWeight p(layout, nullptr, (w.rows + 15) / 16 * 16, w.cols);
    return p.rows * p.row_bytes();
}

constexpr double kChooseSeconds  = 1.5;                        // per format
constexpr double kConfirmSeconds = 1.5;
constexpr std::size_t kReserveBytes = std::size_t{512} << 20;  // stays free for KV cache and working memory

} // namespace

const void* PreparedWeights::resolve_hook(void* ctx, const void* weight, std::size_t, const RuntimePlanner&, void*) {
    const auto* models = static_cast<PreparedWeights* const*>(ctx);
    const auto& w = *static_cast<const QuantLinearWeight*>(weight);
    for (std::size_t i = 0; i < kModels; ++i)
        if (models[i] != nullptr)
            if (const QuantLinearWeight& p = models[i]->resolve(w); &p != &w) return &p;
    return weight;
}

WeightFormat PreparedWeights::alternative(WeightFormat f, std::size_t cols) {
    if (const WeightFormat c = tile::compact_format(f); c != WeightFormat::Empty) {
        const tile::CompactKernel* k = tile::compact_kernel();
        if (k != nullptr && k->run(c) != nullptr && cols % tile::compact_cols(c) == 0) return c;
        if (tile::compact_cols(c) != 32) return WeightFormat::Empty;
    }
    if (cols % 32 != 0) return WeightFormat::Empty;
#if defined(__AVX512VNNI__)
    const bool q8 = true, q4 = true;                           // 512-bit kernels in pack_b.hpp
#else
    const tile::Int8PanelKernel* k = tile::int8_panel_kernel();
    const bool q8 = k != nullptr && k->q8 != nullptr, q4 = k != nullptr && k->q4 != nullptr;
#endif
    if (f == WeightFormat::GGUF_Q8_0 && q8) return WeightFormat::Q8_VNNI4;
    if (f == WeightFormat::GGUF_Q4_0 && q4) return WeightFormat::Q4_VNNI4;
    return WeightFormat::Empty;
}

void PreparedWeights::add(const QuantLinearWeight& source, QuantLinearWeight packed) {
    if (2 * (used_ + 1) > table_.size()) {
        std::vector<Entry> old = std::move(table_);
        table_.assign(std::max<std::size_t>(64, old.size() * 2), {});
        used_ = 0;
        for (Entry& e : old) if (e.source != nullptr) { QuantLinearWeight key = e.packed; key.ptr = e.source; add(key, e.packed); }
    }
    std::size_t i = slot(source.ptr);
    while (table_[i].source != nullptr) i = (i + 1) & (table_.size() - 1);
    table_[i] = {source.ptr, packed};
    ++used_;
}

void PreparedWeights::drop(WeightFormat layout) {
    std::vector<Entry> keep;
    for (const Entry& e : table_) if (e.source != nullptr && e.packed.format != layout) keep.push_back(e);
    std::erase_if(arena_, [&](const numa::LargePageBuffer& b) {
        return std::any_of(table_.begin(), table_.end(), [&](const Entry& e) { return e.packed.ptr == b.data() && e.packed.format == layout; });
    });
    table_.clear();
    used_ = 0;
    for (const Entry& e : keep) { QuantLinearWeight key = e.packed; key.ptr = e.source; add(key, e.packed); }
}

void PreparedWeights::pack(const Item& item, WeightFormat layout, ThreadPool& pool) {
    const QuantLinearWeight& w = *item.weight;
    if (&resolve(w) != &w) return;                             // shared or already done
    QuantLinearWeight p = convert_and_pack_weight(w, layout, true, arena_, &pool);
    if (p.format != layout) return;
    add(w, p);
    setup_counters().packs.fetch_add(1, std::memory_order_relaxed);
}

// File layout or packed for one format, on enough of the model's matrices that they do not fit in the cache
PreparedWeights::Choice PreparedWeights::choose(IModel& model, const RuntimePlanner& planner, ThreadPool& pool, const Options& opt, WeightFormat format) {
    Choice c{format, format, {}, 0.0};
    std::vector<const Item*> mine;
    for (const Item& i : items_) if (i.weight->format == format) mine.push_back(&i);
    const WeightFormat packed = alternative(format, mine.front()->weight->cols);
    const auto fallback = [&](const char* why) { c.why = why; if (packed_by_default(format)) c.layout = packed; return c; };

    strategy::ModelWorkload work = model.describe_workload();
    std::erase_if(work.ops, [&](const strategy::OperatorShape& o) { return o.fmt != format; });
    if (opt.mode == strategy::TuneMode::Off || work.ops.empty()) return fallback("not measured");

    // Whole layers from the start of the model; the LM head comes with the last one
    const std::size_t want = std::clamp<std::size_t>(2 * planner.hw().l3_bytes, std::size_t{32} << 20, std::size_t{192} << 20);
    std::size_t bytes = 0, layers = 0;
    std::set<std::size_t> seen;
    for (const Item* i : mine) {
        if (bytes >= want && !seen.contains(i->layer)) break;
        seen.insert(i->layer);
        layers = seen.size();
        bytes += i->weight->rows * i->weight->row_bytes();
        pack(*i, packed, pool);
    }
    std::erase_if(work.ops, [&](const strategy::OperatorShape& o) { return o.last_token_only && layers < work.layers; });
    if (work.ops.empty()) return fallback("not measured");

    const std::size_t batch = std::clamp<std::size_t>(opt.tuning.prompt_tokens, 32, 128);
    const double prompts = static_cast<double>(std::max<std::size_t>(1, opt.tuning.prompt_tokens)) / static_cast<double>(batch);
    const double tokens = static_cast<double>(std::max<std::size_t>(1, opt.tuning.expected_decode_steps));
    const auto request = [&](std::size_t which) { // time of these operators in one expected request
        enabled_ = which == 1;
        double s = 0.0;
        for (const strategy::OperatorShape& op : work.ops) {
            const std::size_t n = std::min(op.per_forward, layers);
            const double all = static_cast<double>(op.per_forward);
            s += tokens * model.time_operator(op, 0, n, planner, pool) * all / static_cast<double>(n);
            if (!op.last_token_only) s += prompts * model.time_operator(op, 0, 1, planner, pool, batch) * all;
        }
        enabled_ = true;
        return s / (tokens + prompts); // the search compares samples with the time that is left: keep it near the real duration
    };
    (void)request(0); // reads the file and warms up; not counted
    (void)request(1);
    const double stop = seconds() + kChooseSeconds;
    // Compact panels keep their place unless the file layout is clearly faster: this measures single tokens and long prompts,
    // and with 2 to 31 rows (short prompts, decode batches, speculative checks) panels are several times faster.
    const std::size_t keep = tile::is_compact(packed) ? 1 : 0;
    const std::vector<strategy::KernelCandidate> cands{{{}, keep == 1 ? "packed" : "file", true}, {{}, keep == 1 ? "file" : "packed", true}};
    const strategy::JointSearchResult r = strategy::joint_search(cands, [&](std::size_t i) { return request(i ^ keep); }, [&] { return stop - seconds(); });
    if (!r.completed) return fallback("not enough time to measure");
    const double file_s = r.median_s[keep], packed_s = r.median_s[keep ^ 1];
    c.gain = file_s > 0.0 ? 1.0 - packed_s / file_s : 0.0;
    c.layout = (r.winner ^ keep) == 1 ? packed : format;
    c.why = "measured";
    return c;
}

// The chosen layouts against the file layout on real forward passes. False = the file layout is faster.
bool PreparedWeights::confirm(IModel& model, const RuntimePlanner& planner, ThreadPool& pool, double& gain) {
    const strategy::ModelWorkload work = model.describe_workload();
    const std::size_t vocab = std::max<std::size_t>(2, model.vocab_size());
    std::vector<std::size_t> prompt(std::min<std::size_t>(48, std::max<std::size_t>(1, work.max_seq_len / 2)));
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 7919 + 1) % vocab;
    const auto run = [&](bool packed) {
        enabled_ = packed;
        model.reset();
        const double t0 = seconds();
        auto tok = model.prefill(prompt, SamplingParams{}, planner, pool);
        for (int i = 0; tok && i < 6 && model.kv_seq_len() + 1 < work.max_seq_len; ++i) tok = model.decode_next(*tok, SamplingParams{}, planner, pool);
        const double s = seconds() - t0;
        enabled_ = true;
        model.reset();
        return tok ? s : 0.0;
    };
    if (run(true) <= 0.0 || run(false) <= 0.0) return true;    // nothing to compare with
    std::vector<double> gains;
    const double stop = seconds() + kConfirmSeconds;
    for (int i = 0; i < 7 && (i < 3 || seconds() < stop); ++i) {
        const double first = run(i % 2 == 0), second = run(i % 2 != 0);
        const double packed = i % 2 == 0 ? first : second, file = i % 2 == 0 ? second : first;
        if (packed > 0.0 && file > 0.0) gains.push_back(1.0 - packed / file);
    }
    gain = strategy::median_of(gains);
    return gain > -0.02;
}

void PreparedWeights::prepare(IModel& model, const RuntimePlanner& planner, ThreadPool& pool, const Options& opt) {
    clear();
    try {
        prepare_or_throw(model, planner, pool, opt);
    } catch (const std::bad_alloc&) { // the model still runs from its own weights
        clear();
        report_.note = "out of memory while packing weights: using the file layout";
    }
}

void PreparedWeights::prepare_or_throw(IModel& model, const RuntimePlanner& planner, ThreadPool& pool, const Options& opt) {
    cpu_only_ = opt.cpu_only;
    model.for_each_weight([&](const QuantLinearWeight& w, std::size_t layer, WeightUse use) {
        if (!w.valid()) return;
        if (use == WeightUse::Lookup) others_.push_back(w);
        else items_.push_back({&w, layer});
    });
    // Formats with a choice, and the memory their packed copies need
    std::map<WeightFormat, std::size_t> formats;
    for (const Item& i : items_)
        if (const WeightFormat a = alternative(i.weight->format, i.weight->cols); a != WeightFormat::Empty && i.weight->pack_nr == 0)
            formats[i.weight->format] += packed_size(*i.weight, a);
    if (formats.empty()) return;

    // Stored answer of an earlier start
    const double t0 = seconds();
    strategy::ModelWorkload work = model.describe_workload();
    const ProfileFingerprint live = HardwareProfile::live_fingerprint();
    strategy::Fingerprint id;
    id.add(live.cpu_model).add(live.isa_name).add(compiled_isa()).add(static_cast<std::uint64_t>(pool.num_workers())).add(strategy::workload_fingerprint(work))
      .add(static_cast<std::uint64_t>(opt.tuning.expected_decode_steps)).add(static_cast<std::uint64_t>(opt.tuning.prompt_tokens));
    const std::string key = id.hex() + "-layout";
    const strategy::StrategyStore store(opt.tuning.cache_dir.empty() ? strategy::StrategyStore::default_root() : opt.tuning.cache_dir);
    const bool persistent = opt.mode != strategy::TuneMode::Off && !store.root().empty();
    std::map<std::string, bool> known;
    if (persistent && opt.mode != strategy::TuneMode::Quick && opt.mode != strategy::TuneMode::Deep)
        if (const auto doc = store.load_document("models", key); doc && doc->is_object())
            if (const auto* rev = doc->get("kernel_revision"); rev && rev->is_int() && rev->as_int() == strategy::kKernelRevision)
                if (const auto* packed = doc->get("packed"); packed && packed->is_object())
                    for (const auto& [name, v] : packed->as_object()) if (v.is_bool()) known[name] = v.as_bool();

    std::size_t room = opt.ram_limit;
    if (room == 0) { const std::size_t ram = available_ram_bytes(); room = ram == 0 ? static_cast<std::size_t>(-1) : ram > kReserveBytes ? ram - kReserveBytes : 0; }
    bool measured = false;
    for (const auto& [format, bytes] : formats) {
        const std::string name = weight_format_profile_key(format);
        Choice c{format, format, {}, 0.0};
        if (bytes > room) {
            c.why = "not enough free memory for a packed copy";
            report_.note = c.why + " of the " + name + " weights: using the file layout";
        } else if (const auto it = known.find(name); it != known.end()) {
            c.why = "stored";
            if (it->second) c.layout = alternative(format, 256);
        } else {
            c = choose(model, planner, pool, opt, format);
            measured |= c.why == "measured";
        }
        if (c.layout == format) drop(alternative(format, 256)); // samples of the comparison
        else room -= std::min(room, bytes);
        report_.choices.push_back(std::move(c));
    }
    report_.choose_s = seconds() - t0;

    const double t1 = seconds();
    for (const Item& i : items_)
        for (const Choice& c : report_.choices)
            if (c.layout != c.format && i.weight->format == c.format && alternative(c.format, i.weight->cols) == c.layout) pack(i, c.layout, pool);
    report_.pack_s = seconds() - t1;

    // One look at the whole model. Only without accelerators: otherwise this would time the default placement.
    if (measured && used_ > 0 && cpu_only_) {
        const double t2 = seconds();
        double gain = 0.0;
        if (!confirm(model, planner, pool, gain)) {
            for (Choice& c : report_.choices) if (c.layout != c.format) { drop(c.layout); c.layout = c.format; c.why = "slower on the whole model"; }
        }
        report_.choose_s += seconds() - t2;
    }
    if (measured && persistent) {
        json::Object packed, doc;
        for (const Choice& c : report_.choices)
            if (c.why == "measured" || c.why == "stored" || c.why == "slower on the whole model") packed[weight_format_profile_key(c.format)] = json::Value(c.layout != c.format);
        doc["kernel_revision"] = json::Value(static_cast<std::int64_t>(strategy::kKernelRevision));
        doc["packed"] = json::Value(std::move(packed));
        (void)store.save_document("models", key, json::Value(std::move(doc)));
    }
    for (const Item& i : items_) {
        const QuantLinearWeight& p = resolve(*i.weight);
        const std::size_t source = i.weight->rows * i.weight->row_bytes();
        if (&p == i.weight) report_.in_place_bytes += source;
        else { report_.packed_bytes += (p.rows + p.pack_nr - 1) / p.pack_nr * p.pack_nr * p.row_bytes(); report_.replaced_bytes += source; }
    }
}

void PreparedWeights::settle(const IModel& model, ThreadPool& pool, bool cpu_reads) {
    const double t0 = seconds();
    struct Range { const std::uint8_t* p; std::size_t bytes; };
    std::vector<Range> read, done;
    // A table that is also a packed matrix (tied embeddings) is only read one row per token: those pages come back on demand
    if (cpu_reads)
        for (const QuantLinearWeight& w : others_)
            if (w.pack_nr == 0 && &resolve(w) == &w) read.push_back({w.ptr, w.rows * w.row_bytes()});
    for (const Item& i : items_) {
        const Range r{i.weight->ptr, i.weight->pack_nr > 0 ? 0 : i.weight->rows * i.weight->row_bytes()};
        if (r.bytes == 0) continue;
        if (&resolve(*i.weight) == i.weight) { if (cpu_reads) read.push_back(r); }
        else if (cpu_only_ && model.maps_file(r.p, r.bytes)) done.push_back(r); // ordinary memory would lose its contents
    }
    for (const Range& r : done) release_file_pages(r.p, r.bytes);
    // Reading everything only helps when it fits
    std::size_t total = 0;
    for (const Range& r : read) total += r.bytes;
    if (const std::size_t ram = available_ram_bytes(); total > 0 && (ram == 0 || total < ram))
        for (const Range& r : read)
            pool.parallel_for((r.bytes + 4095) / 4096, 64, 0, [&](std::size_t a, std::size_t b, std::size_t) {
                unsigned sum = 0;
                for (std::size_t i = a; i < b; ++i) sum += *static_cast<const volatile std::uint8_t*>(r.p + i * 4096);
                static std::atomic<unsigned> sink{0};
                sink.fetch_add(sum, std::memory_order_relaxed);
            });
    report_.settle_s = seconds() - t0;
}

} // namespace drex
