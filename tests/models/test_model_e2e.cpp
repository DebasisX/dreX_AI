// Portable end-to-end model correctness runner (C++ only, no Python): runs on laptops, servers, Android (adb
// push + run), Raspberry Pi and under QEMU. Compares DREX against the HuggingFace FP32 oracle fixtures written by
// tests/models/build_reference_models.py.
//
// One test case per (family, variant). Configuration via environment (used by tests/devices/*):
//   DREX_E2E_FAMILIES  comma list (default: all fixtures)
//   DREX_E2E_FORMATS   GGUF formats to run (default: all present; "none" disables GGUF)
//   DREX_E2E_DTYPES    on-load runtime dtypes for the HF checkpoint (default "bf16,q8_0,q4_0")
//   DREX_E2E_KV        extra KV-cache dtypes to check on the bf16 variant (default "int8,fp8,q4_0")
//   DREX_E2E_PACK_B    0/1 force Pack-B (Android "Peak Mode") for all variants (default: unset = library default)
//   DREX_E2E_MAX_BATCH batch used for the batch-consistency check (default 2)
#include "common/drex_test.hpp"

#include "drex/loader/json_lite.hpp"
#include "drex/runtime/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <set>
#include <sstream>

using namespace drex;
namespace fs = std::filesystem;

namespace {

std::vector<std::string> env_list(const char* name, const std::string& def) {
    const char* e = std::getenv(name);
    std::string v = e ? e : def;
    std::vector<std::string> out;
    std::stringstream ss(v);
    for (std::string item; std::getline(ss, item, ',');) if (!item.empty()) out.push_back(item);
    return out;
}

struct Tol { double min_cos, max_rel, min_argmax; std::size_t min_greedy; double greedy_amb; };
Tol tier(const std::string& name, const json::Value& meta) {
    Tol t{0.995, 0.10, 0.85, 6, 0.05};
    if (name == "gguf") t = {0.990, 0.15, 0.80, 6, 0.15};
    if (name == "q8_0") t = {0.990, 0.15, 0.75, 4, 0.30};
    if (name == "q4_0") t = {0.700, 0.80, 0.30, 1, 1.00};
    // Quantised KV caches are lossy by design (oracle keeps FP32 K/V): sanity bounds per storage type
    if (name == "kv_int8") t = {0.990, 0.15, 0.75, 4, 0.30};
    if (name == "kv_fp8")  t = {0.960, 0.30, 0.60, 2, 0.60};
    if (name == "kv_q4_0") t = {0.700, 0.90, 0.00, 0, 1.00}; // informational: 4-bit K/V is very lossy on tiny models
    if (const auto* qb = meta.get("quant_baseline"); qb && qb->is_object()) {
        if (const auto* b = qb->get(name); b && b->is_object()) {
            const double slack = name == "q8_0" ? 0.01 : 0.08;
            t.min_cos = std::min(t.min_cos, b->get("min_cos")->as_double(1.0) - slack);
            t.min_argmax = std::min(t.min_argmax, std::max(0.0, b->get("argmax_rate")->as_double(1.0) - 0.25));
        }
    }
    return t;
}

std::vector<std::size_t> as_ids(const json::Value* v) {
    std::vector<std::size_t> o;
    if (v && v->is_array()) for (const auto& x : v->as_array()) o.push_back(x.as_size());
    return o;
}
std::vector<double> as_dbl(const json::Value* v) {
    std::vector<double> o;
    if (v && v->is_array()) for (const auto& x : v->as_array()) o.push_back(x.as_double(0.0));
    return o;
}

struct Variant {
    std::string family, label;
    fs::path fixture, model;
    WeightFormat dtype = WeightFormat::Empty;
    KvCacheDtype kv = KvCacheDtype::BF16;
    int pack_b = -1;
    std::string tier_name;
    std::string logits_file;
    std::vector<std::size_t> greedy;
    std::vector<double> margins;
    double noise_floor = 1.0;  // oracle self-sensitivity (fixture "noise_floor_cos"), GGUF variants only
};

void run_variant(drex_test::Ctx& t, const Variant& v, const json::Value& meta) {
    const std::size_t V = meta.get("vocab")->as_size();
    const auto prompt = as_ids(meta.get("prompt"));
    const auto prefix = as_ids(meta.get("prefix_lens"));
    std::vector<float> ref(prefix.size() * V);
    {
        std::ifstream f(v.fixture / v.logits_file, std::ios::binary);
        if (!f) t.skip("missing oracle logits " + v.logits_file);
        f.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(float)));
    }
    const std::size_t max_b = std::max<std::size_t>(2, env_list("DREX_E2E_MAX_BATCH", "2").empty() ? 2 :
                                                     std::stoul(env_list("DREX_E2E_MAX_BATCH", "2")[0]));
    RuntimeOptions opts;
    opts.max_seq_len = 128;
    opts.max_batch_size = max_b;
    opts.runtime_quant = v.dtype;
    opts.kv_dtype = v.kv;
    opts.hw_mask = hal::kMaskCPU;
    opts.enable_hetero = false;
    if (v.pack_b >= 0) opts.pack_b = v.pack_b != 0;
    DrexRuntime rt(opts);
    auto st = rt.load_model(v.model);
    if (!t.expect(st.has_value(), "load_model: " + (st ? std::string() : st.error().message))) return;
    if (!t.expect(rt.vocab_size() == V, "vocab_size")) return;

    const Tol tol = tier(v.tier_name, meta);
    std::vector<double> coss, rels;
    int agree = 0, considered = 0;
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        rt.reset();
        auto lg = rt.forward_logits(std::span<const std::size_t>(prompt.data(), prefix[i]));
        if (!t.expect(lg.has_value(), "forward_logits")) return;
        const float* r = ref.data() + i * V;
        double dot = 0, nr = 0, ng = 0, nd = 0;
        for (std::size_t k = 0; k < V; ++k) {
            dot += double(r[k]) * (*lg)[k]; nr += double(r[k]) * r[k]; ng += double((*lg)[k]) * (*lg)[k];
            nd += (double(r[k]) - (*lg)[k]) * (double(r[k]) - (*lg)[k]);
        }
        coss.push_back(dot / std::sqrt(nr * ng + 1e-30));
        rels.push_back(std::sqrt(nd / (nr + 1e-30)));
        std::vector<float> srt(r, r + V);
        std::nth_element(srt.begin(), srt.end() - 2, srt.end());
        const float top1 = *std::max_element(r, r + V), top2 = srt[V - 2];
        double mean = 0, var = 0;
        for (std::size_t k = 0; k < V; ++k) mean += r[k];
        mean /= V;
        for (std::size_t k = 0; k < V; ++k) var += (r[k] - mean) * (r[k] - mean);
        if (top1 - top2 > 0.05 * std::sqrt(var / V)) {
            ++considered;
            agree += (std::max_element(r, r + V) - r) == (std::max_element(lg->begin(), lg->end()) - lg->begin());
        }
    }
    bool is_moe = false;
    for (const auto& tg : meta.get("tags")->as_array()) is_moe |= tg.as_string() == "moe";
    Tol eff = tol;
    if (v.tier_name == "gguf" && v.noise_floor < 1.0) {
        // widen to twice the oracle's own measured sensitivity to activation-sized noise (build_reference_models.py)
        eff.min_cos = std::min(eff.min_cos, 1.0 - 2.0 * (1.0 - v.noise_floor));
        eff.max_rel = std::max(eff.max_rel, 2.0 * std::sqrt(2.0 * (1.0 - v.noise_floor)));
        // an ill-conditioned oracle (floor < 0.99) flips near-tied argmaxes under rounding noise alone
        if (v.noise_floor < 0.99) eff.min_argmax = std::min(eff.min_argmax, 0.6);
    }
    if (is_moe && coss.size() > 2) {
        // Random-weight routers have near-tied experts; BF16 / Q8 activation noise may legitimately select the other
        // expert at a position. Allow one outlier prefix for BF16, and a looser tier once weights are quantised.
        const auto w = std::min_element(coss.begin(), coss.end()) - coss.begin();
        if (coss[w] >= 0.95) { coss.erase(coss.begin() + w); rels.erase(rels.begin() + w); }
        if (v.tier_name != "bf16") eff = {std::min(tol.min_cos, 0.85), std::max(tol.max_rel, 0.55), std::min(tol.min_argmax, 0.5), 2, tol.greedy_amb};
    }
    const double min_cos = *std::min_element(coss.begin(), coss.end());
    const double max_rel = *std::max_element(rels.begin(), rels.end());
    std::ostringstream os;
    os << "cos=" << min_cos << " rel=" << max_rel << " argmax=" << agree << "/" << considered;
    t.expect(min_cos >= eff.min_cos && max_rel <= eff.max_rel, "logits vs oracle: " + os.str());
    t.expect(considered == 0 || double(agree) / considered >= eff.min_argmax, "argmax agreement: " + os.str());

    const auto gp = as_ids(meta.get("greedy_prompt"));
    SamplingParams greedy_sp;
    greedy_sp.temperature = 0.0f;
    rt.reset();
    auto out = rt.generate(gp, v.greedy.size(), greedy_sp);
    if (!t.expect(out.has_value(), "generate")) return;
    std::size_t match = 0;
    while (match < out->size() && match < v.greedy.size() && (*out)[match] == v.greedy[match]) ++match;
    std::size_t unamb = v.margins.size();
    for (std::size_t i = 0; i < v.margins.size(); ++i) if (v.margins[i] < tol.greedy_amb) { unamb = i; break; }
    const std::size_t need = std::min({eff.min_greedy, v.greedy.size(), unamb});
    t.expect(match >= need, "greedy tokens match oracle for " + std::to_string(match) + "/" +
                                std::to_string(v.greedy.size()) + " (need " + std::to_string(need) + ")");

    // batch: B=max_b decode must reproduce B=1 decode. Quantised weights ("gguf" tier) run the same integer / per-row
    // kernels at any batch size, so their greedy decode must be bit-identical for all 12 tokens. BF16/F32 weights use
    // different (faster) GEMV vs GEMM kernels, so they only need to agree up to the first ambiguous oracle step.
    const bool strict_batch = v.tier_name == "gguf";
    const std::size_t batch_new = strict_batch ? 12 : 6;
    std::vector<std::vector<std::size_t>> prompts(max_b);
    std::vector<std::span<const std::size_t>> spans;
    for (std::size_t b = 0; b < max_b; ++b) {
        prompts[b] = (b == 0) ? gp : std::vector<std::size_t>(prompt.begin() + b, prompt.begin() + b + 6);
        spans.emplace_back(prompts[b]);
    }
    rt.reset();
    auto bb = rt.generate_batch(spans, batch_new, greedy_sp);
    rt.reset();
    auto b1 = rt.generate_batch(std::span<const std::span<const std::size_t>>(spans.data(), 1), batch_new, greedy_sp);
    if (t.expect(bb.has_value() && b1.has_value(), "generate_batch")) {
        const std::size_t n_cmp = strict_batch ? std::min((*bb)[0].size(), (*b1)[0].size())
                                               : std::max<std::size_t>(1, std::min<std::size_t>(6, unamb));
        t.expect(std::equal((*bb)[0].begin(), (*bb)[0].begin() + n_cmp, (*b1)[0].begin()),
                 "B=" + std::to_string(max_b) + " decode reproduces B=1 decode (first " + std::to_string(n_cmp) + " tokens)");
    }

    // lossless speculative decoding (n-gram prompt lookup) must equal greedy decoding where supported
    if (rt.model() && rt.model()->supports_speculative() && v.kv == KvCacheDtype::BF16) {
        rt.reset();
        auto plain = rt.generate(gp, 10, greedy_sp);
        rt.reset();
        auto spec = rt.generate_speculative(gp, 10, greedy_sp, SpeculativeParams{true, 4});
        if (t.expect(plain.has_value() && spec.has_value(), "generate_speculative")) {
            std::size_t n = std::min(plain->size(), spec->size());
            const std::size_t n_cmp = std::min<std::size_t>(n, std::max<std::size_t>(1, unamb));
            t.expect(std::equal(plain->begin(), plain->begin() + n_cmp, spec->begin()),
                     "speculative decoding is lossless (first " + std::to_string(n_cmp) + " tokens)");
        }
    }
    t.note(os.str() + " greedy=" + std::to_string(match) + "/" + std::to_string(v.greedy.size()));
}

} // namespace

int main(int argc, char** argv) {
    const fs::path root = drex_test::fixture_dir("models");
    std::vector<fs::path> fams;
    if (fs::exists(root)) {
        for (const auto& d : fs::directory_iterator(root)) if (fs::exists(d.path() / "ref.json")) fams.push_back(d.path());
    }
    std::sort(fams.begin(), fams.end());
    const auto fam_filter = env_list("DREX_E2E_FAMILIES", "");
    const auto fmt_filter = env_list("DREX_E2E_FORMATS", "");
    auto dtypes = env_list("DREX_E2E_DTYPES", "bf16,q8_0,q4_0");
    if (dtypes.size() == 1 && dtypes[0] == "none") dtypes.clear();
    auto kvs = env_list("DREX_E2E_KV", "int8,fp8,q4_0");
    if (kvs.size() == 1 && kvs[0] == "none") kvs.clear();
    const auto pack_env = env_list("DREX_E2E_PACK_B", "");
    const int pack_b = pack_env.empty() ? -1 : std::stoi(pack_env[0]);
    static std::vector<json::Value> metas;
    metas.reserve(fams.size());
    for (const auto& fx : fams) {
        const std::string fam = fx.filename().string();
        if (!fam_filter.empty() && std::find(fam_filter.begin(), fam_filter.end(), fam) == fam_filter.end()) continue;
        std::ifstream f(fx / "ref.json");
        std::stringstream ss;
        ss << f.rdbuf();
        auto parsed = json::parse(ss.str());
        if (!parsed) continue;
        metas.push_back(std::move(*parsed));
        const json::Value* meta = &metas.back();
        auto add = [&](Variant v) {
            const std::string name = "e2e_" + v.family + "__" + v.label;
            drex_test::registry().push_back({name, "models," + v.family, [v, meta](drex_test::Ctx& t) { run_variant(t, v, *meta); }});
        };
        const auto base_greedy = as_ids(meta->get("greedy"));
        const auto base_margins = as_dbl(meta->get("greedy_margins"));
        for (const auto& d : dtypes) {
            // on-load Q8_0 / Q4_0 (and Q8_VNNI4) use exact-weight oracles (DREX conversion is bit-exact with
            // llama.cpp's reference quantiser); float formats compare against the unquantised oracle.
            const std::string onload_key = (d == "q8_vnni4") ? "q8_0" : d;
            const json::Value* ol = meta->get("onload") ? meta->get("onload")->get(onload_key) : nullptr;
            Variant v{fam, "hf_" + d, fx, fx / "hf", parse_weight_format(d), KvCacheDtype::BF16, pack_b,
                      ol ? "gguf" : (d == "bf16" || d == "f32" || d == "bf16_vnni2" ? "bf16" : (d.rfind("q4", 0) == 0 ? "q4_0" : "q8_0")),
                      ol ? ol->get("logits")->as_string() : "ref_logits.bin",
                      ol ? as_ids(ol->get("greedy")) : base_greedy, ol ? as_dbl(ol->get("greedy_margins")) : base_margins};
            if (d == "q8_vnni4" && v.pack_b < 0) v.pack_b = 1;
            add(v);
        }
        for (const auto& kv : kvs) {
            KvCacheDtype kd = kv == "int8" ? KvCacheDtype::INT8 : kv == "fp8" ? KvCacheDtype::FP8_E4M3 :
                              kv == "q4_0" ? KvCacheDtype::Q4_0 : KvCacheDtype::BF16;
            if (kd == KvCacheDtype::BF16) continue;
            add(Variant{fam, "hf_bf16_kv_" + kv, fx, fx / "hf", WeightFormat::BF16, kd, pack_b, "kv_" + kv,
                        "ref_logits.bin", base_greedy, base_margins});
        }
        if (const auto* g = meta->get("gguf"); g && g->is_object() &&
            !(fmt_filter.size() == 1 && fmt_filter[0] == "none")) {
            for (const auto& [qn, info] : g->as_object()) {
                if (!info.get("file")) continue;
                if (!fmt_filter.empty() && std::find(fmt_filter.begin(), fmt_filter.end(), qn) == fmt_filter.end()) continue;
                Variant gv{fam, std::string(pack_b == 1 ? "gguf_packb_" : "gguf_") + qn, fx, fx / info.get("file")->as_string(),
                           WeightFormat::Empty, KvCacheDtype::BF16, pack_b, (qn == "f32" || qn == "f16" || qn == "bf16") ? "bf16" : "gguf",
                           info.get("logits")->as_string(), as_ids(info.get("greedy")), as_dbl(info.get("greedy_margins"))};
                if (const auto* nf = info.get("noise_floor_cos")) gv.noise_floor = nf->as_double(1.0);
                add(gv);
            }
        }
    }
    if (drex_test::registry().empty()) {
        std::cout << "[SKIP] no model fixtures under " << root << " (run tests/models/build_reference_models.py)\n";
        return 0;
    }
    return drex_test::run_all(argc, argv, "DREX models end-to-end (vs HuggingFace oracle)");
}
