#pragma once

#include "drex/common/numa_mem.hpp"
#include "drex/common/setup_work.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/planner/planner.hpp"
#include "drex/tuner/strategy_manager.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace drex {

class IModel;

// ============================================================================
// Everything the CPU kernels need from a model's weights, made ready while the model loads
//
//   choose()   for every weight format with an alternative layout: file layout or packed? Measured on the model's own
//              matrices (prompt and single token, weighted by the expected request) and stored per machine and model.
//   pack()     builds the packed copies, one matrix after the other, with every thread, in memory with large pages.
//   settle()   reads the weights that stay in the file into memory, and gives back the file pages that packed copies replace.
//
// The model keeps its original weights, so accelerators still see the file layout. CPU operators look a weight up in an
// immutable table: no lock, no allocation and no packing while a request runs.
// ============================================================================
class PreparedWeights {
public:
    struct Options {
        strategy::TuneMode     mode = strategy::TuneMode::Auto;
        strategy::TuneOptions  tuning;                 // expected request, cache directory
        bool                   cpu_only = true;        // no accelerator reads the file layout
        std::size_t            ram_limit = 0;          // bytes the packed copies may use (0 = what is free now)
    };
    struct Choice {
        WeightFormat format = WeightFormat::Empty, layout = WeightFormat::Empty; // layout == format: stays in the file layout
        std::string  why;
        double       gain = 0.0;                       // measured time reduction of the expected request
    };
    struct Report {
        std::vector<Choice> choices;
        std::size_t packed_bytes = 0, replaced_bytes = 0, in_place_bytes = 0;
        double choose_s = 0.0, pack_s = 0.0, settle_s = 0.0;
        std::string note;                              // set when something did not go as planned
    };

    PreparedWeights() = default;
    PreparedWeights(PreparedWeights&&) = default;
    PreparedWeights& operator=(PreparedWeights&&) = default;

    // `planner` must resolve weights through this object (see resolve_hook) before this is called
    void prepare(IModel& model, const RuntimePlanner& planner, ThreadPool& pool, const Options& opt);
    // After the placement is known. `cpu_reads` = CPU operators will read the weights
    void settle(const IModel& model, ThreadPool& pool, bool cpu_reads);

    // The packed copy of `w`, or `w` itself
    const QuantLinearWeight& resolve(const QuantLinearWeight& w) const noexcept {
        if (table_.empty() || !enabled_) return w;
        for (std::size_t i = slot(w.ptr);; i = (i + 1) & (table_.size() - 1)) {
            const Entry& e = table_[i];
            if (e.source == nullptr) return w;
            if (e.source == w.ptr && e.packed.rows == w.rows && e.packed.cols == w.cols) return e.packed;
        }
    }
    // For RuntimePlanner::set_cpu_vnni_hook; `ctx` is an array of kModels pointers (model, draft model), either may be null
    static constexpr std::size_t kModels = 2;
    static const void* resolve_hook(void* ctx, const void* weight, std::size_t M, const RuntimePlanner&, void* pool);

    void clear() { *this = PreparedWeights{}; }
    const Report& report() const noexcept { return report_; }
    bool empty() const noexcept { return table_.empty(); }

    // The other layout that CPU kernels of this machine can use for `f`, or Empty
    static WeightFormat alternative(WeightFormat f, std::size_t cols);

private:
    struct Entry { const std::uint8_t* source = nullptr; QuantLinearWeight packed; };
    struct Item { const QuantLinearWeight* weight; std::size_t layer; };

    static std::size_t hash(const std::uint8_t* p) noexcept { return static_cast<std::size_t>((reinterpret_cast<std::uintptr_t>(p) >> 5) * 0x9E3779B97F4A7C15ull >> 20); }
    std::size_t slot(const std::uint8_t* p) const noexcept { return hash(p) & (table_.size() - 1); }
    void add(const QuantLinearWeight& source, QuantLinearWeight packed);
    void prepare_or_throw(IModel& model, const RuntimePlanner& planner, ThreadPool& pool, const Options& opt);
    void pack(const Item& item, WeightFormat layout, ThreadPool& pool);
    void drop(WeightFormat format);
    Choice choose(IModel& model, const RuntimePlanner& planner, ThreadPool& pool, const Options& opt, WeightFormat format);
    bool confirm(IModel& model, const RuntimePlanner& planner, ThreadPool& pool, double& gain);

    std::vector<Entry> table_;   // open addressing, a power of two, at most half full
    std::size_t used_ = 0;
    bool enabled_ = true;        // false only while the original layout is being timed
    std::vector<numa::LargePageBuffer> arena_;
    std::vector<Item> items_;
    std::vector<QuantLinearWeight> others_; // read by the model but never packed (embedding table)
    bool cpu_only_ = true;
    Report report_;
};

} // namespace drex
