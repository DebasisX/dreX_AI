#pragma once

#include "drex/profiler/hw_profile.hpp"
#include "drex/profiler/profile_records.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace drex { class ThreadPool; }

namespace drex::probes {

// ============================================================================
// True CPU ceilings, independent of the engine's own kernels
//
// A ceiling measured with a product kernel drops when that kernel is slow, so the kernel then looks
// efficient. These probes run bare instruction loops (inline assembly): the result is a property of the
// core, and "kernel / ceiling" is a real efficiency.
// ============================================================================

// One multiply-accumulate instruction on one core
struct ComputePeak {
    std::string isa;              // "avx512f", "avx512_bf16", "amx_int8", ...
    std::string instruction;      // "vfmadd231ps zmm"
    std::string dtype;            // "f32", "bf16", "f16", "int8": the operands it multiplies
    double      ops_per_instr = 0.0;  // multiplies + additions
    double      latency       = 0.0;  // cycles, accumulator input to output
    double      per_cycle     = 0.0;  // instructions per cycle with enough independent accumulators
    double      ghz           = 0.0;  // clock while this instruction class runs
    Measurement one_thread;           // G op/s
    Measurement all_threads;          // G op/s, every worker at once

    // Independent accumulators a kernel needs before latency stops limiting it
    std::size_t min_accumulators() const noexcept;
};

struct MemoryPeak {
    std::string level;            // "l1", "l2", "llc", "dram"
    std::string op;               // "read", "write", "copy"
    std::size_t threads = 1, streams = 1, bytes_per_thread = 0;
    bool        huge_pages = false;
    Measurement gbps;             // copy counts bytes read + bytes written
};

struct PeakOptions {
    int    samples   = 7;
    double sample_ms = 4.0;
    std::size_t dram_bytes = 0;   // working set for DRAM; 0 = from the cache sizes
};

bool cpu_peak_supported() noexcept;   // false when this compiler / architecture has no probes

std::vector<ComputePeak> measure_compute_peaks(const HardwareProfile& hw, ThreadPool& pool, const PeakOptions& o = {});
std::vector<MemoryPeak>  measure_memory_peaks(const HardwareProfile& hw, ThreadPool& pool, const PeakOptions& o = {});

// Best rate among the instructions that can multiply `dtype` operands (0 = none measured)
double best_compute_peak(const std::vector<ComputePeak>& peaks, const std::string& dtype, bool all_threads) noexcept;

} // namespace drex::probes
