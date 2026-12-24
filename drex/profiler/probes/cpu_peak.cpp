#include "drex/profiler/probes/cpu_peak.hpp"

#include "drex/common/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#  define DREX_PROBE_X86 1
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
#  define DREX_PROBE_ARM 1
#endif

#if defined(__linux__)
#  include <sys/mman.h>
#endif
#if defined(DREX_PROBE_X86)
#  include <cpuid.h>
#  if defined(__linux__)
#    include <sys/syscall.h>
#    include <unistd.h>
#  endif
#endif
#if defined(DREX_PROBE_ARM) && defined(__linux__)
#  include <asm/hwcap.h>
#  include <sys/auxv.h>
#endif

namespace drex::probes {

std::size_t ComputePeak::min_accumulators() const noexcept {
    return static_cast<std::size_t>(std::max(1.0, std::ceil(latency * per_cycle - 0.25)));
}

double best_compute_peak(const std::vector<ComputePeak>& peaks, const std::string& dtype, bool all_threads) noexcept {
    double best = 0.0;
    for (const auto& p : peaks)
        if (p.dtype == dtype) best = std::max(best, (all_threads ? p.all_threads : p.one_thread).median);
    return best;
}

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) noexcept { return std::chrono::duration<double>(Clock::now() - t).count(); }

// Runs `iters` loop iterations; each executes `count` instructions of the class
using LoopFn = void (*)(std::uint64_t iters);

struct InstrProbe {
    const char* isa;
    const char* name;
    const char* dtype;
    double      ops;
    LoopFn      chain;            // one accumulator: exposes latency
    int         chain_count;
    LoopFn      wide;             // many accumulators: exposes throughput
    int         wide_count;
    LoopFn      clocked;          // `wide` plus a chain of dependent 1-cycle additions that takes longer
    int         clocked_cycles;   // length of that chain = cycles per iteration
};

#if defined(DREX_PROBE_X86)

// The clock comes from additions that depend on each other: register-register add takes one cycle on every
// x86 and ARM core. (With an immediate operand it can be eliminated at rename.)
// 1 KB of ordinary numbers in every type the probes multiply (about 0.001 as F32 and BF16, 0.8 as F16)
const void* operands() {
    struct alignas(64) Table { std::uint16_t v[512]; };
    static const Table t = [] { Table x; for (int i = 0; i < 512; ++i) x.v[i] = static_cast<std::uint16_t>(0x3A80 + i * 37 % 128 + ((i & 2) << 14)); return x; }();
    return t.v;
}

#define DREX_REGS12 "0,1,2,3,4,5,6,7,8,9,10,11"
#define DREX_CLOB16 "xmm0","xmm1","xmm2","xmm3","xmm4","xmm5","xmm6","xmm7","xmm8","xmm9","xmm10","xmm11", \
                    "xmm12","xmm13","xmm14","xmm15"

#define DREX_YSRC "%%ymm14,%%ymm15"
#define DREX_ZSRC "%%zmm14,%%zmm15"
// Sources hold ordinary values: with zeros the core draws less power and clocks higher than any real kernel.
// Registers 0-11 give 12 independent chains, enough for latency 4-6 at two instructions per cycle.
#define DREX_VEC_PROBE(fn, W, regs, srcs, op, extra)                                                         \
    void fn(std::uint64_t n) {                                                                               \
        std::uint64_t a = 1, b = 1;                                                                          \
        __asm__ volatile("vzeroall\n vmovups (%[v]),%%" W "mm14\n vmovups (%[v]),%%" W "mm15\n .p2align 5\n1:\n"                                                       \
                         ".irp r," regs "\n " op " " srcs ",%%" W "mm\\r\n .endr\n" extra                    \
                         "dec %[n]\n jnz 1b\n vzeroupper\n"                                                  \
                         : [n] "+r"(n), [a] "+r"(a) : [b] "r"(b), [v] "r"(operands()) : "cc", "memory", DREX_CLOB16);                       \
    }
#define DREX_VEC(tag, W, srcs, op)                                                                           \
    DREX_VEC_PROBE(tag##_chain, W, "0,0,0,0,0,0,0,0", srcs, op, "")                                          \
    DREX_VEC_PROBE(tag##_wide, W, DREX_REGS12, srcs, op, "")                                                 \
    DREX_VEC_PROBE(tag##_clocked, W, DREX_REGS12, srcs, op, ".rept 32\n add %[b],%[a]\n .endr\n")

DREX_VEC(fma_ymm,      "y", DREX_YSRC, "vfmadd231ps")
DREX_VEC(dpbusd_ymm,   "y", DREX_YSRC, "%{vex%} vpdpbusd")
DREX_VEC(fma_zmm,      "z", DREX_ZSRC, "vfmadd231ps")
DREX_VEC(fmaph_zmm,    "z", DREX_ZSRC, "vfmadd231ph")
DREX_VEC(dpbf16_zmm,   "z", DREX_ZSRC, "vdpbf16ps")
DREX_VEC(dpbusd_zmm,   "z", DREX_ZSRC, "vpdpbusd")

struct alignas(64) TileCfg {
    std::uint8_t palette = 1, start = 0, rsv[14]{};
    std::uint16_t colsb[16]{};
    std::uint8_t rows[16]{};
};
TileCfg full_tiles() {
    TileCfg c;
    for (int i = 0; i < 8; ++i) { c.colsb[i] = 64; c.rows[i] = 16; }
    return c;
}
// Four accumulators (tmm0-3), two A tiles, two B tiles: the register budget of a 2x2 kernel
#define DREX_TILE_PROBE(fn, body)                                                                            \
    void fn(std::uint64_t n) {                                                                               \
        const TileCfg cfg = full_tiles();                                                                    \
        TileCfg saved;  /* kernels remember the configuration they loaded: put it back */                    \
        std::uint64_t a = 1, b = 1;                                                                          \
        __asm__ volatile("sttilecfg %[o]\n ldtilecfg %[c]\n .irp r,0,1,2,3,4,5,6,7\n tilezero %%tmm\\r\n .endr\n"  \
                         ".irp r,4,5,6,7\n tileloadd (%[v],%[l],1),%%tmm\\r\n .endr\n"             \
                         ".p2align 5\n1:\n" body "dec %[n]\n jnz 1b\n ldtilecfg %[o]\n"                         \
                         : [n] "+r"(n), [a] "+r"(a), [o] "+m"(saved) : [c] "m"(cfg), [b] "r"(b), [v] "r"(operands()), [l] "r"(std::int64_t{64}) : "cc", "memory");                      \
    }
#define DREX_TILE_WIDE(op) op " %%tmm6,%%tmm4,%%tmm0\n" op " %%tmm7,%%tmm4,%%tmm1\n"                         \
                           op " %%tmm6,%%tmm5,%%tmm2\n" op " %%tmm7,%%tmm5,%%tmm3\n"
#define DREX_TILE(tag, op)                                                                                   \
    DREX_TILE_PROBE(tag##_chain, op " %%tmm6,%%tmm4,%%tmm0\n" op " %%tmm6,%%tmm4,%%tmm0\n")                  \
    DREX_TILE_PROBE(tag##_wide, DREX_TILE_WIDE(op))                                                          \
    DREX_TILE_PROBE(tag##_clocked, DREX_TILE_WIDE(op) ".rept 160\n add %[b],%[a]\n .endr\n")
DREX_TILE(amx_bf16, "tdpbf16ps")
DREX_TILE(amx_int8, "tdpbusd")

bool amx_allowed() {
#  if defined(__linux__)
    return syscall(SYS_arch_prctl, 0x1023 /* ARCH_REQ_XCOMP_PERM */, 18 /* XTILEDATA */) == 0;
#  else
    return true;
#  endif
}
bool has_fp16() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && (d & (1u << 23)) != 0;
}

std::vector<InstrProbe> probes_for(const HardwareProfile& hw) {
    std::vector<InstrProbe> v;
    if (hw.has_avx2 && hw.has_fma) v.push_back({"avx2_fma", "vfmadd231ps ymm", "f32", 16, fma_ymm_chain, 8, fma_ymm_wide, 12, fma_ymm_clocked, 32});
    if (hw.has_avx_vnni)    v.push_back({"avx_vnni", "vpdpbusd ymm", "int8", 64, dpbusd_ymm_chain, 8, dpbusd_ymm_wide, 12, dpbusd_ymm_clocked, 32});
    if (hw.has_avx512f)     v.push_back({"avx512f", "vfmadd231ps zmm", "f32", 32, fma_zmm_chain, 8, fma_zmm_wide, 12, fma_zmm_clocked, 32});
    if (hw.has_avx512f && has_fp16())
                            v.push_back({"avx512_fp16", "vfmadd231ph zmm", "f16", 64, fmaph_zmm_chain, 8, fmaph_zmm_wide, 12, fmaph_zmm_clocked, 32});
    if (hw.has_avx512_bf16) v.push_back({"avx512_bf16", "vdpbf16ps zmm", "bf16", 64, dpbf16_zmm_chain, 8, dpbf16_zmm_wide, 12, dpbf16_zmm_clocked, 32});
    if (hw.has_avx512_vnni) v.push_back({"avx512_vnni", "vpdpbusd zmm", "int8", 128, dpbusd_zmm_chain, 8, dpbusd_zmm_wide, 12, dpbusd_zmm_clocked, 32});
    if (hw.has_amx_tile && (hw.has_amx_bf16 || hw.has_amx_int8) && amx_allowed()) {
        // One tile operation: 16 x 16 results, 64 bytes of K (32 BF16 or 64 INT8), multiply + add
        if (hw.has_amx_bf16) v.push_back({"amx_bf16", "tdpbf16ps", "bf16", 16384, amx_bf16_chain, 2, amx_bf16_wide, 4, amx_bf16_clocked, 160});
        if (hw.has_amx_int8) v.push_back({"amx_int8", "tdpbusd", "int8", 32768, amx_int8_chain, 2, amx_int8_wide, 4, amx_int8_clocked, 160});
    }
    return v;
}

#elif defined(DREX_PROBE_ARM)

#define DREX_NEON_PROBE(fn, ext, regs, op, T, S, extra)                                                      \
    void fn(std::uint64_t n) {                                                                               \
        std::uint64_t a = 1, b = 1;                                                                          \
        __asm__ volatile(ext ".irp r,0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23,24,25,26,27,30,31\n"            \
                         " movi v\\r\\().2d,#0\n .endr\n .p2align 5\n1:\n"                                   \
                         ".irp r," regs "\n " op " v\\r\\()." T ",v30." S ",v31." S "\n .endr\n" extra       \
                         "subs %[n],%[n],#1\n b.ne 1b\n"                                                     \
                         : [n] "+r"(n), [a] "+r"(a) : [b] "r"(b) : "cc", "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18",  \
                           "v19","v20","v21","v22","v23","v24","v25","v26","v27","v30","v31");               \
    }
#define DREX_NEON20 "0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23,24,25,26,27"
#define DREX_NEON(tag, ext, op, T, S)                                                                        \
    DREX_NEON_PROBE(tag##_chain, ext, "0,0,0,0,0,0,0,0", op, T, S, "")                                         \
    DREX_NEON_PROBE(tag##_wide, ext, DREX_NEON20, op, T, S, "")                                              \
    DREX_NEON_PROBE(tag##_clocked, ext, DREX_NEON20, op, T, S, ".rept 40\n add %[a],%[a],%[b]\n .endr\n")
DREX_NEON(fmla_q,   "", "fmla", "4s", "4s")
DREX_NEON(sdot_q,   ".arch armv8.2-a+dotprod\n", "sdot", "4s", "16b")
DREX_NEON(smmla_q,  ".arch armv8.6-a+i8mm\n", "smmla", "4s", "16b")
DREX_NEON(bfmmla_q, ".arch armv8.6-a+bf16\n", "bfmmla", "4s", "8h")

std::vector<InstrProbe> probes_for(const HardwareProfile& hw) {
    std::vector<InstrProbe> v;
    v.push_back({"neon", "fmla 4s", "f32", 8, fmla_q_chain, 8, fmla_q_wide, 20, fmla_q_clocked, 40});
    if (hw.has_neon_dotprod) v.push_back({"neon_dotprod", "sdot 4s", "int8", 32, sdot_q_chain, 8, sdot_q_wide, 20, sdot_q_clocked, 40});
    if (hw.has_neon_i8mm)    v.push_back({"neon_i8mm", "smmla 4s", "int8", 64, smmla_q_chain, 8, smmla_q_wide, 20, smmla_q_clocked, 40});
    if (hw.has_neon_bf16)    v.push_back({"neon_bf16", "bfmmla 4s", "bf16", 32, bfmmla_q_chain, 8, bfmmla_q_wide, 20, bfmmla_q_clocked, 40});
    return v;
}

#else
std::vector<InstrProbe> probes_for(const HardwareProfile&) { return {}; }
#endif

std::uint64_t iters_for(LoopFn fn, double seconds) {
    std::uint64_t n = 1024;
    for (;;) {
        const auto t = Clock::now();
        fn(n);
        const double s = since(t);
        if (s >= seconds * 0.2) return std::max<std::uint64_t>(1, static_cast<std::uint64_t>(static_cast<double>(n) * seconds / s));
        n *= 4;
    }
}

double rate(LoopFn fn, std::uint64_t iters, int count) { // instructions per second
    const auto t = Clock::now();
    fn(iters);
    return static_cast<double>(iters) * count / since(t);
}

} // namespace

bool cpu_peak_supported() noexcept {
#if defined(DREX_PROBE_X86) || defined(DREX_PROBE_ARM)
    return true;
#else
    return false;
#endif
}

std::vector<ComputePeak> measure_compute_peaks(const HardwareProfile& hw, ThreadPool& pool, const PeakOptions& o) {
    std::vector<ComputePeak> out;
    const double seconds = o.sample_ms * 1e-3;
    const std::size_t nt = std::max<std::size_t>(1, pool.num_workers());
    const auto mid = [](std::vector<double> v) { return Measurement::of(std::move(v)).median; };

    for (const InstrProbe& p : probes_for(hw)) {
        ComputePeak r;
        r.isa = p.isa; r.instruction = p.name; r.dtype = p.dtype; r.ops_per_instr = p.ops;
        const std::uint64_t n_wide = iters_for(p.wide, seconds), n_chain = iters_for(p.chain, seconds / 4);
        const std::uint64_t n_clk  = iters_for(p.clocked, seconds / 4);

        // The clock is measured with the same heavy instructions in flight: cores slow down for them
        std::vector<double> wide, lat, tput, ghz;
        for (int i = 0; i < o.samples; ++i) {
            const double w  = rate(p.wide, n_wide, p.wide_count);
            const double hz = rate(p.clocked, n_clk, p.clocked_cycles);
            const double c  = rate(p.chain, n_chain, p.chain_count);
            wide.push_back(w * p.ops / 1e9);
            tput.push_back(w / hz);
            lat.push_back(hz / c);
            ghz.push_back(hz / 1e9);
        }
        r.one_thread = Measurement::of(wide);
        r.per_cycle = mid(tput); r.latency = mid(lat); r.ghz = mid(ghz);

        std::vector<double> all;
        for (int i = 0; i < o.samples; ++i) {
            // Sum of each worker's own rate: P- and E-cores finish the same loop at different times
            std::vector<double> rates(nt, 0.0);
            pool.parallel_workers(nt, [&](std::size_t wid, std::size_t) { rates[wid] = rate(p.wide, n_wide, p.wide_count); });
            double sum = 0.0;
            for (double x : rates) sum += x;
            all.push_back(sum * p.ops / 1e9);
        }
        r.all_threads = Measurement::of(all);
        out.push_back(std::move(r));
    }
    return out;
}

// ----------------------------------------------------------------------------
// Memory
// ----------------------------------------------------------------------------
namespace {

#if defined(DREX_PROBE_X86)
#define DREX_MEM_LOOP(name, W, step, body)                                                                   \
    void name(std::uint8_t* d, const std::uint8_t* s, std::size_t bytes) {                                   \
        std::size_t i = 0;                                                                                   \
        __asm__ volatile("vpxor %%xmm0,%%xmm0,%%xmm0\n .p2align 5\n1:\n" body                                \
                         "add $" step ",%[i]\n cmp %[e],%[i]\n jb 1b\n vzeroupper\n"                         \
                         : [i] "+r"(i) : [s] "r"(s), [d] "r"(d), [e] "r"(bytes)                              \
                         : "cc", "memory", "xmm0","xmm1","xmm2","xmm3","xmm4");                              \
    }
DREX_MEM_LOOP(read_z, "z", "256", "vmovups (%[s],%[i]),%%zmm1\n vmovups 64(%[s],%[i]),%%zmm2\n"
                                  "vmovups 128(%[s],%[i]),%%zmm3\n vmovups 192(%[s],%[i]),%%zmm4\n")
DREX_MEM_LOOP(write_z, "z", "256", "vmovaps %%zmm0,(%[d],%[i])\n vmovaps %%zmm0,64(%[d],%[i])\n"
                                   "vmovaps %%zmm0,128(%[d],%[i])\n vmovaps %%zmm0,192(%[d],%[i])\n")
DREX_MEM_LOOP(copy_z, "z", "128", "vmovups (%[s],%[i]),%%zmm1\n vmovups 64(%[s],%[i]),%%zmm2\n"
                                  "vmovaps %%zmm1,(%[d],%[i])\n vmovaps %%zmm2,64(%[d],%[i])\n")
DREX_MEM_LOOP(read_y, "y", "128", "vmovups (%[s],%[i]),%%ymm1\n vmovups 32(%[s],%[i]),%%ymm2\n"
                                  "vmovups 64(%[s],%[i]),%%ymm3\n vmovups 96(%[s],%[i]),%%ymm4\n")
DREX_MEM_LOOP(write_y, "y", "128", "vmovaps %%ymm0,(%[d],%[i])\n vmovaps %%ymm0,32(%[d],%[i])\n"
                                   "vmovaps %%ymm0,64(%[d],%[i])\n vmovaps %%ymm0,96(%[d],%[i])\n")
DREX_MEM_LOOP(copy_y, "y", "64", "vmovups (%[s],%[i]),%%ymm1\n vmovups 32(%[s],%[i]),%%ymm2\n"
                                 "vmovaps %%ymm1,(%[d],%[i])\n vmovaps %%ymm2,32(%[d],%[i])\n")
#elif defined(DREX_PROBE_ARM)
void read_q(std::uint8_t*, const std::uint8_t* s, std::size_t bytes) {
    __asm__ volatile("1:\n ldp q0,q1,[%[s]]\n ldp q2,q3,[%[s],#32]\n add %[s],%[s],#64\n subs %[n],%[n],#64\n b.hi 1b\n"
                     : [s] "+r"(s), [n] "+r"(bytes) : : "cc", "memory", "v0", "v1", "v2", "v3");
}
void write_q(std::uint8_t* d, const std::uint8_t*, std::size_t bytes) {
    __asm__ volatile("movi v0.2d,#0\n1:\n stp q0,q0,[%[d]]\n stp q0,q0,[%[d],#32]\n add %[d],%[d],#64\n subs %[n],%[n],#64\n b.hi 1b\n"
                     : [d] "+r"(d), [n] "+r"(bytes) : : "cc", "memory", "v0");
}
void copy_q(std::uint8_t* d, const std::uint8_t* s, std::size_t bytes) {
    __asm__ volatile("1:\n ldp q0,q1,[%[s]]\n ldp q2,q3,[%[s],#32]\n stp q0,q1,[%[d]]\n stp q2,q3,[%[d],#32]\n"
                     " add %[s],%[s],#64\n add %[d],%[d],#64\n subs %[n],%[n],#64\n b.hi 1b\n"
                     : [s] "+r"(s), [d] "+r"(d), [n] "+r"(bytes) : : "cc", "memory", "v0", "v1", "v2", "v3");
}
#endif

using MemFn = void (*)(std::uint8_t*, const std::uint8_t*, std::size_t);

struct MemLoops { MemFn read = nullptr, write = nullptr, copy = nullptr; };
MemLoops mem_loops(const HardwareProfile& hw) {
#if defined(DREX_PROBE_X86)
    if (hw.has_avx512f) return {read_z, write_z, copy_z};
    if (hw.has_avx2)    return {read_y, write_y, copy_y};
    return {};
#elif defined(DREX_PROBE_ARM)
    (void)hw;
    return {read_q, write_q, copy_q};
#else
    (void)hw;
    return {};
#endif
}

// 2 MB-aligned block, optionally backed by huge pages
class Block {
public:
    Block(std::size_t bytes, bool huge) : raw_(new std::uint8_t[bytes + kAlign]) {
        const auto a = reinterpret_cast<std::uintptr_t>(raw_.get());
        p_ = reinterpret_cast<std::uint8_t*>((a + kAlign - 1) / kAlign * kAlign);
#if defined(__linux__)
        // Only whole pages inside the allocation; advice, so a refusal only means small pages
        const std::size_t len = bytes / 4096 * 4096;
        if (len > 0) (void)madvise(p_, len, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#else
        (void)huge;
#endif
    }
    std::uint8_t* data() const noexcept { return p_; }
private:
    static constexpr std::size_t kAlign = std::size_t{2} << 20;
    std::unique_ptr<std::uint8_t[]> raw_;
    std::uint8_t* p_ = nullptr;
};

} // namespace

std::vector<MemoryPeak> measure_memory_peaks(const HardwareProfile& hw, ThreadPool& pool, const PeakOptions& o) {
    std::vector<MemoryPeak> out;
    const MemLoops loops = mem_loops(hw);
    if (!loops.read) return out;
    const std::size_t nt = std::max<std::size_t>(1, pool.num_workers());
    constexpr std::size_t kUnit = 4096;
    const auto pages = [&](std::size_t b) { return std::max<std::size_t>(kUnit, b / kUnit * kUnit); };

    // DRAM: far beyond the last-level cache, but bounded by RAM. A virtual machine can report the whole
    // host's L3 although it owns a slice of it, hence the cap.
    std::size_t dram = o.dram_bytes ? o.dram_bytes : std::clamp<std::size_t>(hw.l3_bytes * 4, std::size_t{256} << 20, std::size_t{2} << 30);
    if (hw.ram_mb > 0) dram = std::min(dram, hw.ram_mb * (std::size_t{1} << 20) / 6);
    dram = pages(dram / nt) * nt;

    const auto run = [&](const char* level, const char* op, MemFn fn, bool two, std::size_t per_thread, std::size_t threads, bool huge) {
        per_thread = pages(per_thread);
        const std::size_t stride = (per_thread + 2 * kUnit + (std::size_t{1} << 21) - 1) >> 21 << 21;
        const Block src(stride * threads, huge), dst(two ? stride * threads : kUnit, huge);
        MemoryPeak m;
        m.level = level; m.op = op; m.threads = threads; m.bytes_per_thread = per_thread; m.huge_pages = huge;
        const double moved = static_cast<double>(per_thread) * (two ? 2.0 : 1.0);
        std::vector<std::vector<double>> rates(threads);
        std::vector<std::size_t> passes(threads, 1);
        const double seconds = o.sample_ms * 1e-3;
        const auto body = [&](std::size_t w, const std::function<void(std::uint8_t*, const std::uint8_t*)>& f) {
            // Offset the two buffers so a store never waits on a load with equal low address bits
            f(two ? dst.data() + w * stride + kUnit / 2 : src.data() + w * stride, src.data() + w * stride);
        };
        pool.parallel_workers(threads, [&](std::size_t w, std::size_t) {      // first touch and calibration
            body(w, [&](std::uint8_t* d, const std::uint8_t* s) {
                std::memset(const_cast<std::uint8_t*>(s), 1, per_thread);
                if (two) std::memset(d, 1, per_thread);
                fn(d, s, per_thread);
                std::size_t n = 1;
                for (;; n *= 4) {
                    const auto t = Clock::now();
                    for (std::size_t i = 0; i < n; ++i) fn(d, s, per_thread);
                    const double el = since(t);
                    if (el >= seconds * 0.2) { n = std::max<std::size_t>(1, static_cast<std::size_t>(static_cast<double>(n) * seconds / el)); break; }
                }
                passes[w] = n;
            });
        });
        std::vector<double> total;
        for (int i = 0; i < o.samples; ++i) {
            std::vector<double> r(threads, 0.0);
            pool.parallel_workers(threads, [&](std::size_t w, std::size_t) {
                body(w, [&](std::uint8_t* d, const std::uint8_t* s) {
                    const auto t = Clock::now();
                    for (std::size_t k = 0; k < passes[w]; ++k) fn(d, s, per_thread);
                    r[w] = moved * static_cast<double>(passes[w]) / since(t) / 1e9;
                });
            });
            double sum = 0.0;
            for (double x : r) sum += x;
            total.push_back(sum);
        }
        m.gbps = Measurement::of(total);
        out.push_back(std::move(m));
    };

    std::vector<std::size_t> teams{1};
    if (nt > 1) teams.push_back(nt);
    for (const std::size_t t : teams) {
        struct Level { const char* name; std::size_t bytes; };
        std::vector<Level> levels{{"l1", hw.l1d_bytes / 2}, {"l2", hw.l2_bytes / 2}};
        const std::size_t llc = std::min(hw.l3_bytes / 2 / t, dram / t / 4);
        if (llc > hw.l2_bytes * 2) levels.push_back({"llc", llc});
        for (const Level& l : levels) {
            run(l.name, "read", loops.read, false, l.bytes, t, true);
            run(l.name, "write", loops.write, false, l.bytes, t, true);
        }
        run("dram", "read", loops.read, false, dram / t, t, false);
        run("dram", "read", loops.read, false, dram / t, t, true);
        run("dram", "copy", loops.copy, true, dram / t / 2, t, true);
    }
    return out;
}

} // namespace drex::probes
