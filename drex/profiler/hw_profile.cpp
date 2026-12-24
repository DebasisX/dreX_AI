#include "drex/profiler/hw_profile.hpp"
#include "drex/profiler/compiled_config.hpp"
#include "drex/common/json_write.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <thread>
#include <ctime>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <intrin.h>
#include <windows.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#include <sys/utsname.h>
#elif defined(__aarch64__) || defined(__ARM_NEON)
#  if defined(__linux__)
#    include <sys/auxv.h>
#  endif
#  if defined(__ARM_FEATURE_SVE)
#    include <arm_sve.h>
#  endif
#  include <sys/utsname.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

namespace drex {

#if defined(_WIN32)
// PROCESSOR_RELATIONSHIP::EfficiencyClass: the byte after Flags. Older MinGW headers count it as reserved.
static BYTE efficiency_class(const PROCESSOR_RELATIONSHIP& core) noexcept { return reinterpret_cast<const BYTE*>(&core)[1]; }
#endif

const char* compiled_isa() noexcept {
#if defined(__AMX_TILE__) && defined(__AMX_BF16__)
    return "amx";
#elif defined(__AVX512BF16__)
    return "avx512_bf16";
#elif defined(__AVX512VNNI__)
    return "avx512_vnni";
#elif defined(__AVX512F__)
    return "avx512";
#elif defined(__AVXVNNI__)
    return "avx2_vnni";
#elif defined(__AVX2__)
    return "avx2";
#elif defined(__ARM_FEATURE_SVE2)
    return "sve2";
#elif defined(__ARM_FEATURE_SVE)
    return "sve";
#elif defined(__ARM_FEATURE_MATMUL_INT8)
    return "neon_i8mm";
#elif defined(__ARM_FEATURE_DOTPROD)
    return "neon_dotprod";
#elif defined(__aarch64__) || defined(__ARM_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

namespace {

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
void cpuid_ex(int eax_in, int ecx_in, std::uint32_t out[4]) noexcept {
#if defined(_WIN32)
    int regs[4]{};
    __cpuidex(regs, eax_in, ecx_in);
    for (int i = 0; i < 4; ++i) out[i] = static_cast<std::uint32_t>(regs[i]);
#else
    __cpuid_count(eax_in, ecx_in, out[0], out[1], out[2], out[3]);
#endif
}

void probe_x86_isa(HardwareProfile& p) noexcept {
    std::uint32_t r[4]{};
    cpuid_ex(0, 0, r);
    std::uint32_t max_leaf = r[0];

    char vendor[13]{};
    std::memcpy(vendor + 0, &r[1], 4);
    std::memcpy(vendor + 4, &r[3], 4);
    std::memcpy(vendor + 8, &r[2], 4);
    p.cpu_vendor = vendor;

    bool has_osxsave = false;
    bool os_avx_ok   = false;
    bool os_avx512_ok = false;
    bool os_amx_ok   = false;
    if (max_leaf >= 1) {
        cpuid_ex(1, 0, r);
        p.has_fma   = (r[2] & (1u << 12)) != 0;
        has_osxsave = (r[2] & (1u << 27)) != 0;
        if (has_osxsave) {
#if defined(_MSC_VER)
            const std::uint64_t xcr0 = _xgetbv(0);
#else
            std::uint32_t xlo = 0, xhi = 0;
            __asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
            const std::uint64_t xcr0 = (static_cast<std::uint64_t>(xhi) << 32) | xlo;
#endif
            os_avx_ok    = (xcr0 & 0x6ULL) == 0x6ULL;
            os_avx512_ok = os_avx_ok && ((xcr0 & 0xE0ULL) == 0xE0ULL);
            os_amx_ok    = os_avx512_ok && ((xcr0 & ((1ULL << 17) | (1ULL << 18))) == ((1ULL << 17) | (1ULL << 18)));
        }
        // Extract CPU family + model for AMD Zen detection
        if (p.cpu_vendor == "AuthenticAMD") {
            p.is_amd = true;
            std::uint32_t base_fam = (r[0] >> 8) & 0xFu;
            std::uint32_t ext_fam  = (r[0] >> 20) & 0xFFu;
            std::uint32_t fam      = (base_fam == 0xFu) ? (base_fam + ext_fam) : base_fam;
            std::uint32_t base_mod = (r[0] >> 4) & 0xFu;
            std::uint32_t ext_mod  = (r[0] >> 16) & 0xFu;
            std::uint32_t model    = (base_fam >= 6u) ? ((ext_mod << 4) | base_mod) : base_mod;
            if (fam == 0x1Au)      p.amd_zen_gen = 5; // Zen 5
            else if (fam == 0x19u) p.amd_zen_gen = (model >= 0x60u) ? 4 : 3; // Zen 4 / Zen 3
            else if (fam == 0x17u) p.amd_zen_gen = (model >= 0x30u) ? 2 : 1; // Zen 2 / Zen 1
        }
    }
    if (max_leaf >= 7) {
        cpuid_ex(7, 0, r);
        const std::uint32_t max_subleaf = r[0];
        p.has_avx2        = os_avx_ok    && ((r[1] & (1u << 5)) != 0);
        p.has_avx512f     = os_avx512_ok && ((r[1] & (1u << 16)) != 0);
        p.has_avx512_vnni = os_avx512_ok && ((r[2] & (1u << 11)) != 0);
        p.has_amx_bf16    = os_amx_ok    && ((r[3] & (1u << 22)) != 0);
        p.has_amx_tile    = os_amx_ok    && ((r[3] & (1u << 24)) != 0);
        p.has_amx_int8    = os_amx_ok    && ((r[3] & (1u << 25)) != 0);

        if (max_subleaf >= 1) {
            cpuid_ex(7, 1, r);
            p.has_avx_vnni    = os_avx_ok    && ((r[0] & (1u << 4)) != 0);
            p.has_avx512_bf16 = os_avx512_ok && ((r[0] & (1u << 5)) != 0);
        }
    }

    // Brand string
    cpuid_ex(0x80000000, 0, r);
    if (r[0] >= 0x80000004) {
        char brand[49]{};
        for (int i = 0; i < 3; ++i) {
            cpuid_ex(0x80000002 + i, 0, r);
            std::memcpy(brand + i * 16, r, 16);
        }
        std::string s(brand);
        while (!s.empty() && s.front() == ' ') s.erase(s.begin());
        p.cpu_model = s;
    }

    if (p.has_amx_tile && p.has_amx_bf16) p.best_isa = IsaLevel::AMX_BF16;
    else if (p.has_amx_tile && p.has_amx_int8) p.best_isa = IsaLevel::AMX_INT8;
    else if (p.has_avx512_bf16) p.best_isa = IsaLevel::AVX512_BF16;
    else if (p.has_avx512_vnni) p.best_isa = IsaLevel::AVX512_VNNI;
    else if (p.has_avx512f)     p.best_isa = IsaLevel::AVX512F;
    else if (p.has_avx_vnni)    p.best_isa = IsaLevel::AVX2_VNNI;
    else if (p.has_avx2 && p.has_fma) p.best_isa = IsaLevel::AVX2_FMA;
    else                        p.best_isa = IsaLevel::Scalar;
}
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
void probe_arm_isa(HardwareProfile& p) noexcept {
    p.cpu_vendor = "ARM";
    p.has_neon = true;

#if defined(__linux__)
#  ifndef DREX_HWCAP_ASIMDDP
#    define DREX_HWCAP_ASIMDDP (1ULL << 20)
#  endif
#  ifndef DREX_HWCAP_SVE
#    define DREX_HWCAP_SVE (1ULL << 22)
#  endif
#  ifndef DREX_HWCAP2_SVE2
#    define DREX_HWCAP2_SVE2 (1ULL << 1)
#  endif
#  ifndef DREX_HWCAP2_SVEI8MM
#    define DREX_HWCAP2_SVEI8MM (1ULL << 9)
#  endif
#  ifndef DREX_HWCAP2_SVEBF16
#    define DREX_HWCAP2_SVEBF16 (1ULL << 12)
#  endif
#  ifndef DREX_HWCAP2_I8MM
#    define DREX_HWCAP2_I8MM (1ULL << 13)
#  endif
#  ifndef DREX_HWCAP2_BF16
#    define DREX_HWCAP2_BF16 (1ULL << 14)
#  endif
    const unsigned long hwcap  = getauxval(AT_HWCAP);
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);
    if (hwcap  & DREX_HWCAP_ASIMDDP) p.has_neon_dotprod = true;
    if (hwcap  & DREX_HWCAP_SVE)     p.has_sve          = true;
    if (hwcap2 & DREX_HWCAP2_SVE2)   p.has_sve2         = true;
    if (hwcap2 & DREX_HWCAP2_SVEI8MM) p.has_sve_i8mm    = true;
    if (hwcap2 & DREX_HWCAP2_SVEBF16) p.has_sve_bf16    = true;
    if (hwcap2 & DREX_HWCAP2_I8MM)   p.has_neon_i8mm    = true;
    if (hwcap2 & DREX_HWCAP2_BF16)   p.has_neon_bf16    = true;
#endif

#if defined(__ARM_FEATURE_DOTPROD)
    p.has_neon_dotprod = true;
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
    p.has_neon_i8mm = true;
#endif
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    p.has_neon_bf16 = true;
#endif
#if defined(__ARM_FEATURE_SVE)
    p.has_sve = true;
    p.sve_vl_bits = svcntb() * 8;
#endif
#if defined(__ARM_FEATURE_SVE2)
    p.has_sve2 = true;
#endif
#if defined(__ARM_FEATURE_SVE_BF16)
    p.has_sve_bf16 = true;
#endif
#if defined(__ARM_FEATURE_SVE_MATMUL_INT8)
    p.has_sve_i8mm = true;
#endif

    if (p.has_sve && p.sve_vl_bits == 0) p.sve_vl_bits = 128;

    if (p.has_sve2)              p.best_isa = IsaLevel::SVE2;
    else if (p.has_sve)          p.best_isa = IsaLevel::SVE;
    else if (p.has_neon_i8mm)    p.best_isa = IsaLevel::NEON_I8MM;
    else if (p.has_neon_dotprod) p.best_isa = IsaLevel::NEON_DotProd;
    else                         p.best_isa = IsaLevel::NEON;

    // Best-effort ARM CPU model string from /proc/cpuinfo
    if (p.cpu_model == "Unknown") {
        std::ifstream f("/proc/cpuinfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("Hardware", 0) == 0 || line.rfind("model name", 0) == 0) {
                auto pos = line.find(':');
                if (pos != std::string::npos) {
                    std::string val = line.substr(pos + 1);
                    while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.erase(val.begin());
                    if (!val.empty()) { p.cpu_model = val; break; }
                }
            }
        }
    }
}
#endif

std::size_t round_down_mult(std::size_t v, std::size_t m) noexcept {
    if (m == 0) return v;
    return std::max(m, (v / m) * m);
}


// Analytical L1d associativity when the OS does not expose it
std::size_t default_l1d_ways(const HardwareProfile& p) noexcept {
    if (p.l1d_bytes >= 48 * 1024 && p.l1d_bytes < 64 * 1024) return 12; // Ice/Tiger/Sapphire/Golden Cove
    if (p.l1d_bytes >= 128 * 1024) return 8;                             // Apple P-cores
    if (p.l1d_bytes >= 64 * 1024) return 4;                              // Cortex-X / Neoverse-V (64KB 4-way)
    return 8;                                                            // 32KB 8-way (Skylake, Zen, A7x)
}

void finalize_cache_geometry(HardwareProfile& p) noexcept {
    const std::size_t ways = p.l1d_ways > 0 ? p.l1d_ways : default_l1d_ways(p);
    p.l1d_way_bytes = std::max<std::size_t>(1024, p.l1d_bytes / std::max<std::size_t>(1, ways));
}

std::string iso8601_utc_now() {
    std::time_t t = std::time(nullptr);
    std::tm tmv{};
#if defined(_WIN32)
    gmtime_s(&tmv, &t);
#else
    gmtime_r(&t, &tmv);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tmv);
    return buf;
}

std::string host_kernel_abi() {
#if defined(_WIN32)
    using RtlGetVersionFn = LONG(WINAPI*)(PRTL_OSVERSIONINFOW);
    if (HMODULE nt = GetModuleHandleW(L"ntdll.dll")) {
        auto fn = reinterpret_cast<RtlGetVersionFn>(reinterpret_cast<void*>(GetProcAddress(nt, "RtlGetVersion")));
        if (fn) {
            RTL_OSVERSIONINFOW vi{};
            vi.dwOSVersionInfoSize = sizeof(vi);
            if (fn(&vi) == 0) {
                return "Windows " + std::to_string(vi.dwMajorVersion) + "." + std::to_string(vi.dwMinorVersion) +
                       "." + std::to_string(vi.dwBuildNumber);
            }
        }
    }
    return "Windows";
#elif defined(__unix__) || defined(__APPLE__)
    struct utsname u{};
    if (uname(&u) == 0) return std::string(u.sysname) + " " + u.release;
    return "unix";
#else
    return "unknown";
#endif
}

} // namespace

// ============================================================================
// Schema v6: fingerprint, analytical per-dtype policies & prefill chunking
// ============================================================================
ProfileFingerprint ProfileFingerprint::capture_host(const std::string& cpu_model, const std::string& isa) {
    ProfileFingerprint fp;
    fp.cpu_model          = cpu_model;
    fp.isa_name           = isa;
    fp.kernel_abi_version = host_kernel_abi();
    fp.probed_timestamp   = iso8601_utc_now();
    return fp;
}

std::string ProfileFingerprint::stale_reason(const ProfileFingerprint& live) const {
    auto differs = [](const std::string& a, const std::string& b) {
        return !a.empty() && !b.empty() && a != b;
    };
    if (differs(cpu_model, live.cpu_model))
        return "CPU changed ('" + cpu_model + "' -> '" + live.cpu_model + "')";
    if (differs(isa_name, live.isa_name))
        return "ISA changed (" + isa_name + " -> " + live.isa_name + ")";
    if (differs(kernel_abi_version, live.kernel_abi_version))
        return "OS kernel/ABI changed (" + kernel_abi_version + " -> " + live.kernel_abi_version + ")";
    if (differs(primary_gpu_name, live.primary_gpu_name))
        return "Primary GPU changed ('" + primary_gpu_name + "' -> '" + live.primary_gpu_name + "')";
    if (differs(primary_gpu_driver, live.primary_gpu_driver))
        return "GPU driver changed (" + primary_gpu_driver + " -> " + live.primary_gpu_driver + ")";
    return {};
}

CpuDtypeKernelPolicy HardwareProfile::default_cpu_policy(const std::string& dtype) const noexcept {
    // 1. AOT-specialized policy baked by drex_probe into drex_compiled_config.hpp
    if (const auto* c = cfg::compiled_cpu_policy(dtype.c_str())) {
        CpuDtypeKernelPolicy p;
        p.tuned               = true;
        p.gemv_nr             = c->gemv_nr;
        p.gemv_nr_aliased     = c->gemv_nr_aliased;
        p.gemv_k_unroll       = c->gemv_k_unroll;
        p.gemv_k_unroll_aliased = c->gemv_k_unroll_aliased;
        p.gemv_prefetch_bytes = c->gemv_prefetch_bytes;
        p.gemv_prefetch_hint  = static_cast<PrefetchHint>(std::clamp(c->gemv_prefetch_hint, 0, 2));
        p.gemv_prefetch_bytes_aliased = c->gemv_prefetch_bytes_aliased;
        p.gemv_prefetch_hint_aliased  = static_cast<PrefetchHint>(std::clamp(c->gemv_prefetch_hint_aliased, 0, 2));
        p.gemv_threads        = c->gemv_threads;
        p.gemm_mr             = c->gemm_mr;
        p.gemm_nr             = c->gemm_nr;
        p.gemm_mc             = c->gemm_mc;
        p.gemm_kb_blocks      = c->gemm_kb_blocks;
        p.vnni_pack_min_m     = c->vnni_pack_min_m;
        p.swiglu_contiguous   = c->swiglu_contiguous;
        p.direct_bf16_act     = c->direct_bf16_act;
        return p;
    }

    // 2. Analytical default reproducing the pre-v6 kernel behaviour for this dtype
    CpuDtypeKernelPolicy p;
    p.tuned               = false;
    p.gemv_nr             = std::max<std::size_t>(1, gemv_nr);
    p.gemv_nr_aliased     = p.gemv_nr;
    p.gemv_k_unroll       = std::clamp<std::size_t>(k_unroll * 2, 2, 8);
    p.gemv_prefetch_bytes = prefetch_distance_bytes;
    p.gemv_prefetch_hint  = prefetch_distance_bytes > 0 ? PrefetchHint::T0 : PrefetchHint::None;
    p.gemv_threads        = 0;
    p.gemm_mr             = std::max<std::size_t>(1, gemm_mr);
    p.gemm_nr             = std::max<std::size_t>(1, gemm_nr);
    p.gemm_mc             = std::max<std::size_t>(1, tile_mc);
    p.gemm_kb_blocks      = 0;
    p.vnni_pack_min_m     = 0;
    p.swiglu_contiguous   = true;
    p.direct_bf16_act     = false;

    if (dtype == "f16") {
        // One accumulator per output (quant_weights.hpp), so several rows at a time
        p.gemv_nr             = 4;
        p.gemv_nr_aliased     = 8;
        p.gemv_k_unroll       = 8;
        p.gemv_prefetch_bytes = 512;
        p.gemv_prefetch_hint  = PrefetchHint::T0;
        p.gemm_mr             = (best_isa >= IsaLevel::AVX512F) ? 6 : 4;
        p.gemm_nr             = 4;
        p.gemm_mc             = 48;
    } else if (dtype == "q8_vnni4") {
        p.gemm_kb_blocks = 48;  // ~27.6 KB b_panel slice (48 KB L1d)
        p.gemm_mc        = 0;   // 0 = analytical L2-resident M tile
    } else if (dtype == "q4_vnni4") {
        p.gemm_kb_blocks = 64;  // ~24 KB b_panel slice
        p.gemm_mc        = 0;
    } else if (dtype == "q8_0") {
        p.vnni_pack_min_m = pack_vnni ? 1 : 0;
    } else if (dtype == "q4_0" || dtype == "q4_k") {
        p.vnni_pack_min_m = pack_vnni ? 4 : 0;
    }
    p.gemv_prefetch_bytes_aliased = p.gemv_prefetch_bytes;
    p.gemv_prefetch_hint_aliased = p.gemv_prefetch_hint;
    return p;
}

std::size_t HardwareProfile::analytic_prefill_chunk(std::size_t bytes_per_tok) const noexcept {
    // Analytical fallback (no probed AttentionProfile::cpu_prefill_chunk): keep the per-chunk
    // FFN activation working set within ~45% of L3. Bounds match the pre-v6 runtime exactly so
    // an un-probed host is never slower; drex_probe Stage 3 replaces this with a measured value.
    const std::size_t l3_budget = std::max<std::size_t>(4ull * 1024 * 1024, (l3_bytes * 45) / 100);
    const std::size_t chunk = (l3_budget / std::max<std::size_t>(1, bytes_per_tok) / 64) * 64;
    return std::clamp<std::size_t>(chunk, 256, 512);
}

void HardwareProfile::derive_cache_tiles_from_hierarchy() noexcept {
    // Choose default microkernel register tile by ISA + AMD Zen generation
    if (is_amd && amd_zen_gen == 4 && best_isa >= IsaLevel::AVX512F) {
        // AMD Zen 4 double-pumps 256-bit execution pipelines: 4x6 + unroll=2 hits dual FMA pipes cleanly
        gemm_mr  = 4;
        gemm_nr  = 6;
        gemv_nr  = 8;
        k_unroll = 2;
    } else if (best_isa >= IsaLevel::AVX512F) {
        gemm_mr  = 6;
        gemm_nr  = 4;
        gemv_nr  = 8;
        k_unroll = 2;
    } else if (best_isa >= IsaLevel::AVX2_FMA) {
        gemm_mr  = 4;
        gemm_nr  = 4;
        gemv_nr  = 4;
        k_unroll = 2;
    } else if (has_sve) {
        gemm_mr  = 6;
        gemm_nr  = 4;
        gemv_nr  = (sve_vl_bits >= 256) ? 16 : 8;
        k_unroll = 2;
    } else if (has_neon) {
        gemm_mr  = 4;
        gemm_nr  = 4;
        gemv_nr  = 8;
        k_unroll = 2;
    } else {
        gemm_mr  = 4;
        gemm_nr  = 4;
        gemv_nr  = 4;
        k_unroll = 1;
    }

    // Analytical BLIS-style cache blocking for A[M,K] * W[N,K]^T (BF16 weights = 2B, FP32 A-panel = 4B):
    // 1. L1d holds: gemm_mr * KC * 4B (A micro-panel) + gemm_nr * KC * 2B (W micro-panel) <= 50% of L1d
    std::size_t l1_budget = std::max<std::size_t>(16384, l1d_bytes / 2);
    std::size_t bytes_per_k = gemm_mr * 4 + gemm_nr * 2;
    std::size_t kc = round_down_mult(l1_budget / std::max<std::size_t>(1, bytes_per_k), 64);
    tile_kc = std::clamp<std::size_t>(kc, 128, 1024);

    // 2. L2 holds: MC * KC * 4B (widened A block) + small W working set <= 50% of L2
    std::size_t l2_budget = std::max<std::size_t>(65536, l2_bytes / 2);
    std::size_t mc = round_down_mult(l2_budget / (tile_kc * 4), gemm_mr);
    tile_mc = std::clamp<std::size_t>(mc, 32, 256);

    // 3. L3 holds: NC * KC * 2B per core share <= 50% of L3 / ccx_cores
    // On AMD Zen multi-CCX CPUs, each CCX shares up to 8 cores (or 4 on Zen 1/2).
    std::size_t eff_l3_cores = physical_cores;
    if (is_amd) {
        std::size_t ccx_cores = (amd_zen_gen <= 2) ? 4 : 8;
        eff_l3_cores = std::min(physical_cores, ccx_cores);
    }
    std::size_t l3_per_core = std::max<std::size_t>(262144, l3_bytes / std::max<std::size_t>(1, eff_l3_cores));
    std::size_t nc = round_down_mult((l3_per_core / 2) / (tile_kc * 2), 32);
    tile_nc = std::clamp<std::size_t>(nc, 64, 512);

    if (optimal_gemm_threads == 0) optimal_gemm_threads = physical_cores;
    if (optimal_gemv_threads == 0) optimal_gemv_threads = physical_cores;
}

void HardwareProfile::compute_roofline_metrics() noexcept {
    // 1. Estimate peak FP/BF16 and VNNI compute if hardware benchmarks have not populated them yet
    if (peak_gflops <= 0.0) {
        double per_core_est = 32.0;
        if (has_amx_bf16) per_core_est = 256.0;
        else if (has_avx512f) per_core_est = 64.0;
        else if (has_avx2) per_core_est = 32.0;
        else if (has_sve) per_core_est = 28.0 * std::max(1.0, static_cast<double>(sve_vl_bits) / 128.0);
        else if (has_neon) per_core_est = has_neon_bf16 ? 32.0 : 24.0;
        double eff_cores = static_cast<double>(p_core_count) + e_to_p_ratio * static_cast<double>(e_core_count);
        if (eff_cores <= 0.0) eff_cores = static_cast<double>(std::max<std::size_t>(1, physical_cores));
        peak_gflops = (p_core_gflops > 0.0) ? (p_core_gflops * eff_cores) : (per_core_est * eff_cores);
    }
    if (vnni_peak_gflops <= 0.0) {
        if (has_amx_int8) vnni_peak_gflops = peak_gflops * 2.0;
        else if (has_avx512_vnni || has_avx_vnni) vnni_peak_gflops = peak_gflops * 1.5;
        else if (has_sve_i8mm || has_neon_i8mm) vnni_peak_gflops = peak_gflops * 2.0;
        else if (has_sve || has_neon_dotprod) vnni_peak_gflops = peak_gflops * 1.5;
        else vnni_peak_gflops = peak_gflops;
    }

    // 2. Ensure realistic DRAM bandwidth floor when running purely from probe_live()
    if (mem_bw_gbps <= 0.0) {
        mem_bw_gbps = 20.0 * static_cast<double>(std::max<std::size_t>(1, numa_nodes));
    }
    if (local_mem_bw_gbps <= 0.0) {
        local_mem_bw_gbps = mem_bw_gbps / static_cast<double>(std::max<std::size_t>(1, numa_nodes));
    }

    // 3. Roofline Ridge Point: I* = Peak_FLOPs / Peak_BW (FLOP/byte)
    //    For BF16 GEMM (W=2B/elem): AI ~= M -> ridge_batch_bf16 = ceil(I*_bf16)
    //    For Q8/Q4 GEMM (W~1B/elem): AI ~= 2*M -> ridge_batch_q8 = ceil(I*_q8 / 2)
    const double bw = std::max(1.0, mem_bw_gbps);
    ridge_ai_bf16 = std::max(1.0, peak_gflops) / bw;
    ridge_ai_q8   = std::max(1.0, vnni_peak_gflops) / bw;
    ridge_batch_bf16 = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(ridge_ai_bf16)));
    ridge_batch_q8   = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(ridge_ai_q8 * 0.5)));

    // 4. Classify machine tier so runtime scheduling adapts across low-end, mid-range, and server hosts
    if (numa_nodes > 1 || physical_cores >= 16 || mem_bw_gbps >= 100.0) {
        machine_tier = MachineTier::HighEndServer;
    } else if (physical_cores >= 6 || mem_bw_gbps >= 35.0) {
        machine_tier = MachineTier::MidRange;
    } else {
        machine_tier = MachineTier::LowEnd;
    }
}

void HardwareProfile::apply_env_overrides() noexcept {
    auto get_u = [](const char* name) -> std::size_t {
        const char* v = std::getenv(name);
        if (!v || !v[0]) return 0;
        long long x = std::atoll(v);
        return x > 0 ? static_cast<std::size_t>(x) : 0;
    };
    auto get_b = [](const char* name, bool def, bool* present = nullptr) -> bool {
        const char* v = std::getenv(name);
        if (!v || !v[0]) {
            if (present) *present = false;
            return def;
        }
        if (present) *present = true;
        std::string s(v);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return (s == "1" || s == "true" || s == "yes" || s == "on");
    };

    if (auto v = get_u("DREX_MR"))            gemm_mr = std::clamp<std::size_t>(v, 1, 8);
    if (auto v = get_u("DREX_NR"))            gemm_nr = std::clamp<std::size_t>(v, 1, 8);
    if (auto v = get_u("DREX_GEMV_NR"))       gemv_nr = std::clamp<std::size_t>(v, 1, 16);
    if (auto v = get_u("DREX_UNROLL"))        k_unroll = std::clamp<std::size_t>(v, 1, 4);
    if (const char* v = std::getenv("DREX_PREFETCH_DIST"); v && v[0]) {
        prefetch_distance_bytes = static_cast<std::size_t>(std::max(0, std::atoi(v)));
    }
    if (auto v = get_u("DREX_MC"))            tile_mc = v;
    if (auto v = get_u("DREX_NC"))            tile_nc = v;
    if (auto v = get_u("DREX_KC"))            tile_kc = v;
    if (auto v = get_u("DREX_THREADS")) {
        optimal_gemm_threads = v;
        optimal_gemv_threads = v;
        user_thread_limit    = v;
    }
    if (auto v = get_u("DREX_BATCH_SIZE"))    batch_size = v;

    bool has_pb = false;
    bool pb = get_b("DREX_PACK_B", pack_b, &has_pb);
    if (has_pb) pack_b = pb;

    bool has_pv = false;
    bool pv = get_b("DREX_PACK_VNNI", pack_vnni, &has_pv);
    if (has_pv) pack_vnni = pv;

    bool has_ns = false;
    bool ns = get_b("DREX_NO_SLEEP", no_sleep, &has_ns);
    if (has_ns) no_sleep = ns;

    bool has_numa = false;
    bool na = get_b("DREX_NUMA", numa_aware, &has_numa);
    if (has_numa) numa_aware = na;

    if (const char* v = std::getenv("DREX_DTYPE"); v && v[0]) {
        std::string s(v);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        target_dtype = s;
    }
    if (const char* v = std::getenv("DREX_ISA"); v && v[0]) {
        std::string s(v);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s != "auto") best_isa = parse_isa_name(s);
    }
    // Schema v6 overrides
    if (auto v = get_u("DREX_TILE_BC"))         attention.cpu_tile_bc = std::clamp<std::size_t>(v, 8, 64);
    if (auto v = get_u("DREX_PREFILL_TILE_BC")) attention.cpu_prefill_tile_bc = std::clamp<std::size_t>(v, 8, 64);
    if (auto v = get_u("DREX_GEMV_GRAIN"))      threadpool.gemv_grain_rows = std::clamp<std::size_t>(v, 1, 1024);
    if (auto v = get_u("DREX_SPLIT_KV_MIN"))    attention.split_kv_min_len = std::max<std::size_t>(64, v);
    if (auto v = get_u("DREX_PREFILL_CHUNK"))   attention.cpu_prefill_chunk = std::max<std::size_t>(16, v);
    if (auto v = get_u("DREX_STEAL_SUBCHUNKS")) threadpool.steal_subchunks = std::clamp<std::size_t>(v, 1, 16);
    if (has_ns) threadpool.no_sleep = no_sleep;
    {
        // Global GEMV knobs also pin every per-dtype policy so the user override always wins
        const std::size_t env_gnr = get_u("DREX_GEMV_NR");
        const char* env_pf = std::getenv("DREX_PREFETCH_DIST");
        const char* env_hint = std::getenv("DREX_PREFETCH_HINT");
        for (auto& de : dtype_rooflines) {
            if (env_gnr) { de.cpu.gemv_nr = de.cpu.gemv_nr_aliased = std::clamp<std::size_t>(env_gnr, 1, 8); }
            if (env_pf && env_pf[0]) de.cpu.gemv_prefetch_bytes = de.cpu.gemv_prefetch_bytes_aliased = static_cast<std::size_t>(std::max(0, std::atoi(env_pf)));
            if (env_hint && env_hint[0]) de.cpu.gemv_prefetch_hint = de.cpu.gemv_prefetch_hint_aliased = parse_prefetch_hint(env_hint);
        }
    }

    if (const char* v = std::getenv("DREX_PE_RATIO"); v && v[0]) {
        double r = std::atof(v);
        if (r > 0.05 && r <= 2.0) {
            e_to_p_ratio = r;
            for (auto& c : cores) {
                if (c.kind == CoreKind::Efficiency) c.speed_weight = r;
            }
        }
    }
}

ProfileFingerprint HardwareProfile::live_fingerprint() {
    HardwareProfile p;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    probe_x86_isa(p);
#elif defined(__aarch64__) || defined(__ARM_NEON)
    probe_arm_isa(p);
#endif
    return ProfileFingerprint::capture_host(p.cpu_model, isa_name(p.best_isa));
}

HardwareProfile HardwareProfile::probe_live() {
    HardwareProfile p;
    p.logical_cores = std::max<std::size_t>(1, std::thread::hardware_concurrency());

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    probe_x86_isa(p);
#elif defined(__aarch64__) || defined(__ARM_NEON)
    probe_arm_isa(p);
#endif

#if defined(__linux__)
    namespace fs = std::filesystem;
    // Detect physical cores, NUMA nodes, and P/E core hybrid topology via sysfs
    std::map<std::pair<int, int>, std::uint32_t> phys_to_cpu; // (pkg, core) -> lowest logical cpu
    std::map<std::uint32_t, std::uint32_t> cpu_to_numa;
    std::map<std::uint32_t, std::uint64_t> cpu_max_freq;

    const fs::path cpu_root("/sys/devices/system/cpu");
    if (fs::exists(cpu_root)) {
        for (const auto& entry : fs::directory_iterator(cpu_root)) {
            auto name = entry.path().filename().string();
            if (!name.starts_with("cpu") || name.size() <= 3 || !std::isdigit(static_cast<unsigned char>(name[3])))
                continue;
            std::uint32_t cid = static_cast<std::uint32_t>(std::stoul(name.substr(3)));
#if defined(__ANDROID__)
            // Mobile ARM64 SoCs have no SMT, and Qualcomm sysfs core_id can repeat across clusters.
            auto key = std::make_pair(0, static_cast<int>(cid));
#else
            int pkg = 0, core = static_cast<int>(cid);
            { std::ifstream f(entry.path() / "topology/physical_package_id"); f >> pkg; }
            { std::ifstream f(entry.path() / "topology/core_id"); f >> core; }
            auto key = std::make_pair(pkg, core);
#endif
            auto it = phys_to_cpu.find(key);
            if (it == phys_to_cpu.end() || cid < it->second) {
                phys_to_cpu[key] = cid;
            }
            std::uint64_t freq = 0;
            { std::ifstream f(entry.path() / "cpufreq/cpuinfo_max_freq"); f >> freq; }
            if (freq > 0) cpu_max_freq[cid] = freq;
        }
    }

    // NUMA nodes
    const fs::path numa_root("/sys/devices/system/node");
    std::set<std::uint32_t> numa_set;
    if (fs::exists(numa_root)) {
        for (const auto& entry : fs::directory_iterator(numa_root)) {
            auto name = entry.path().filename().string();
            if (!name.starts_with("node") || name.size() <= 4 || !std::isdigit(static_cast<unsigned char>(name[4])))
                continue;
            std::uint32_t nid = static_cast<std::uint32_t>(std::stoul(name.substr(4)));
            numa_set.insert(nid);
            for (const auto& sub : fs::directory_iterator(entry.path())) {
                auto sname = sub.path().filename().string();
                if (sname.starts_with("cpu") && sname.size() > 3 && std::isdigit(static_cast<unsigned char>(sname[3]))) {
                    cpu_to_numa[static_cast<std::uint32_t>(std::stoul(sname.substr(3)))] = nid;
                }
            }
        }
    }
    p.numa_nodes = std::max<std::size_t>(1, numa_set.size());

    // Hybrid P-core / E-core detection: check /sys/devices/cpu_atom/cpus or max_freq spread
    std::set<std::uint32_t> atom_cpus;
    {
        std::ifstream atom_f("/sys/devices/cpu_atom/cpus");
        std::string range_str;
        if (std::getline(atom_f, range_str)) {
            std::stringstream ss(range_str);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                auto trim_ws = [](std::string& s) {
                    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
                    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
                };
                trim_ws(tok);
                if (tok.empty()) continue;
                try {
                    auto dash = tok.find('-');
                    if (dash != std::string::npos) {
                        std::uint32_t a = static_cast<std::uint32_t>(std::stoul(tok.substr(0, dash)));
                        std::uint32_t b = static_cast<std::uint32_t>(std::stoul(tok.substr(dash + 1)));
                        for (std::uint32_t c = a; c <= b; ++c) atom_cpus.insert(c);
                    } else {
                        atom_cpus.insert(static_cast<std::uint32_t>(std::stoul(tok)));
                    }
                } catch (...) {}
            }
        }
    }

    std::uint64_t global_max_freq = 0;
    for (const auto& [c, fr] : cpu_max_freq) global_max_freq = std::max(global_max_freq, fr);

    p.cores.clear();
    p.p_core_count = 0;
    p.e_core_count = 0;
    for (const auto& [key, cid] : phys_to_cpu) {
        CoreInfo ci;
        ci.os_cpu_id = cid;
        ci.numa_node = cpu_to_numa.contains(cid) ? cpu_to_numa[cid] : 0;
        bool is_e = atom_cpus.contains(cid);
        if (!is_e && global_max_freq > 0 && cpu_max_freq.contains(cid)) {
            if (static_cast<double>(cpu_max_freq[cid]) < 0.82 * static_cast<double>(global_max_freq)) {
                is_e = true;
            }
        }
        ci.kind = is_e ? CoreKind::Efficiency : CoreKind::Performance;
        ci.speed_weight = is_e ? p.e_to_p_ratio : 1.0;
        if (is_e) ++p.e_core_count; else ++p.p_core_count;
        p.cores.push_back(ci);
    }
    p.physical_cores = std::max<std::size_t>(1, p.cores.size());

    // Cache sizes from sysfs cpu0/cache
    const fs::path cache_root("/sys/devices/system/cpu/cpu0/cache");
    if (fs::exists(cache_root)) {
        for (const auto& entry : fs::directory_iterator(cache_root)) {
            int level = 0;
            std::size_t ways = 0;
            std::string type_s, size_s;
            { std::ifstream f(entry.path() / "level"); f >> level; }
            { std::ifstream f(entry.path() / "type"); f >> type_s; }
            { std::ifstream f(entry.path() / "size"); f >> size_s; }
            { std::ifstream f(entry.path() / "ways_of_associativity"); f >> ways; }
            if (size_s.empty()) continue;
            std::size_t mult = 1;
            if (size_s.back() == 'K' || size_s.back() == 'k') { mult = 1024; size_s.pop_back(); }
            else if (size_s.back() == 'M' || size_s.back() == 'm') { mult = 1024 * 1024; size_s.pop_back(); }
            std::size_t bytes = 0;
            try { bytes = std::stoull(size_s) * mult; } catch (...) { continue; }
            if (level == 1 && (type_s == "Data" || type_s == "Unified")) { p.l1d_bytes = bytes; p.l1d_ways = ways; }
            else if (level == 2) { p.l2_bytes = bytes; p.l2_ways = ways; }
            else if (level == 3) p.l3_bytes = bytes;
        }
    }

    // RAM size
    {
        std::ifstream f("/proc/meminfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.starts_with("MemTotal:")) {
                std::size_t kb = 0;
                std::istringstream iss(line.substr(9));
                iss >> kb;
                p.ram_mb = kb / 1024;
                break;
            }
        }
    }

#elif defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
    std::vector<std::uint8_t> buf(len);
    if (GetLogicalProcessorInformationEx(RelationAll,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
        std::size_t offset = 0;
        std::uint8_t max_eff = 0;
        struct RawCore { std::uint32_t cpu_id; std::uint32_t bit; std::uint16_t group; std::uint8_t eff; };
        struct NumaMask { std::uint16_t group; KAFFINITY mask; std::uint32_t node; };
        std::vector<RawCore> raw_cores;
        std::vector<NumaMask> numa_masks;
        std::set<std::uint32_t> numa_nodes_set;

        std::size_t max_l1 = 0, max_l2 = 0, max_l3 = 0;
        while (offset < len) {
            auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
            if (info->Size == 0) break;
            if (info->Relationship == RelationProcessorCore) {
                const std::uint16_t grp = info->Processor.GroupMask[0].Group;
                const KAFFINITY mask = info->Processor.GroupMask[0].Mask;
                DWORD bit = 0;
                if (_BitScanForward64(&bit, mask)) {
                    raw_cores.push_back({static_cast<std::uint32_t>(grp) * 64u + static_cast<std::uint32_t>(bit),
                                         static_cast<std::uint32_t>(bit), grp, efficiency_class(info->Processor)});
                    max_eff = std::max(max_eff, efficiency_class(info->Processor));
                }
            } else if (info->Relationship == RelationCache) {
                const auto& c = info->Cache;
                if (c.Level == 1 && (c.Type == CacheData || c.Type == CacheUnified)) {
                    if (c.CacheSize >= max_l1) { max_l1 = c.CacheSize; p.l1d_ways = (c.Associativity == CACHE_FULLY_ASSOCIATIVE) ? 0 : c.Associativity; }
                } else if (c.Level == 2) {
                    if (c.CacheSize >= max_l2) { max_l2 = c.CacheSize; p.l2_ways = (c.Associativity == CACHE_FULLY_ASSOCIATIVE) ? 0 : c.Associativity; }
                } else if (c.Level == 3) max_l3 = std::max<std::size_t>(max_l3, c.CacheSize);
            } else if (info->Relationship == RelationNumaNode) {
                numa_nodes_set.insert(info->NumaNode.NodeNumber);
                numa_masks.push_back({info->NumaNode.GroupMask.Group,
                                      info->NumaNode.GroupMask.Mask,
                                      static_cast<std::uint32_t>(info->NumaNode.NodeNumber)});
            }
            offset += info->Size;
        }
        if (max_l1 > 0) p.l1d_bytes = max_l1;
        if (max_l2 > 0) p.l2_bytes  = max_l2;
        if (max_l3 > 0) p.l3_bytes  = max_l3;
        p.numa_nodes = std::max<std::size_t>(1, numa_nodes_set.size());
        p.cores.clear();
        p.p_core_count = 0;
        p.e_core_count = 0;
        for (const auto& rc : raw_cores) {
            CoreInfo ci;
            ci.os_cpu_id = rc.cpu_id;
            ci.processor_group = rc.group;
            ci.numa_node = 0;
            for (const auto& nm : numa_masks) {
                if (nm.group == rc.group && (nm.mask & (KAFFINITY{1} << rc.bit)) != 0) {
                    ci.numa_node = nm.node;
                    break;
                }
            }
            bool is_e = (max_eff > 0 && rc.eff < max_eff);
            ci.kind = is_e ? CoreKind::Efficiency : CoreKind::Performance;
            ci.speed_weight = is_e ? p.e_to_p_ratio : 1.0;
            if (is_e) ++p.e_core_count; else ++p.p_core_count;
            p.cores.push_back(ci);
        }
        p.physical_cores = std::max<std::size_t>(1, p.cores.size());
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        p.ram_mb = static_cast<std::size_t>(ms.ullTotalPhys / (1024 * 1024));
    }
#elif defined(__APPLE__)
    {
        auto sysctl_u64 = [](const char* name) -> std::uint64_t {
            std::uint64_t v = 0;
            std::size_t sz = sizeof(v);
            if (sysctlbyname(name, &v, &sz, nullptr, 0) != 0) return 0;
            return v;
        };
        // Apple Silicon reports the P-cluster (perflevel0) caches; fall back to legacy keys on x86 Macs.
        std::uint64_t l1 = sysctl_u64("hw.perflevel0.l1dcachesize");
        std::uint64_t l2 = sysctl_u64("hw.perflevel0.l2cachesize");
        if (l1 == 0) l1 = sysctl_u64("hw.l1dcachesize");
        if (l2 == 0) l2 = sysctl_u64("hw.l2cachesize");
        const std::uint64_t l3 = sysctl_u64("hw.l3cachesize");
        const std::uint64_t mem = sysctl_u64("hw.memsize");
        const std::uint64_t pcpu = sysctl_u64("hw.perflevel0.physicalcpu");
        const std::uint64_t ecpu = sysctl_u64("hw.perflevel1.physicalcpu");
        if (l1) p.l1d_bytes = static_cast<std::size_t>(l1);
        if (l2) p.l2_bytes  = static_cast<std::size_t>(l2);
        // Apple SoCs have no L3 but a large System Level Cache shared by CPU/GPU/NPU.
        p.l3_bytes = l3 ? static_cast<std::size_t>(l3) : std::max<std::size_t>(p.l3_bytes, 8ull * 1024 * 1024);
        if (mem) p.ram_mb = static_cast<std::size_t>(mem / (1024 * 1024));
        if (pcpu > 0) {
            p.cores.clear();
            p.p_core_count = static_cast<std::size_t>(pcpu);
            p.e_core_count = static_cast<std::size_t>(ecpu);
            for (std::size_t i = 0; i < p.p_core_count + p.e_core_count; ++i) {
                const bool is_e = i >= p.p_core_count;
                p.cores.push_back(CoreInfo{static_cast<std::uint32_t>(i), 0,
                                           is_e ? CoreKind::Efficiency : CoreKind::Performance,
                                           is_e ? p.e_to_p_ratio : 1.0});
            }
            p.physical_cores = p.cores.size();
        }
    }
#endif
    finalize_cache_geometry(p);

    if (p.cores.empty()) {
        p.physical_cores = p.logical_cores;
        p.p_core_count = p.physical_cores;
        for (std::size_t i = 0; i < p.physical_cores; ++i) {
            p.cores.push_back(CoreInfo{static_cast<std::uint32_t>(i), 0, CoreKind::Performance, 1.0});
        }
    }

    if constexpr (cfg::kHasCompiledProfile) {
        p.e_to_p_ratio            = static_cast<double>(cfg::kPeRatioPct) / 100.0;
        p.pack_b                  = cfg::kPackB;
        p.pack_vnni               = cfg::kPackVnni;
        p.no_sleep                = cfg::kNoSleep;
        p.numa_aware              = cfg::kNumaAware;
        p.k_unroll                = cfg::kUnroll;
        p.target_dtype            = cfg::kTargetDtypeName;
        p.batch_size              = cfg::kDefaultBatchSize;
        p.gemm_mr                 = cfg::kMr;
        p.gemm_nr                 = cfg::kNr;
        p.gemv_nr                 = cfg::kGemvNr;
        p.tile_mc                 = cfg::kMc;
        p.tile_nc                 = cfg::kNc;
        p.tile_kc                 = cfg::kKc;
        p.prefetch_distance_bytes = cfg::kPrefetchBytes;
        if constexpr (cfg::kThreads > 0) {
            p.optimal_gemm_threads = cfg::kThreads;
            p.optimal_gemv_threads = cfg::kThreads;
        }
        if constexpr (cfg::kPeakGflopsX10 > 0)     p.peak_gflops      = static_cast<double>(cfg::kPeakGflopsX10) / 10.0;
        if constexpr (cfg::kVnniPeakGflopsX10 > 0) p.vnni_peak_gflops = static_cast<double>(cfg::kVnniPeakGflopsX10) / 10.0;
        if constexpr (cfg::kMemBwGbpsX10 > 0)      p.mem_bw_gbps      = static_cast<double>(cfg::kMemBwGbpsX10) / 10.0;
        p.machine_tier = cfg::kMachineTier;
        for (auto& c : p.cores) {
            if (c.kind == CoreKind::Efficiency) c.speed_weight = p.e_to_p_ratio;
        }
    } else {
        p.derive_cache_tiles_from_hierarchy();
        p.numa_aware = (p.numa_nodes > 1);
    }
    // Schema v6 AOT attention / thread-pool constants (or analytical defaults)
    p.attention.cpu_tile_bc         = cfg::kCpuTileBc;
    p.attention.cpu_prefill_tile_bc = cfg::kCpuPrefillTileBc;
    p.threadpool.gemv_grain_rows    = cfg::kGemvGrainRows;
    p.attention.split_kv_min_len    = cfg::kSplitKvMinLen;
    p.attention.split_kv_max_splits = cfg::kSplitKvMaxSplits;
    p.attention.cpu_prefill_chunk   = cfg::kCpuPrefillChunk;
    p.attention.tuned               = cfg::kHasCompiledV6;
    p.threadpool.steal_subchunks    = cfg::kStealSubchunks;
    p.threadpool.no_sleep           = p.no_sleep;
    p.threadpool.tuned              = cfg::kHasCompiledV6;
    p.fingerprint = ProfileFingerprint::capture_host(p.cpu_model, isa_name(p.best_isa));

    p.compute_roofline_metrics();
#if defined(__ANDROID__)
    p.no_sleep = false;
    p.threadpool.no_sleep = false;
#endif
    p.apply_env_overrides();
    return p;
}

Result<HardwareProfile> HardwareProfile::load_json(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) return fail(ErrorCode::IoError, "Cannot open hardware profile: " + path.string());
    std::ostringstream oss;
    oss << f.rdbuf();
    auto parsed = json::parse(oss.str());
    if (!parsed) return std::unexpected(parsed.error());
    if (!parsed->is_object()) return fail(ErrorCode::ParseError, "Profile JSON must be an object");

    HardwareProfile p = probe_live(); // Start with live defaults for any omitted fields
    const auto& root = *parsed;

    if (auto* v = root.get("cpu_vendor")) p.cpu_vendor = v->as_string_or(p.cpu_vendor);
    if (auto* v = root.get("cpu_model"))  p.cpu_model  = v->as_string_or(p.cpu_model);
    if (auto* v = root.get("best_isa"))   p.best_isa   = parse_isa_name(v->as_string_or("scalar"));

    if (auto* v = root.get("has_avx2"))        p.has_avx2        = v->as_bool(p.has_avx2);
    if (auto* v = root.get("has_fma"))         p.has_fma         = v->as_bool(p.has_fma);
    if (auto* v = root.get("has_avx_vnni"))    p.has_avx_vnni    = v->as_bool(p.has_avx_vnni);
    if (auto* v = root.get("has_avx512f"))     p.has_avx512f     = v->as_bool(p.has_avx512f);
    if (auto* v = root.get("has_avx512_bf16")) p.has_avx512_bf16 = v->as_bool(p.has_avx512_bf16);
    if (auto* v = root.get("has_avx512_vnni")) p.has_avx512_vnni = v->as_bool(p.has_avx512_vnni);
    if (auto* v = root.get("has_amx_tile"))    p.has_amx_tile    = v->as_bool(p.has_amx_tile);
    if (auto* v = root.get("has_amx_bf16"))    p.has_amx_bf16    = v->as_bool(p.has_amx_bf16);
    if (auto* v = root.get("has_amx_int8"))    p.has_amx_int8    = v->as_bool(p.has_amx_int8);
    if (auto* v = root.get("has_neon"))        p.has_neon        = v->as_bool(p.has_neon);
    if (auto* v = root.get("has_neon_dotprod")) p.has_neon_dotprod = v->as_bool(p.has_neon_dotprod);
    if (auto* v = root.get("has_neon_i8mm"))   p.has_neon_i8mm   = v->as_bool(p.has_neon_i8mm);
    if (auto* v = root.get("has_neon_bf16"))   p.has_neon_bf16   = v->as_bool(p.has_neon_bf16);
    if (auto* v = root.get("has_sve"))         p.has_sve         = v->as_bool(p.has_sve);
    if (auto* v = root.get("has_sve2"))        p.has_sve2        = v->as_bool(p.has_sve2);
    if (auto* v = root.get("has_sve_bf16"))    p.has_sve_bf16    = v->as_bool(p.has_sve_bf16);
    if (auto* v = root.get("has_sve_i8mm"))    p.has_sve_i8mm    = v->as_bool(p.has_sve_i8mm);
    if (auto* v = root.get("sve_vl_bits"))     p.sve_vl_bits     = v->as_size(p.sve_vl_bits);
    if (auto* v = root.get("is_amd"))          p.is_amd          = v->as_bool(p.is_amd);
    if (auto* v = root.get("amd_zen_gen"))     p.amd_zen_gen     = v->as_size(p.amd_zen_gen);

    if (auto* v = root.get("physical_cores")) p.physical_cores = v->as_size(p.physical_cores);
    if (auto* v = root.get("logical_cores"))  p.logical_cores  = v->as_size(p.logical_cores);
    if (auto* v = root.get("p_core_count"))   p.p_core_count   = v->as_size(p.p_core_count);
    if (auto* v = root.get("e_core_count"))   p.e_core_count   = v->as_size(p.e_core_count);
    if (auto* v = root.get("numa_nodes"))     p.numa_nodes     = v->as_size(p.numa_nodes);
    if (auto* v = root.get("ram_mb"))         p.ram_mb         = v->as_size(p.ram_mb);

    if (auto* v = root.get("l1d_bytes"))        p.l1d_bytes        = std::max<std::size_t>(1024, v->as_size(p.l1d_bytes));
    if (auto* v = root.get("l2_bytes"))         p.l2_bytes         = std::max<std::size_t>(4096, v->as_size(p.l2_bytes));
    if (auto* v = root.get("l3_bytes"))         p.l3_bytes         = v->as_size(p.l3_bytes);
    if (auto* v = root.get("cache_line_bytes")) p.cache_line_bytes = std::max<std::size_t>(32, v->as_size(p.cache_line_bytes));
    if (auto* v = root.get("l1d_ways"))         p.l1d_ways         = v->as_size(p.l1d_ways);
    if (auto* v = root.get("l2_ways"))          p.l2_ways          = v->as_size(p.l2_ways);
    if (auto* v = root.get("l1d_way_bytes"))    p.l1d_way_bytes    = std::max<std::size_t>(1024, v->as_size(p.l1d_way_bytes));
    else                                        finalize_cache_geometry(p); // v5: derive from (possibly different) l1d_bytes
    if (auto* v = root.get("numa_remote_bw_ratio")) p.numa_remote_bw_ratio = v->as_double(p.numa_remote_bw_ratio);
    if (auto* v = root.get("e_to_p_bw_ratio"))      p.e_to_p_bw_ratio      = v->as_double(p.e_to_p_bw_ratio);

    if (auto* v = root.get("gemm_mr"))  p.gemm_mr  = std::max<std::size_t>(1, v->as_size(p.gemm_mr));
    if (auto* v = root.get("gemm_nr"))  p.gemm_nr  = std::max<std::size_t>(1, v->as_size(p.gemm_nr));
    if (auto* v = root.get("gemv_nr"))  p.gemv_nr  = std::max<std::size_t>(1, v->as_size(p.gemv_nr));
    if (auto* v = root.get("k_unroll")) p.k_unroll = std::max<std::size_t>(1, v->as_size(p.k_unroll));
    if (auto* v = root.get("tile_mc"))  p.tile_mc  = std::max<std::size_t>(1, v->as_size(p.tile_mc));
    if (auto* v = root.get("tile_nc"))  p.tile_nc  = std::max<std::size_t>(1, v->as_size(p.tile_nc));
    if (auto* v = root.get("tile_kc"))  p.tile_kc  = std::max<std::size_t>(1, v->as_size(p.tile_kc));
    if (auto* v = root.get("prefetch_distance_bytes")) p.prefetch_distance_bytes = v->as_size(p.prefetch_distance_bytes);
    if (auto* v = root.get("pack_b"))       p.pack_b       = v->as_bool(p.pack_b);
    if (auto* v = root.get("pack_vnni"))    p.pack_vnni    = v->as_bool(p.pack_vnni);
    if (auto* v = root.get("no_sleep"))     p.no_sleep     = v->as_bool(p.no_sleep);
    if (auto* v = root.get("numa_aware"))   p.numa_aware   = v->as_bool(p.numa_aware);
    if (auto* v = root.get("target_dtype")) p.target_dtype = v->as_string_or(p.target_dtype);
    if (auto* v = root.get("batch_size"))   p.batch_size   = v->as_size(p.batch_size);

    if (auto* v = root.get("p_core_gflops")) p.p_core_gflops = v->as_double(p.p_core_gflops);
    if (auto* v = root.get("e_core_gflops")) p.e_core_gflops = v->as_double(p.e_core_gflops);
    if (auto* v = root.get("e_to_p_ratio"))  p.e_to_p_ratio  = v->as_double(p.e_to_p_ratio);
    if (auto* v = root.get("mem_bw_gbps"))   p.mem_bw_gbps   = v->as_double(p.mem_bw_gbps);
    if (auto* v = root.get("local_mem_bw_gbps")) p.local_mem_bw_gbps = v->as_double(p.local_mem_bw_gbps);
    if (auto* v = root.get("peak_gflops"))       p.peak_gflops       = v->as_double(p.peak_gflops);
    if (auto* v = root.get("vnni_peak_gflops"))  p.vnni_peak_gflops  = v->as_double(p.vnni_peak_gflops);
    if (auto* v = root.get("ridge_ai_bf16"))     p.ridge_ai_bf16     = v->as_double(p.ridge_ai_bf16);
    if (auto* v = root.get("ridge_ai_q8"))       p.ridge_ai_q8       = v->as_double(p.ridge_ai_q8);
    if (auto* v = root.get("ridge_batch_bf16"))  p.ridge_batch_bf16  = v->as_size(p.ridge_batch_bf16);
    if (auto* v = root.get("ridge_batch_q8"))    p.ridge_batch_q8    = v->as_size(p.ridge_batch_q8);
    if (auto* v = root.get("machine_tier")) {
        std::string t = v->as_string_or("mid_range");
        if (t == "low_end") p.machine_tier = MachineTier::LowEnd;
        else if (t == "high_end_server") p.machine_tier = MachineTier::HighEndServer;
        else p.machine_tier = MachineTier::MidRange;
    }
    if (auto* v = root.get("optimal_gemv_threads")) p.optimal_gemv_threads = v->as_size(p.optimal_gemv_threads);
    if (auto* v = root.get("optimal_gemm_threads")) p.optimal_gemm_threads = v->as_size(p.optimal_gemm_threads);

    if (auto* v = root.get("cores"); v && v->is_array() && !v->as_array().empty()) {
        p.cores.clear();
        for (const auto& elem : v->as_array()) {
            if (!elem.is_object()) continue;
            CoreInfo ci;
            if (auto* x = elem.get("os_cpu_id"))       ci.os_cpu_id       = static_cast<std::uint32_t>(x->as_size());
            if (auto* x = elem.get("numa_node"))       ci.numa_node       = static_cast<std::uint32_t>(x->as_size());
            if (auto* x = elem.get("processor_group")) ci.processor_group = static_cast<std::uint16_t>(x->as_size());
            if (auto* x = elem.get("kind"))            ci.kind            = (x->as_string_or("P") == "E") ? CoreKind::Efficiency : CoreKind::Performance;
            if (auto* x = elem.get("speed_weight"))    ci.speed_weight    = x->as_double(1.0);
            p.cores.push_back(ci);
        }
    }

    if (auto* v = root.get("profile_schema_version")) {
        p.profile_schema_version = static_cast<std::uint32_t>(v->as_size(4));
    } else {
        p.profile_schema_version = 4;
    }

    // Schema v6: fingerprint, attention & thread-pool profiles (absent in v4/v5 -> live/AOT defaults)
    if (auto* fp_v = root.get("fingerprint"); fp_v && fp_v->is_object()) {
        ProfileFingerprint fp;
        if (auto* x = fp_v->get("cpu_model"))          fp.cpu_model          = x->as_string_or("");
        if (auto* x = fp_v->get("isa_name"))           fp.isa_name           = x->as_string_or("");
        if (auto* x = fp_v->get("primary_gpu_name"))   fp.primary_gpu_name   = x->as_string_or("");
        if (auto* x = fp_v->get("primary_gpu_driver")) fp.primary_gpu_driver = x->as_string_or("");
        if (auto* x = fp_v->get("kernel_abi_version")) fp.kernel_abi_version = x->as_string_or("");
        if (auto* x = fp_v->get("probed_timestamp"))   fp.probed_timestamp   = x->as_string_or("");
        p.fingerprint = std::move(fp);
    } else {
        // Legacy profile: no recorded fingerprint -> treat as "unknown" (never reported stale)
        p.fingerprint = ProfileFingerprint{};
        p.fingerprint.cpu_model = p.cpu_model;
        p.fingerprint.isa_name  = isa_name(p.best_isa);
    }
    if (auto* at_v = root.get("attention"); at_v && at_v->is_object()) {
        auto& a = p.attention;
        if (auto* x = at_v->get("tuned"))                 a.tuned                 = x->as_bool(a.tuned);
        if (auto* x = at_v->get("cpu_tile_bc"))           a.cpu_tile_bc           = std::clamp<std::size_t>(x->as_size(a.cpu_tile_bc), 8, 64);
        if (auto* x = at_v->get("cpu_prefill_tile_bc"))   a.cpu_prefill_tile_bc   = std::min<std::size_t>(64, x->as_size(0));
        if (auto* x = at_v->get("split_kv_min_len"))      a.split_kv_min_len      = std::max<std::size_t>(64, x->as_size(a.split_kv_min_len));
        if (auto* x = at_v->get("split_kv_max_splits"))   a.split_kv_max_splits   = std::clamp<std::size_t>(x->as_size(a.split_kv_max_splits), 2, 64);
        if (auto* x = at_v->get("cpu_prefill_chunk"))     a.cpu_prefill_chunk     = x->as_size(a.cpu_prefill_chunk);
        if (auto* x = at_v->get("cpu_attn_gflops_hd64"))  a.cpu_attn_gflops_hd64  = x->as_double(0.0);
        if (auto* x = at_v->get("cpu_attn_gflops_hd128")) a.cpu_attn_gflops_hd128 = x->as_double(0.0);
        if (auto* x = at_v->get("cpu_attn_gflops_hd256")) a.cpu_attn_gflops_hd256 = x->as_double(0.0);
        if (auto* x = at_v->get("gpu_attn_gflops_hd64"))  a.gpu_attn_gflops_hd64  = x->as_double(0.0);
        if (auto* x = at_v->get("gpu_attn_gflops_hd128")) a.gpu_attn_gflops_hd128 = x->as_double(0.0);
        if (auto* x = at_v->get("gpu_attn_gflops_hd256")) a.gpu_attn_gflops_hd256 = x->as_double(0.0);
        if (auto* x = at_v->get("gpu_kv_sync_fixed_us"))  a.gpu_kv_sync_fixed_us  = x->as_double(0.0);
        if (auto* x = at_v->get("gpu_kv_sync_bw_gbps"))   a.gpu_kv_sync_bw_gbps   = x->as_double(0.0);
    }
    if (auto* tp_v = root.get("threadpool"); tp_v && tp_v->is_object()) {
        auto& t = p.threadpool;
        if (auto* x = tp_v->get("tuned"))              t.tuned              = x->as_bool(t.tuned);
        if (auto* x = tp_v->get("no_sleep"))           t.no_sleep           = x->as_bool(t.no_sleep);
        if (auto* x = tp_v->get("steal_subchunks"))    t.steal_subchunks    = std::clamp<std::size_t>(x->as_size(t.steal_subchunks), 1, 16);
        if (auto* x = tp_v->get("gemv_grain_rows"))    t.gemv_grain_rows    = x->as_size(t.gemv_grain_rows);
        if (auto* x = tp_v->get("barrier_latency_us")) t.barrier_latency_us = x->as_double(0.0);
        if (auto* x = tp_v->get("single_core_gbps"))   t.single_core_gbps   = x->as_double(0.0);
    } else {
        p.threadpool.no_sleep = p.no_sleep;
    }

    if (auto* acc_v = root.get("accelerators"); acc_v && acc_v->is_array()) {
        p.accelerators.clear();
        for (const auto& elem : acc_v->as_array()) {
            if (!elem.is_object()) continue;
            hal::AcceleratorProfile ap;
            if (auto* x = elem.get("device_class")) {
                auto s = x->as_string_or("cpu");
                ap.caps.device_class = (s == "gpu") ? hal::DeviceClass::GPU
                                     : (s == "npu") ? hal::DeviceClass::NPU
                                                    : hal::DeviceClass::CPU;
            }
            if (auto* x = elem.get("backend"))          ap.caps.backend          = hal::parse_backend_kind(x->as_string_or("cpu"));
            if (auto* x = elem.get("name"))             ap.caps.name             = x->as_string_or("Unknown");
            if (auto* x = elem.get("vendor"))           ap.caps.vendor           = x->as_string_or("Unknown");
            if (auto* x = elem.get("driver_ver"))       ap.caps.driver_ver       = x->as_string_or("");
            if (auto* x = elem.get("available"))        ap.caps.available        = x->as_bool(false);
            if (auto* x = elem.get("is_uma"))           ap.caps.is_uma           = x->as_bool(false);
            if (auto* x = elem.get("supports_zero_copy")) ap.caps.supports_zero_copy = x->as_bool(false);
            if (auto* x = elem.get("supports_fp16"))    ap.caps.supports_fp16    = x->as_bool(false);
            if (auto* x = elem.get("supports_bf16"))    ap.caps.supports_bf16    = x->as_bool(false);
            if (auto* x = elem.get("supports_int8_dp4a")) ap.caps.supports_int8_dp4a = x->as_bool(false);
            if (auto* x = elem.get("supports_int4"))    ap.caps.supports_int4    = x->as_bool(false);
            if (auto* x = elem.get("supports_image2d")) ap.caps.supports_image2d = x->as_bool(false);
            if (auto* x = elem.get("supports_tensor_cores")) ap.caps.supports_tensor_cores = x->as_bool(false);
            if (auto* x = elem.get("supports_graph_exec"))   ap.caps.supports_graph_exec   = x->as_bool(false);
            if (auto* x = elem.get("compute_units"))    ap.caps.compute_units    = static_cast<std::uint32_t>(x->as_size());
            if (auto* x = elem.get("max_clock_mhz"))    ap.caps.max_clock_mhz    = static_cast<std::uint32_t>(x->as_size());
            if (auto* x = elem.get("global_mem_mb"))    ap.caps.global_mem_mb    = x->as_size();
            if (auto* x = elem.get("local_sram_kb"))    ap.caps.local_sram_kb    = x->as_size();
            if (auto* x = elem.get("launch_latency_us")) ap.launch_latency_us    = x->as_double(10.0);
            if (auto* x = elem.get("sync_latency_us"))  ap.sync_latency_us       = x->as_double(5.0);
            if (auto* x = elem.get("cache_flush_us"))   ap.cache_flush_us        = x->as_double(2.0);
            if (auto* x = elem.get("h2d_bw_gbps"))      ap.h2d_bw_gbps           = x->as_double(0.0);
            if (auto* x = elem.get("d2h_bw_gbps"))      ap.d2h_bw_gbps           = x->as_double(0.0);
            if (auto* x = elem.get("peak_fp32_gflops")) ap.peak_fp32_gflops      = x->as_double(0.0);
            if (auto* x = elem.get("peak_fp16_gflops")) ap.peak_fp16_gflops      = x->as_double(0.0);
            if (auto* x = elem.get("peak_bf16_gflops")) ap.peak_bf16_gflops      = x->as_double(0.0);
            if (auto* x = elem.get("peak_int8_gops"))   ap.peak_int8_gops        = x->as_double(0.0);
            if (auto* x = elem.get("peak_int4_gops"))   ap.peak_int4_gops        = x->as_double(0.0);
            if (auto* x = elem.get("mem_bw_gbps"))      ap.mem_bw_gbps           = x->as_double(0.0);
            if (auto* x = elem.get("thermal_derate"))   ap.thermal_derate        = x->as_double(1.0);
            if (auto* x = elem.get("tile_m"))           ap.tile_m                = x->as_size(32);
            if (auto* x = elem.get("tile_n"))           ap.tile_n                = x->as_size(64);
            if (auto* x = elem.get("tile_k"))           ap.tile_k                = x->as_size(32);
            if (auto* x = elem.get("wg_x"))             ap.wg_x                  = x->as_size(16);
            if (auto* x = elem.get("wg_y"))             ap.wg_y                  = x->as_size(16);
            if (auto* x = elem.get("gemv_split_k"))     ap.gemv_split_k          = x->as_size(4);
            if (auto* x = elem.get("npu_chunk_m"))      ap.npu_chunk_m           = x->as_size(128);
            if (auto* x = elem.get("use_image2d"))      ap.use_image2d           = x->as_bool(false);
            if (auto* x = elem.get("ridge_ai_fp16"))    ap.ridge_ai_fp16         = x->as_double(16.0);
            if (auto* x = elem.get("ridge_ai_q8"))      ap.ridge_ai_q8           = x->as_double(32.0);
            if (auto* x = elem.get("ridge_ai_q4"))      ap.ridge_ai_q4           = x->as_double(64.0);
            if (auto* x = elem.get("device_index"))     ap.caps.device_index     = static_cast<std::uint32_t>(x->as_size(0));
            if (auto* x = elem.get("gemv_rows_wg"))     ap.gemv_rows_wg          = x->as_size(4);
            if (auto* x = elem.get("gpu_prefill_chunk_tok"))    ap.gpu_prefill_chunk_tok    = x->as_size(0);
            if (auto* x = elem.get("kv_export_bw_gbps"))        ap.kv_export_bw_gbps        = x->as_double(0.0);
            if (auto* x = elem.get("kv_export_fixed_us"))       ap.kv_export_fixed_us       = x->as_double(0.0);
            if (auto* x = elem.get("sustained_thermal_derate")) ap.sustained_thermal_derate = x->as_double(0.0);
            if (auto* x = elem.get("p2p_bw_gbps"))              ap.p2p_bw_gbps              = x->as_double(0.0);
            if (auto* x = elem.get("npu_compile_latency_ms"))   ap.npu_compile_latency_ms   = x->as_double(0.0);
            if (auto* x = elem.get("npu_min_m"))                ap.npu_min_m                = x->as_size(0);
            if (auto* x = elem.get("gemv_max_m"))               ap.gemv_max_m               = std::clamp<std::size_t>(x->as_size(4), 1, 64);
            if (auto* x = elem.get("use_subgroup_red"))         ap.use_subgroup_red         = x->as_bool(false);
            if (auto* x = elem.get("flash_attn_gflops_hd64"))   ap.flash_attn_gflops_hd64   = x->as_double(0.0);
            if (auto* x = elem.get("flash_attn_gflops_hd128"))  ap.flash_attn_gflops_hd128  = x->as_double(0.0);
            if (auto* x = elem.get("flash_attn_gflops_hd256"))  ap.flash_attn_gflops_hd256  = x->as_double(0.0);
            if (auto* x = elem.get("deep_profiled"))            ap.deep_profiled            = x->as_bool(false);
            if (auto* x = elem.get("supports_subgroups"))       ap.caps.supports_subgroups  = x->as_bool(false);
            if (auto* x = elem.get("supports_p2p"))             ap.caps.supports_p2p        = x->as_bool(false);
            p.accelerators.push_back(std::move(ap));
        }
    }

    if (auto* cm_v = root.get("contention_matrix"); cm_v && cm_v->is_array()) {
        p.contention_matrix.clear();
        for (const auto& elem : cm_v->as_array()) {
            if (!elem.is_object()) continue;
            hal::ContentionEntry ce;
            if (auto* x = elem.get("subset_mask"))       ce.subset_mask       = static_cast<std::uint8_t>(x->as_size());
            if (auto* x = elem.get("cpu_eff_gflops"))    ce.cpu_eff_gflops    = x->as_double(0.0);
            if (auto* x = elem.get("gpu_eff_gflops"))    ce.gpu_eff_gflops    = x->as_double(0.0);
            if (auto* x = elem.get("npu_eff_gflops"))    ce.npu_eff_gflops    = x->as_double(0.0);
            if (auto* x = elem.get("cpu_eff_bw_gbps"))   ce.cpu_eff_bw_gbps   = x->as_double(0.0);
            if (auto* x = elem.get("gpu_eff_bw_gbps"))   ce.gpu_eff_bw_gbps   = x->as_double(0.0);
            if (auto* x = elem.get("npu_eff_bw_gbps"))   ce.npu_eff_bw_gbps   = x->as_double(0.0);
            if (auto* x = elem.get("aggregate_gflops"))  ce.aggregate_gflops  = x->as_double(0.0);
            if (auto* x = elem.get("aggregate_bw_gbps")) ce.aggregate_bw_gbps = x->as_double(0.0);
            if (auto* x = elem.get("quantized"))         ce.quantized         = x->as_bool(false);
            p.contention_matrix.push_back(ce);
        }
    }

    if (auto* dr_v = root.get("dtype_rooflines"); dr_v && dr_v->is_array()) {
        p.dtype_rooflines.clear();
        for (const auto& elem : dr_v->as_array()) {
            if (!elem.is_object()) continue;
            DtypeRooflineEntry de;
            if (auto* x = elem.get("dtype"))               de.dtype               = x->as_string_or("");
            if (auto* x = elem.get("bytes_per_elem"))      de.bytes_per_elem      = x->as_double(2.0);
            if (auto* x = elem.get("cpu_prefill_gflops"))  de.cpu_prefill_gflops  = x->as_double(0.0);
            if (auto* x = elem.get("cpu_roofline_gflops")) de.cpu_roofline_gflops = x->as_double(0.0);
            if (auto* x = elem.get("cpu_prefill_eff_pct")) de.cpu_prefill_eff_pct = x->as_double(0.0);
            if (auto* x = elem.get("cpu_decode_gbps"))     de.cpu_decode_gbps     = x->as_double(0.0);
            if (auto* x = elem.get("cpu_decode_eff_pct"))  de.cpu_decode_eff_pct  = x->as_double(0.0);
            if (auto* x = elem.get("gpu_prefill_gflops"))  de.gpu_prefill_gflops  = x->as_double(0.0);
            if (auto* x = elem.get("gpu_roofline_gflops")) de.gpu_roofline_gflops = x->as_double(0.0);
            if (auto* x = elem.get("gpu_prefill_eff_pct")) de.gpu_prefill_eff_pct = x->as_double(0.0);
            if (auto* x = elem.get("gpu_decode_gbps"))     de.gpu_decode_gbps     = x->as_double(0.0);
            if (auto* x = elem.get("gpu_decode_eff_pct"))  de.gpu_decode_eff_pct  = x->as_double(0.0);
            if (auto* x = elem.get("npu_prefill_gflops"))  de.npu_prefill_gflops  = x->as_double(0.0);
            if (auto* x = elem.get("cpu_decode_gbps_aliased")) de.cpu_decode_gbps_aliased = x->as_double(0.0);
            // Schema v6 per-dtype CPU policy (v5 entries inherit the analytical default)
            de.cpu = p.default_cpu_policy(de.dtype);
            if (auto* cp = elem.get("cpu_policy"); cp && cp->is_object()) {
                auto& c = de.cpu;
                if (auto* x = cp->get("tuned"))               c.tuned               = x->as_bool(false);
                if (auto* x = cp->get("gemv_nr"))             c.gemv_nr             = std::clamp<std::size_t>(x->as_size(c.gemv_nr), 1, 16);
                if (auto* x = cp->get("gemv_nr_aliased"))     c.gemv_nr_aliased     = std::clamp<std::size_t>(x->as_size(c.gemv_nr_aliased), 1, 16);
                if (auto* x = cp->get("gemv_k_unroll"))       c.gemv_k_unroll       = std::clamp<std::size_t>(x->as_size(c.gemv_k_unroll), 1, 16);
                // Profiles older than v7 have one unroll for both strides: never mix in a compiled aliased value
                if (cp->get("gemv_k_unroll")) c.gemv_k_unroll_aliased = 0;
                if (auto* x = cp->get("gemv_k_unroll_aliased")) c.gemv_k_unroll_aliased = std::min<std::size_t>(x->as_size(0), 16);
                if (auto* x = cp->get("gemv_prefetch_bytes")) c.gemv_prefetch_bytes = x->as_size(c.gemv_prefetch_bytes);
                c.gemv_prefetch_bytes_aliased = c.gemv_prefetch_bytes;
                if (auto* x = cp->get("gemv_prefetch_bytes_aliased")) c.gemv_prefetch_bytes_aliased = x->as_size(c.gemv_prefetch_bytes_aliased);
                if (auto* x = cp->get("gemv_prefetch_hint"))  c.gemv_prefetch_hint  = parse_prefetch_hint(x->as_string_or("none"));
                c.gemv_prefetch_hint_aliased = c.gemv_prefetch_hint;
                if (auto* x = cp->get("gemv_prefetch_hint_aliased"))  c.gemv_prefetch_hint_aliased  = parse_prefetch_hint(x->as_string_or("none"));
                if (auto* x = cp->get("gemv_threads"))        c.gemv_threads        = x->as_size(0);
                if (auto* x = cp->get("gemm_mr"))             c.gemm_mr             = std::clamp<std::size_t>(x->as_size(c.gemm_mr), 1, 16);
                if (auto* x = cp->get("gemm_nr"))             c.gemm_nr             = std::clamp<std::size_t>(x->as_size(c.gemm_nr), 1, 16);
                if (auto* x = cp->get("gemm_mc"))             c.gemm_mc             = x->as_size(c.gemm_mc);
                if (auto* x = cp->get("gemm_kb_blocks"))      c.gemm_kb_blocks      = x->as_size(c.gemm_kb_blocks);
                if (auto* x = cp->get("vnni_pack_min_m"))     c.vnni_pack_min_m     = x->as_size(c.vnni_pack_min_m);
                if (auto* x = cp->get("swiglu_contiguous"))   c.swiglu_contiguous   = x->as_bool(c.swiglu_contiguous);
                if (auto* x = cp->get("direct_bf16_act"))     c.direct_bf16_act     = x->as_bool(c.direct_bf16_act);
            }
            if (auto* gp = elem.get("gpu_policy"); gp && gp->is_object()) {
                auto& g = de.gpu;
                if (auto* x = gp->get("tuned"))            g.tuned            = x->as_bool(false);
                if (auto* x = gp->get("best_backend"))     g.best_backend     = x->as_string_or("");
                if (auto* x = gp->get("prefill_variant"))  g.prefill_variant  = x->as_string_or("");
                if (auto* x = gp->get("decode_variant"))   g.decode_variant   = x->as_string_or("");
                if (auto* x = gp->get("gemv_max_m"))       g.gemv_max_m       = std::clamp<std::size_t>(x->as_size(4), 1, 64);
                if (auto* x = gp->get("gemv_split_k"))     g.gemv_split_k     = std::clamp<std::size_t>(x->as_size(1), 1, 16);
                if (auto* x = gp->get("use_image2d"))      g.use_image2d      = x->as_bool(false);
                if (auto* x = gp->get("use_subgroup_red")) g.use_subgroup_red = x->as_bool(false);
            }
            if (!de.dtype.empty()) p.dtype_rooflines.push_back(std::move(de));
        }
    }

    if (auto* sr_v = root.get("subset_rooflines"); sr_v && sr_v->is_array()) {
        p.subset_rooflines.clear();
        for (const auto& elem : sr_v->as_array()) {
            if (!elem.is_object()) continue;
            SubsetRooflineEntry se;
            if (auto* x = elem.get("subset_mask"))      se.subset_mask      = static_cast<std::uint8_t>(x->as_size(1));
            if (auto* x = elem.get("label"))            se.label            = x->as_string_or("");
            if (auto* x = elem.get("peak_gflops"))      se.peak_gflops      = x->as_double(0.0);
            if (auto* x = elem.get("mem_bw_gbps"))      se.mem_bw_gbps      = x->as_double(0.0);
            if (auto* x = elem.get("recommended_mode")) se.recommended_mode = x->as_string_or("");
            if (!se.label.empty()) p.subset_rooflines.push_back(std::move(se));
        }
    }

    // Schema v7: absent in older files, which keeps both lists empty
    if (auto* v = root.get("physical_devices"); v && v->is_array())
        for (const auto& e : v->as_array()) if (e.is_object()) p.physical_devices.push_back(physical_device_from_json(e));
    if (auto* v = root.get("ceilings"); v && v->is_array())
        for (const auto& e : v->as_array()) if (e.is_object()) p.ceilings.push_back(ceiling_from_json(e));

    p.compute_roofline_metrics();
#if defined(__ANDROID__)
    p.no_sleep = false;
#endif
    p.apply_env_overrides();
    return p;
}

Status HardwareProfile::save_json(const std::filesystem::path& path) const {
    std::ofstream f(path);
    if (!f) return fail(ErrorCode::IoError, "Cannot write hardware profile: " + path.string());

    auto esc = [](const std::string& s) {
        std::string o;
        o.reserve(s.size() + 8);
        for (unsigned char c : s) {
            if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(static_cast<char>(c)); }
            else if (c == '\n') o += "\\n";
            else if (c == '\r') o += "\\r";
            else if (c == '\t') o += "\\t";
            else if (c >= 0x20) o.push_back(static_cast<char>(c));
        }
        return o;
    };

    f << "{\n";
    f << "  \"cpu_vendor\": \"" << esc(cpu_vendor) << "\",\n";
    f << "  \"cpu_model\": \"" << esc(cpu_model) << "\",\n";
    f << "  \"best_isa\": \"" << isa_name(best_isa) << "\",\n";
    f << "  \"has_avx2\": " << (has_avx2 ? "true" : "false") << ",\n";
    f << "  \"has_fma\": " << (has_fma ? "true" : "false") << ",\n";
    f << "  \"has_avx_vnni\": " << (has_avx_vnni ? "true" : "false") << ",\n";
    f << "  \"has_avx512f\": " << (has_avx512f ? "true" : "false") << ",\n";
    f << "  \"has_avx512_bf16\": " << (has_avx512_bf16 ? "true" : "false") << ",\n";
    f << "  \"has_avx512_vnni\": " << (has_avx512_vnni ? "true" : "false") << ",\n";
    f << "  \"has_amx_tile\": " << (has_amx_tile ? "true" : "false") << ",\n";
    f << "  \"has_amx_bf16\": " << (has_amx_bf16 ? "true" : "false") << ",\n";
    f << "  \"has_amx_int8\": " << (has_amx_int8 ? "true" : "false") << ",\n";
    f << "  \"has_neon\": " << (has_neon ? "true" : "false") << ",\n";
    f << "  \"has_neon_dotprod\": " << (has_neon_dotprod ? "true" : "false") << ",\n";
    f << "  \"has_neon_i8mm\": " << (has_neon_i8mm ? "true" : "false") << ",\n";
    f << "  \"has_neon_bf16\": " << (has_neon_bf16 ? "true" : "false") << ",\n";
    f << "  \"has_sve\": " << (has_sve ? "true" : "false") << ",\n";
    f << "  \"has_sve2\": " << (has_sve2 ? "true" : "false") << ",\n";
    f << "  \"has_sve_bf16\": " << (has_sve_bf16 ? "true" : "false") << ",\n";
    f << "  \"has_sve_i8mm\": " << (has_sve_i8mm ? "true" : "false") << ",\n";
    f << "  \"sve_vl_bits\": " << sve_vl_bits << ",\n";
    f << "  \"is_amd\": " << (is_amd ? "true" : "false") << ",\n";
    f << "  \"amd_zen_gen\": " << amd_zen_gen << ",\n";
    f << "  \"physical_cores\": " << physical_cores << ",\n";
    f << "  \"logical_cores\": " << logical_cores << ",\n";
    f << "  \"p_core_count\": " << p_core_count << ",\n";
    f << "  \"e_core_count\": " << e_core_count << ",\n";
    f << "  \"numa_nodes\": " << numa_nodes << ",\n";
    f << "  \"ram_mb\": " << ram_mb << ",\n";
    f << "  \"l1d_bytes\": " << l1d_bytes << ",\n";
    f << "  \"l2_bytes\": " << l2_bytes << ",\n";
    f << "  \"l3_bytes\": " << l3_bytes << ",\n";
    f << "  \"cache_line_bytes\": " << cache_line_bytes << ",\n";
    f << "  \"l1d_ways\": " << l1d_ways << ",\n";
    f << "  \"l1d_way_bytes\": " << l1d_way_bytes << ",\n";
    f << "  \"l2_ways\": " << l2_ways << ",\n";
    f << "  \"numa_remote_bw_ratio\": " << numa_remote_bw_ratio << ",\n";
    f << "  \"e_to_p_bw_ratio\": " << e_to_p_bw_ratio << ",\n";
    f << "  \"gemm_mr\": " << gemm_mr << ",\n";
    f << "  \"gemm_nr\": " << gemm_nr << ",\n";
    f << "  \"gemv_nr\": " << gemv_nr << ",\n";
    f << "  \"k_unroll\": " << k_unroll << ",\n";
    f << "  \"tile_mc\": " << tile_mc << ",\n";
    f << "  \"tile_nc\": " << tile_nc << ",\n";
    f << "  \"tile_kc\": " << tile_kc << ",\n";
    f << "  \"prefetch_distance_bytes\": " << prefetch_distance_bytes << ",\n";
    f << "  \"pack_b\": " << (pack_b ? "true" : "false") << ",\n";
    f << "  \"pack_vnni\": " << (pack_vnni ? "true" : "false") << ",\n";
    f << "  \"no_sleep\": " << (no_sleep ? "true" : "false") << ",\n";
    f << "  \"numa_aware\": " << (numa_aware ? "true" : "false") << ",\n";
    f << "  \"target_dtype\": \"" << esc(target_dtype) << "\",\n";
    f << "  \"batch_size\": " << batch_size << ",\n";
    f << "  \"p_core_gflops\": " << p_core_gflops << ",\n";
    f << "  \"e_core_gflops\": " << e_core_gflops << ",\n";
    f << "  \"e_to_p_ratio\": " << e_to_p_ratio << ",\n";
    f << "  \"mem_bw_gbps\": " << mem_bw_gbps << ",\n";
    f << "  \"local_mem_bw_gbps\": " << local_mem_bw_gbps << ",\n";
    f << "  \"peak_gflops\": " << peak_gflops << ",\n";
    f << "  \"vnni_peak_gflops\": " << vnni_peak_gflops << ",\n";
    f << "  \"ridge_ai_bf16\": " << ridge_ai_bf16 << ",\n";
    f << "  \"ridge_ai_q8\": " << ridge_ai_q8 << ",\n";
    f << "  \"ridge_batch_bf16\": " << ridge_batch_bf16 << ",\n";
    f << "  \"ridge_batch_q8\": " << ridge_batch_q8 << ",\n";
    f << "  \"machine_tier\": \"" << machine_tier_name(machine_tier) << "\",\n";
    f << "  \"optimal_gemv_threads\": " << optimal_gemv_threads << ",\n";
    f << "  \"optimal_gemm_threads\": " << optimal_gemm_threads << ",\n";
    f << "  \"cores\": [\n";
    for (std::size_t i = 0; i < cores.size(); ++i) {
        const auto& c = cores[i];
        f << "    {\"os_cpu_id\": " << c.os_cpu_id
          << ", \"numa_node\": " << c.numa_node
          << ", \"processor_group\": " << c.processor_group
          << ", \"kind\": \"" << (c.kind == CoreKind::Efficiency ? "E" : "P") << "\""
          << ", \"speed_weight\": " << c.speed_weight << "}"
          << (i + 1 < cores.size() ? "," : "") << "\n";
    }
    f << "  ],\n";
    f << "  \"profile_schema_version\": " << kProfileSchemaVersion << ",\n";
    f << "  \"fingerprint\": {"
      << "\"cpu_model\": \"" << esc(fingerprint.cpu_model) << "\", "
      << "\"isa_name\": \"" << esc(fingerprint.isa_name) << "\", "
      << "\"primary_gpu_name\": \"" << esc(fingerprint.primary_gpu_name) << "\", "
      << "\"primary_gpu_driver\": \"" << esc(fingerprint.primary_gpu_driver) << "\", "
      << "\"kernel_abi_version\": \"" << esc(fingerprint.kernel_abi_version) << "\", "
      << "\"probed_timestamp\": \"" << esc(fingerprint.probed_timestamp) << "\"},\n";
    f << "  \"attention\": {"
      << "\"tuned\": " << (attention.tuned ? "true" : "false") << ", "
      << "\"cpu_tile_bc\": " << attention.cpu_tile_bc << ", "
      << "\"cpu_prefill_tile_bc\": " << attention.cpu_prefill_tile_bc << ", "
      << "\"split_kv_min_len\": " << attention.split_kv_min_len << ", "
      << "\"split_kv_max_splits\": " << attention.split_kv_max_splits << ", "
      << "\"cpu_prefill_chunk\": " << attention.cpu_prefill_chunk << ", "
      << "\"cpu_attn_gflops_hd64\": " << attention.cpu_attn_gflops_hd64 << ", "
      << "\"cpu_attn_gflops_hd128\": " << attention.cpu_attn_gflops_hd128 << ", "
      << "\"cpu_attn_gflops_hd256\": " << attention.cpu_attn_gflops_hd256 << ", "
      << "\"gpu_attn_gflops_hd64\": " << attention.gpu_attn_gflops_hd64 << ", "
      << "\"gpu_attn_gflops_hd128\": " << attention.gpu_attn_gflops_hd128 << ", "
      << "\"gpu_attn_gflops_hd256\": " << attention.gpu_attn_gflops_hd256 << ", "
      << "\"gpu_kv_sync_fixed_us\": " << attention.gpu_kv_sync_fixed_us << ", "
      << "\"gpu_kv_sync_bw_gbps\": " << attention.gpu_kv_sync_bw_gbps << "},\n";
    f << "  \"threadpool\": {"
      << "\"tuned\": " << (threadpool.tuned ? "true" : "false") << ", "
      << "\"no_sleep\": " << (threadpool.no_sleep ? "true" : "false") << ", "
      << "\"steal_subchunks\": " << threadpool.steal_subchunks << ", "
      << "\"gemv_grain_rows\": " << threadpool.gemv_grain_rows << ", "
      << "\"barrier_latency_us\": " << threadpool.barrier_latency_us << ", "
      << "\"single_core_gbps\": " << threadpool.single_core_gbps << "},\n";
    f << "  \"accelerators\": [\n";
    for (std::size_t i = 0; i < accelerators.size(); ++i) {
        const auto& a = accelerators[i];
        f << "    {"
          << "\"device_class\": \"" << hal::device_class_name(a.caps.device_class) << "\", "
          << "\"backend\": \"" << hal::backend_kind_name(a.caps.backend) << "\", "
          << "\"name\": \"" << esc(a.caps.name) << "\", "
          << "\"vendor\": \"" << esc(a.caps.vendor) << "\", "
          << "\"driver_ver\": \"" << esc(a.caps.driver_ver) << "\", "
          << "\"available\": " << (a.caps.available ? "true" : "false") << ", "
          << "\"is_uma\": " << (a.caps.is_uma ? "true" : "false") << ", "
          << "\"supports_zero_copy\": " << (a.caps.supports_zero_copy ? "true" : "false") << ", "
          << "\"supports_fp16\": " << (a.caps.supports_fp16 ? "true" : "false") << ", "
          << "\"supports_bf16\": " << (a.caps.supports_bf16 ? "true" : "false") << ", "
          << "\"supports_int8_dp4a\": " << (a.caps.supports_int8_dp4a ? "true" : "false") << ", "
          << "\"supports_int4\": " << (a.caps.supports_int4 ? "true" : "false") << ", "
          << "\"supports_image2d\": " << (a.caps.supports_image2d ? "true" : "false") << ", "
          << "\"supports_tensor_cores\": " << (a.caps.supports_tensor_cores ? "true" : "false") << ", "
          << "\"supports_graph_exec\": " << (a.caps.supports_graph_exec ? "true" : "false") << ", "
          << "\"compute_units\": " << a.caps.compute_units << ", "
          << "\"max_clock_mhz\": " << a.caps.max_clock_mhz << ", "
          << "\"global_mem_mb\": " << a.caps.global_mem_mb << ", "
          << "\"local_sram_kb\": " << a.caps.local_sram_kb << ", "
          << "\"launch_latency_us\": " << a.launch_latency_us << ", "
          << "\"sync_latency_us\": " << a.sync_latency_us << ", "
          << "\"cache_flush_us\": " << a.cache_flush_us << ", "
          << "\"h2d_bw_gbps\": " << a.h2d_bw_gbps << ", "
          << "\"d2h_bw_gbps\": " << a.d2h_bw_gbps << ", "
          << "\"peak_fp32_gflops\": " << a.peak_fp32_gflops << ", "
          << "\"peak_fp16_gflops\": " << a.peak_fp16_gflops << ", "
          << "\"peak_bf16_gflops\": " << a.peak_bf16_gflops << ", "
          << "\"peak_int8_gops\": " << a.peak_int8_gops << ", "
          << "\"peak_int4_gops\": " << a.peak_int4_gops << ", "
          << "\"mem_bw_gbps\": " << a.mem_bw_gbps << ", "
          << "\"thermal_derate\": " << a.thermal_derate << ", "
          << "\"tile_m\": " << a.tile_m << ", "
          << "\"tile_n\": " << a.tile_n << ", "
          << "\"tile_k\": " << a.tile_k << ", "
          << "\"wg_x\": " << a.wg_x << ", "
          << "\"wg_y\": " << a.wg_y << ", "
          << "\"gemv_split_k\": " << a.gemv_split_k << ", "
          << "\"npu_chunk_m\": " << a.npu_chunk_m << ", "
          << "\"use_image2d\": " << (a.use_image2d ? "true" : "false") << ", "
          << "\"ridge_ai_fp16\": " << a.ridge_ai_fp16 << ", "
          << "\"ridge_ai_q8\": " << a.ridge_ai_q8 << ", "
          << "\"ridge_ai_q4\": " << a.ridge_ai_q4 << ", "
          << "\"device_index\": " << a.caps.device_index << ", "
          << "\"supports_subgroups\": " << (a.caps.supports_subgroups ? "true" : "false") << ", "
          << "\"supports_p2p\": " << (a.caps.supports_p2p ? "true" : "false") << ", "
          << "\"gemv_rows_wg\": " << a.gemv_rows_wg << ", "
          << "\"gpu_prefill_chunk_tok\": " << a.gpu_prefill_chunk_tok << ", "
          << "\"kv_export_bw_gbps\": " << a.kv_export_bw_gbps << ", "
          << "\"kv_export_fixed_us\": " << a.kv_export_fixed_us << ", "
          << "\"sustained_thermal_derate\": " << a.sustained_thermal_derate << ", "
          << "\"p2p_bw_gbps\": " << a.p2p_bw_gbps << ", "
          << "\"npu_compile_latency_ms\": " << a.npu_compile_latency_ms << ", "
          << "\"npu_min_m\": " << a.npu_min_m << ", "
          << "\"gemv_max_m\": " << a.gemv_max_m << ", "
          << "\"use_subgroup_red\": " << (a.use_subgroup_red ? "true" : "false") << ", "
          << "\"flash_attn_gflops_hd64\": " << a.flash_attn_gflops_hd64 << ", "
          << "\"flash_attn_gflops_hd128\": " << a.flash_attn_gflops_hd128 << ", "
          << "\"flash_attn_gflops_hd256\": " << a.flash_attn_gflops_hd256 << ", "
          << "\"deep_profiled\": " << (a.deep_profiled ? "true" : "false") << "}"
          << (i + 1 < accelerators.size() ? "," : "") << "\n";
    }
    f << "  ],\n";
    f << "  \"contention_matrix\": [\n";
    for (std::size_t i = 0; i < contention_matrix.size(); ++i) {
        const auto& ce = contention_matrix[i];
        f << "    {"
          << "\"subset_mask\": " << static_cast<int>(ce.subset_mask) << ", "
          << "\"cpu_eff_gflops\": " << ce.cpu_eff_gflops << ", "
          << "\"gpu_eff_gflops\": " << ce.gpu_eff_gflops << ", "
          << "\"npu_eff_gflops\": " << ce.npu_eff_gflops << ", "
          << "\"cpu_eff_bw_gbps\": " << ce.cpu_eff_bw_gbps << ", "
          << "\"gpu_eff_bw_gbps\": " << ce.gpu_eff_bw_gbps << ", "
          << "\"npu_eff_bw_gbps\": " << ce.npu_eff_bw_gbps << ", "
          << "\"aggregate_gflops\": " << ce.aggregate_gflops << ", "
          << "\"aggregate_bw_gbps\": " << ce.aggregate_bw_gbps << ", "
          << "\"quantized\": " << (ce.quantized ? "true" : "false") << "}"
          << (i + 1 < contention_matrix.size() ? "," : "") << "\n";
    }
    f << "  ],\n";
    f << "  \"dtype_rooflines\": [\n";
    for (std::size_t i = 0; i < dtype_rooflines.size(); ++i) {
        const auto& de = dtype_rooflines[i];
        f << "    {"
          << "\"dtype\": \"" << esc(de.dtype) << "\", "
          << "\"bytes_per_elem\": " << de.bytes_per_elem << ", "
          << "\"cpu_prefill_gflops\": " << de.cpu_prefill_gflops << ", "
          << "\"cpu_roofline_gflops\": " << de.cpu_roofline_gflops << ", "
          << "\"cpu_prefill_eff_pct\": " << de.cpu_prefill_eff_pct << ", "
          << "\"cpu_decode_gbps\": " << de.cpu_decode_gbps << ", "
          << "\"cpu_decode_eff_pct\": " << de.cpu_decode_eff_pct << ", "
          << "\"gpu_prefill_gflops\": " << de.gpu_prefill_gflops << ", "
          << "\"gpu_roofline_gflops\": " << de.gpu_roofline_gflops << ", "
          << "\"gpu_prefill_eff_pct\": " << de.gpu_prefill_eff_pct << ", "
          << "\"gpu_decode_gbps\": " << de.gpu_decode_gbps << ", "
          << "\"gpu_decode_eff_pct\": " << de.gpu_decode_eff_pct << ", "
          << "\"npu_prefill_gflops\": " << de.npu_prefill_gflops << ", "
          << "\"cpu_decode_gbps_aliased\": " << de.cpu_decode_gbps_aliased << ", "
          << "\"cpu_policy\": {"
          << "\"tuned\": " << (de.cpu.tuned ? "true" : "false") << ", "
          << "\"gemv_nr\": " << de.cpu.gemv_nr << ", "
          << "\"gemv_nr_aliased\": " << de.cpu.gemv_nr_aliased << ", "
          << "\"gemv_k_unroll\": " << de.cpu.gemv_k_unroll << ", "
          << "\"gemv_k_unroll_aliased\": " << de.cpu.gemv_k_unroll_aliased << ", "
          << "\"gemv_prefetch_bytes\": " << de.cpu.gemv_prefetch_bytes << ", "
          << "\"gemv_prefetch_bytes_aliased\": " << de.cpu.gemv_prefetch_bytes_aliased << ", "
          << "\"gemv_prefetch_hint\": \"" << prefetch_hint_name(de.cpu.gemv_prefetch_hint) << "\", "
          << "\"gemv_prefetch_hint_aliased\": \"" << prefetch_hint_name(de.cpu.gemv_prefetch_hint_aliased) << "\", "
          << "\"gemv_threads\": " << de.cpu.gemv_threads << ", "
          << "\"gemm_mr\": " << de.cpu.gemm_mr << ", "
          << "\"gemm_nr\": " << de.cpu.gemm_nr << ", "
          << "\"gemm_mc\": " << de.cpu.gemm_mc << ", "
          << "\"gemm_kb_blocks\": " << de.cpu.gemm_kb_blocks << ", "
          << "\"vnni_pack_min_m\": " << de.cpu.vnni_pack_min_m << ", "
          << "\"swiglu_contiguous\": " << (de.cpu.swiglu_contiguous ? "true" : "false") << ", "
          << "\"direct_bf16_act\": " << (de.cpu.direct_bf16_act ? "true" : "false") << "}, "
          << "\"gpu_policy\": {"
          << "\"tuned\": " << (de.gpu.tuned ? "true" : "false") << ", "
          << "\"best_backend\": \"" << esc(de.gpu.best_backend) << "\", "
          << "\"prefill_variant\": \"" << esc(de.gpu.prefill_variant) << "\", "
          << "\"decode_variant\": \"" << esc(de.gpu.decode_variant) << "\", "
          << "\"gemv_max_m\": " << de.gpu.gemv_max_m << ", "
          << "\"gemv_split_k\": " << de.gpu.gemv_split_k << ", "
          << "\"use_image2d\": " << (de.gpu.use_image2d ? "true" : "false") << ", "
          << "\"use_subgroup_red\": " << (de.gpu.use_subgroup_red ? "true" : "false") << "}}"
          << (i + 1 < dtype_rooflines.size() ? "," : "") << "\n";
    }
    f << "  ],\n";
    f << "  \"subset_rooflines\": [\n";
    for (std::size_t i = 0; i < subset_rooflines.size(); ++i) {
        const auto& se = subset_rooflines[i];
        f << "    {"
          << "\"subset_mask\": " << static_cast<int>(se.subset_mask) << ", "
          << "\"label\": \"" << esc(se.label) << "\", "
          << "\"peak_gflops\": " << se.peak_gflops << ", "
          << "\"mem_bw_gbps\": " << se.mem_bw_gbps << ", "
          << "\"recommended_mode\": \"" << esc(se.recommended_mode) << "\"}"
          << (i + 1 < subset_rooflines.size() ? "," : "") << "\n";
    }
    f << "  ],\n";
    const auto write_list = [&](const char* key, const auto& items, const char* end) {
        f << "  \"" << key << "\": [\n";
        for (std::size_t i = 0; i < items.size(); ++i)
            f << "    " << json::dump(to_json(items[i]), -1) << (i + 1 < items.size() ? "," : "") << "\n";
        f << "  ]" << end << "\n";
    };
    write_list("physical_devices", physical_devices, ",");
    write_list("ceilings", ceilings, "");
    f << "}\n";
    return {};
}

Status HardwareProfile::emit_compiled_header(const std::filesystem::path& header_path) const {
    if (header_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(header_path.parent_path(), ec);
    }
    std::ofstream f(header_path);
    if (!f) return fail(ErrorCode::IoError, "Cannot write compiled config header: " + header_path.string());

    std::string dt_enum = "CompiledDtype::Auto";
    std::string dt_str  = target_dtype.empty() ? "auto" : target_dtype;
    if (dt_str == "bf16") dt_enum = "CompiledDtype::BF16";
    else if (dt_str == "bf16_vnni2" || dt_str == "bf16_vnni") { dt_enum = "CompiledDtype::BF16_VNNI2"; dt_str = "bf16_vnni2"; }
    else if (dt_str == "f32" || dt_str == "fp32") { dt_enum = "CompiledDtype::F32"; dt_str = "f32"; }
    else if (dt_str == "f16" || dt_str == "fp16") { dt_enum = "CompiledDtype::F16"; dt_str = "f16"; }
    else if (dt_str == "q8_0") dt_enum = "CompiledDtype::Q8_0";
    else if (dt_str == "q8_vnni4" || dt_str == "q8_vnni" || dt_str == "int8_vnni4" || dt_str == "q8_packed") {
        dt_enum = "CompiledDtype::Q8_VNNI4"; dt_str = "q8_vnni4";
    }
    else if (dt_str == "q4_0") dt_enum = "CompiledDtype::Q4_0";
    else if (dt_str == "q4_vnni4" || dt_str == "q4_vnni" || dt_str == "q4_packed") {
        dt_enum = "CompiledDtype::Q4_VNNI4"; dt_str = "q4_vnni4";
    }
    else { dt_enum = "CompiledDtype::Auto"; dt_str = "auto"; }

    const std::size_t pe_pct = static_cast<std::size_t>(std::clamp(e_to_p_ratio, 0.05, 2.0) * 100.0 + 0.5);
    const std::size_t unroll = std::clamp<std::size_t>(k_unroll, 1, 4);
    const std::size_t bs     = std::max<std::size_t>(1, batch_size);

    std::string tier_enum = "MachineTier::MidRange";
    if (machine_tier == MachineTier::LowEnd) tier_enum = "MachineTier::LowEnd";
    else if (machine_tier == MachineTier::HighEndServer) tier_enum = "MachineTier::HighEndServer";

    const std::size_t pk_x10   = static_cast<std::size_t>(std::max(0.0, peak_gflops) * 10.0 + 0.5);
    const std::size_t vpk_x10  = static_cast<std::size_t>(std::max(0.0, vnni_peak_gflops) * 10.0 + 0.5);
    const std::size_t bw_x10   = static_cast<std::size_t>(std::max(0.0, mem_bw_gbps) * 10.0 + 0.5);
    const std::size_t rbf_x100 = static_cast<std::size_t>(std::max(0.0, ridge_ai_bf16) * 100.0 + 0.5);
    const std::size_t rq8_x100 = static_cast<std::size_t>(std::max(0.0, ridge_ai_q8) * 100.0 + 0.5);

    f << "// Auto-generated by drex_probe — DO NOT EDIT MANUALLY\n";
    f << "#pragma once\n\n";
    f << "#ifndef DREX_COMPILED_PROFILE_PRESENT\n";
    f << "#define DREX_COMPILED_PROFILE_PRESENT 1\n";
    f << "#ifndef DREX_COMPILED_ROOFLINE_PRESENT\n";
    f << "#define DREX_COMPILED_ROOFLINE_PRESENT 1\n";
    f << "#endif\n";
    f << "#ifndef DREX_COMPILED_ARM_PRESENT\n";
    f << "#define DREX_COMPILED_ARM_PRESENT 1\n";
    f << "#endif\n\n";
    f << "namespace drex::cfg {\n\n";
    f << "enum class CompiledDtype : int {\n";
    f << "    Auto = 0,\n    BF16 = 1,\n    F32  = 2,\n    F16  = 3,\n    Q8_0 = 4,\n    Q4_0 = 5,\n    BF16_VNNI2 = 6,\n    Q8_VNNI4   = 7,\n    Q4_VNNI4   = 8,\n";
    f << "};\n\n";
    f << "enum class MachineTier : int {\n";
    f << "    LowEnd        = 0,\n    MidRange      = 1,\n    HighEndServer = 2,\n";
    f << "};\n\n";
    f << "inline constexpr bool        kHasCompiledProfile = true;\n";
    f << "inline constexpr std::size_t kMr                 = " << gemm_mr << ";\n";
    f << "inline constexpr std::size_t kNr                 = " << gemm_nr << ";\n";
    f << "inline constexpr std::size_t kGemvNr             = " << gemv_nr << ";\n";
    f << "inline constexpr std::size_t kUnroll             = " << unroll << ";\n";
    f << "inline constexpr std::size_t kPrefetchBytes      = " << prefetch_distance_bytes << ";\n";
    f << "inline constexpr std::size_t kMc                 = " << tile_mc << ";\n";
    f << "inline constexpr std::size_t kNc                 = " << tile_nc << ";\n";
    f << "inline constexpr std::size_t kKc                 = " << tile_kc << ";\n";
    f << "inline constexpr bool        kPackB              = " << (pack_b ? "true" : "false") << ";\n";
    f << "inline constexpr bool        kPackVnni           = " << (pack_vnni ? "true" : "false") << ";\n";
    f << "inline constexpr bool        kNoSleep            = " << (no_sleep ? "true" : "false") << ";\n";
    f << "inline constexpr bool        kNumaAware          = " << (numa_aware ? "true" : "false") << ";\n";
    f << "inline constexpr std::size_t kNumaNodes          = " << std::max<std::size_t>(1, numa_nodes) << ";\n";
    f << "inline constexpr std::size_t kThreads            = " << optimal_gemm_threads << ";\n";
    f << "inline constexpr std::size_t kPeRatioPct         = " << pe_pct << ";\n";
    f << "inline constexpr bool        kIsAmd              = " << (is_amd ? "true" : "false") << ";\n";
    f << "inline constexpr std::size_t kAmdZenGen          = " << amd_zen_gen << ";\n";
    f << "inline constexpr CompiledDtype kTargetDtype      = " << dt_enum << ";\n";
    f << "inline constexpr const char* kTargetDtypeName    = \"" << dt_str << "\";\n";
    f << "inline constexpr std::size_t kDefaultBatchSize   = " << bs << ";\n";
    f << "inline constexpr const char* kCompiledIsaName    = \"" << isa_name(best_isa) << "\";\n";
    f << "inline constexpr std::size_t kPeakGflopsX10      = " << pk_x10 << ";\n";
    f << "inline constexpr std::size_t kVnniPeakGflopsX10  = " << vpk_x10 << ";\n";
    f << "inline constexpr std::size_t kMemBwGbpsX10       = " << bw_x10 << ";\n";
    f << "inline constexpr std::size_t kRidgeAiBf16X100    = " << rbf_x100 << ";\n";
    f << "inline constexpr std::size_t kRidgeAiQ8X100      = " << rq8_x100 << ";\n";
    f << "inline constexpr std::size_t kRidgeBatchBf16     = " << std::max<std::size_t>(1, ridge_batch_bf16) << ";\n";
    f << "inline constexpr std::size_t kRidgeBatchQ8       = " << std::max<std::size_t>(1, ridge_batch_q8) << ";\n";
    f << "inline constexpr MachineTier kMachineTier        = " << tier_enum << ";\n";
    f << "inline constexpr const char* kMachineTierName    = \"" << machine_tier_name(machine_tier) << "\";\n";
    f << "inline constexpr bool        kHasSve             = " << (has_sve ? "true" : "false") << ";\n";
    f << "inline constexpr bool        kHasSve2            = " << (has_sve2 ? "true" : "false") << ";\n";
    f << "inline constexpr std::size_t kSveVlBits          = " << sve_vl_bits << ";\n";
    f << "\n} // namespace drex::cfg\n\n";
    f << "#endif // DREX_COMPILED_PROFILE_PRESENT\n\n";

    // ---- Schema v6: per-dtype AOT kernel policies + attention / thread-pool constants ----
    std::vector<std::pair<std::string, CpuDtypeKernelPolicy>> pols;
    for (const auto& de : dtype_rooflines) {
        if (de.dtype.empty() || !de.cpu.tuned) continue;
        pols.emplace_back(de.dtype, de.cpu);
    }
    f << "#ifndef DREX_COMPILED_V6_PRESENT\n";
    f << "#define DREX_COMPILED_V6_PRESENT 1\n";
    f << "namespace drex::cfg {\n\n";
    f << "inline constexpr bool kHasCompiledV6 = true;\n";
    if (!pols.empty()) {
        f << "inline constexpr CompiledCpuDtypePolicy kCompiledCpuPolicyTable[] = {\n";
        f << "    // dtype, gemv_nr, gemv_nr_aliased, k_unroll, pf_bytes, pf_hint, mr, nr, mc, kb_blocks, vnni_min_m, swiglu_contig, direct_bf16, pf_bytes_aliased, pf_hint_aliased, gemv_threads, k_unroll_aliased\n";
        for (const auto& [name, c] : pols) {
            f << "    {\"" << name << "\", " << c.gemv_nr << ", " << c.gemv_nr_aliased << ", " << c.gemv_k_unroll << ", "
              << c.gemv_prefetch_bytes << ", " << static_cast<int>(c.gemv_prefetch_hint) << ", "
              << c.gemm_mr << ", " << c.gemm_nr << ", " << c.gemm_mc << ", " << c.gemm_kb_blocks << ", "
              << c.vnni_pack_min_m << ", " << (c.swiglu_contiguous ? "true" : "false") << ", "
              << (c.direct_bf16_act ? "true" : "false") << ", " << c.gemv_prefetch_bytes_aliased << ", "
              << static_cast<int>(c.gemv_prefetch_hint_aliased) << ", " << c.gemv_threads << ", "
              << c.gemv_k_unroll_aliased << "},\n";
        }
        f << "};\n";
        f << "inline constexpr std::size_t                   kCompiledCpuPolicyCount = " << pols.size() << ";\n";
        f << "inline constexpr const CompiledCpuDtypePolicy* kCompiledCpuPolicies    = kCompiledCpuPolicyTable;\n";
    } else {
        f << "inline constexpr std::size_t                   kCompiledCpuPolicyCount = 0;\n";
        f << "inline constexpr const CompiledCpuDtypePolicy* kCompiledCpuPolicies    = nullptr;\n";
    }
    f << "inline constexpr std::size_t kCpuTileBc        = " << std::clamp<std::size_t>(attention.cpu_tile_bc, 8, 64) << ";\n";
    f << "inline constexpr std::size_t kCpuPrefillTileBc = " << std::min<std::size_t>(64, attention.cpu_prefill_tile_bc) << ";\n";
    f << "inline constexpr std::size_t kSplitKvMinLen    = " << attention.split_kv_min_len << ";\n";
    f << "inline constexpr std::size_t kSplitKvMaxSplits = " << attention.split_kv_max_splits << ";\n";
    f << "inline constexpr std::size_t kCpuPrefillChunk  = " << attention.cpu_prefill_chunk << ";\n";
    f << "inline constexpr std::size_t kStealSubchunks   = " << std::clamp<std::size_t>(threadpool.steal_subchunks, 1, 16) << ";\n";
    f << "inline constexpr std::size_t kGemvGrainRows    = " << threadpool.gemv_grain_rows << ";\n";
    f << "inline constexpr std::size_t kL1dWayBytes      = " << l1d_way_bytes << ";\n";
    f << "\n} // namespace drex::cfg\n";
    f << "#endif // DREX_COMPILED_V6_PRESENT\n";
    return {};
}

Status HardwareProfile::emit_compiled_accel_header(const std::filesystem::path& header_path) const {
    if (header_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(header_path.parent_path(), ec);
    }
    std::ofstream f(header_path);
    if (!f) return fail(ErrorCode::IoError, "Cannot write compiled accel header: " + header_path.string());

    bool has_gpu = false, has_npu = false, is_uma = false, use_img = false;
    bool gpu_tc = false, gpu_graph = false, gpu_res_pref = false;
    std::size_t tm = 32, tn = 64, tk = 32, wgx = 16, wgy = 16, splitk = 4, npu_m = 128, vtcm = 0;
    std::size_t gpu_vram_mb = 0;
    const char* pref_gpu_name = "cpu";
    std::uint8_t dec_mask = hal::kMaskCPU;
    std::uint8_t pre_mask = hal::kMaskCPU;

    const hal::AcceleratorProfile* best_gpu = nullptr;
    int best_gpu_tier = -1;
    double best_gpu_score = -1.0;
    const hal::AcceleratorProfile* best_npu = nullptr;

    for (const auto& a : accelerators) {
        if (!a.caps.available) continue;
        if (a.caps.device_class == hal::DeviceClass::GPU) {
            int tier = hal::gpu_backend_tier(a.caps);
            double score = std::max({a.peak_fp16_gflops, a.peak_fp32_gflops, a.peak_int4_gops}) * a.effective_derate()
                         + a.mem_bw_gbps * 5.0;
            if (!best_gpu || tier > best_gpu_tier || (tier == best_gpu_tier && score > best_gpu_score)) {
                best_gpu       = &a;
                best_gpu_tier  = tier;
                best_gpu_score = score;
            }
        } else if (a.caps.device_class == hal::DeviceClass::NPU) {
            if (!best_npu || a.peak_int8_gops > best_npu->peak_int8_gops) {
                best_npu = &a;
            }
        }
    }

    if (best_gpu) {
        has_gpu       = true;
        pref_gpu_name = hal::backend_kind_name(best_gpu->caps.backend);
        gpu_vram_mb   = best_gpu->caps.global_mem_mb;
        is_uma        = best_gpu->caps.is_uma && best_gpu->caps.supports_zero_copy;
        tm = best_gpu->tile_m; tn = best_gpu->tile_n; tk = best_gpu->tile_k;
        wgx = best_gpu->wg_x; wgy = best_gpu->wg_y; splitk = best_gpu->gemv_split_k;
        use_img   = best_gpu->use_image2d;
        gpu_tc    = best_gpu->caps.supports_tensor_cores;
        gpu_graph = best_gpu->caps.supports_graph_exec;
        const double best_gpu_peak = std::max({best_gpu->peak_fp16_gflops, best_gpu->peak_bf16_gflops, best_gpu->peak_fp32_gflops});
        gpu_res_pref = (gpu_vram_mb >= 512) &&
                       (best_gpu->mem_bw_gbps > mem_bw_gbps * 1.25 || best_gpu_peak > peak_gflops * 1.25);
        pre_mask |= hal::kMaskGPU;
    }
    if (best_npu) {
        has_npu = true;
        is_uma  = is_uma || (best_npu->caps.is_uma && best_npu->caps.supports_zero_copy);
        npu_m   = best_npu->npu_chunk_m;
        vtcm    = best_npu->caps.local_sram_kb;
        pre_mask |= hal::kMaskNPU;
    }

    if (gpu_res_pref && best_gpu && !best_gpu->caps.is_uma) {
        dec_mask = hal::kMaskGPU;
        const double best_gpu_peak = std::max({best_gpu->peak_fp16_gflops, best_gpu->peak_bf16_gflops, best_gpu->peak_fp32_gflops});
        if (best_gpu_peak >= std::max(peak_gflops, vnni_peak_gflops) * 0.85) {
            pre_mask = static_cast<std::uint8_t>(hal::kMaskGPU | (has_npu ? hal::kMaskNPU : 0));
        }
    } else {
        double best_bw = mem_bw_gbps;
        for (const auto& ce : contention_matrix) {
            if (ce.quantized) continue;   // dense entries drive the BF16 decode mask
            if (ce.aggregate_bw_gbps > best_bw * 1.05) {
                best_bw  = ce.aggregate_bw_gbps;
                dec_mask = ce.subset_mask;
            }
        }
    }

    f << "// Auto-generated by drex_probe v4 — DO NOT EDIT MANUALLY\n";
    f << "#pragma once\n\n";
    f << "#include <cstddef>\n";
    f << "#include <cstdint>\n\n";
    f << "#ifndef DREX_COMPILED_ACCEL_PRESENT\n";
    f << "#define DREX_COMPILED_ACCEL_PRESENT 1\n";
    f << "#define DREX_COMPILED_ACCEL_V41_PRESENT 1\n\n";
    f << "namespace drex::cfg {\n\n";
    f << "inline constexpr bool         kHasCompiledAccel        = true;\n";
    f << "inline constexpr bool         kHasGpuBackend           = " << (has_gpu ? "true" : "false") << ";\n";
    f << "inline constexpr bool         kHasNpuBackend           = " << (has_npu ? "true" : "false") << ";\n";
    f << "inline constexpr bool         kIsUmaZeroCopy           = " << (is_uma ? "true" : "false") << ";\n";
    f << "inline constexpr const char*  kPreferredGpuBackendName = \"" << pref_gpu_name << "\";\n";
    f << "inline constexpr std::size_t  kGpuVramMb               = " << gpu_vram_mb << ";\n";
    f << "inline constexpr bool         kGpuResidentPreferred    = " << (gpu_res_pref ? "true" : "false") << ";\n";
    f << "inline constexpr bool         kGpuHasTensorCores       = " << (gpu_tc ? "true" : "false") << ";\n";
    f << "inline constexpr bool         kGpuHasGraphExec         = " << (gpu_graph ? "true" : "false") << ";\n";
    f << "inline constexpr std::size_t  kGpuTileM                = " << tm << ";\n";
    f << "inline constexpr std::size_t  kGpuTileN                = " << tn << ";\n";
    f << "inline constexpr std::size_t  kGpuTileK                = " << tk << ";\n";
    f << "inline constexpr std::size_t  kGpuWgX                  = " << wgx << ";\n";
    f << "inline constexpr std::size_t  kGpuWgY                  = " << wgy << ";\n";
    f << "inline constexpr std::size_t  kGpuSplitK               = " << splitk << ";\n";
    f << "inline constexpr bool         kGpuUseImage2d           = " << (use_img ? "true" : "false") << ";\n";
    f << "inline constexpr std::size_t  kNpuChunkM               = " << npu_m << ";\n";
    f << "inline constexpr std::size_t  kNpuVtcmKb               = " << vtcm << ";\n";
    f << "inline constexpr std::uint8_t kDecodeOptimalMask       = " << static_cast<int>(dec_mask) << ";\n";
    f << "inline constexpr std::uint8_t kPrefillOptimalMask      = " << static_cast<int>(pre_mask) << ";\n";
    f << "\n} // namespace drex::cfg\n\n";
    f << "#endif // DREX_COMPILED_ACCEL_PRESENT\n\n";
    f << "#ifndef DREX_COMPILED_ACCEL_V6_PRESENT\n";
    f << "#define DREX_COMPILED_ACCEL_V6_PRESENT 1\n";
    f << "namespace drex::cfg {\n\n";
    f << "inline constexpr std::size_t kGpuGemvMaxM          = " << (best_gpu ? best_gpu->gemv_max_m : 4) << ";\n";
    f << "inline constexpr bool        kGpuUseSubgroupRed    = " << ((best_gpu && best_gpu->use_subgroup_red) ? "true" : "false") << ";\n";
    f << "inline constexpr std::size_t kGpuKvSyncFixedUsX10  = " << static_cast<std::size_t>(std::max(0.0, attention.gpu_kv_sync_fixed_us) * 10.0 + 0.5) << ";\n";
    f << "inline constexpr std::size_t kGpuKvSyncBwGbpsX10   = " << static_cast<std::size_t>(std::max(0.0, attention.gpu_kv_sync_bw_gbps) * 10.0 + 0.5) << ";\n";
    f << "\n} // namespace drex::cfg\n";
    f << "#endif // DREX_COMPILED_ACCEL_V6_PRESENT\n";
    return {};
}

} // namespace drex
