#include "kai/core/hw_profile.hpp"
#include "kai/loader/json_lite.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <intrin.h>
#include <windows.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace kai {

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

    if (max_leaf >= 1) {
        cpuid_ex(1, 0, r);
        p.has_fma = (r[2] & (1u << 12)) != 0;
    }
    if (max_leaf >= 7) {
        cpuid_ex(7, 0, r);
        p.has_avx2        = (r[1] & (1u << 5)) != 0;
        p.has_avx512f     = (r[1] & (1u << 16)) != 0;
        p.has_avx512_vnni = (r[2] & (1u << 11)) != 0;
        p.has_amx_bf16    = (r[3] & (1u << 22)) != 0;

        cpuid_ex(7, 1, r);
        p.has_avx_vnni    = (r[0] & (1u << 4)) != 0;
        p.has_avx512_bf16 = (r[0] & (1u << 5)) != 0;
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

    if (p.has_amx_bf16)         p.best_isa = IsaLevel::AMX_BF16;
    else if (p.has_avx512_bf16) p.best_isa = IsaLevel::AVX512_BF16;
    else if (p.has_avx512f)     p.best_isa = IsaLevel::AVX512F;
    else if (p.has_avx2 && p.has_fma) p.best_isa = IsaLevel::AVX2_FMA;
    else                        p.best_isa = IsaLevel::Scalar;
}
#endif

std::size_t round_down_mult(std::size_t v, std::size_t m) noexcept {
    if (m == 0) return v;
    return std::max(m, (v / m) * m);
}

} // namespace

void HardwareProfile::derive_cache_tiles_from_hierarchy() noexcept {
    // Choose default microkernel register tile by ISA
    if (best_isa >= IsaLevel::AVX512F) {
        gemm_mr = 6;
        gemm_nr = 4;
        gemv_nr = 8;
    } else if (best_isa == IsaLevel::AVX2_FMA) {
        gemm_mr = 4;
        gemm_nr = 4;
        gemv_nr = 4;
    } else {
        gemm_mr = 4;
        gemm_nr = 4;
        gemv_nr = 4;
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

    // 3. L3 holds: NC * KC * 2B per core share <= 50% of L3 / physical_cores
    std::size_t l3_per_core = std::max<std::size_t>(262144, l3_bytes / std::max<std::size_t>(1, physical_cores));
    std::size_t nc = round_down_mult((l3_per_core / 2) / (tile_kc * 2), 32);
    tile_nc = std::clamp<std::size_t>(nc, 64, 512);

    if (optimal_gemm_threads == 0) optimal_gemm_threads = physical_cores;
    if (optimal_gemv_threads == 0) optimal_gemv_threads = physical_cores;
}

HardwareProfile HardwareProfile::probe_live() {
    HardwareProfile p;
    p.logical_cores = std::max<std::size_t>(1, std::thread::hardware_concurrency());

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    probe_x86_isa(p);
#elif defined(__aarch64__) || defined(__ARM_NEON)
    p.cpu_vendor = "ARM";
    p.has_neon = true;
    p.best_isa = IsaLevel::NEON;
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
            int pkg = 0, core = static_cast<int>(cid);
            { std::ifstream f(entry.path() / "topology/physical_package_id"); f >> pkg; }
            { std::ifstream f(entry.path() / "topology/core_id"); f >> core; }
            auto key = std::make_pair(pkg, core);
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
                auto dash = tok.find('-');
                if (dash != std::string::npos) {
                    std::uint32_t a = static_cast<std::uint32_t>(std::stoul(tok.substr(0, dash)));
                    std::uint32_t b = static_cast<std::uint32_t>(std::stoul(tok.substr(dash + 1)));
                    for (std::uint32_t c = a; c <= b; ++c) atom_cpus.insert(c);
                } else if (!tok.empty()) {
                    atom_cpus.insert(static_cast<std::uint32_t>(std::stoul(tok)));
                }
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
            std::string type_s, size_s;
            { std::ifstream f(entry.path() / "level"); f >> level; }
            { std::ifstream f(entry.path() / "type"); f >> type_s; }
            { std::ifstream f(entry.path() / "size"); f >> size_s; }
            if (size_s.empty()) continue;
            std::size_t mult = 1;
            if (size_s.back() == 'K' || size_s.back() == 'k') { mult = 1024; size_s.pop_back(); }
            else if (size_s.back() == 'M' || size_s.back() == 'm') { mult = 1024 * 1024; size_s.pop_back(); }
            std::size_t bytes = std::stoull(size_s) * mult;
            if (level == 1 && (type_s == "Data" || type_s == "Unified")) p.l1d_bytes = bytes;
            else if (level == 2) p.l2_bytes = bytes;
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
        struct RawCore { std::uint32_t cpu_id; std::uint8_t eff; };
        std::vector<RawCore> raw_cores;
        std::set<std::uint32_t> numa_nodes_set;

        while (offset < len) {
            auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
            if (info->Relationship == RelationProcessorCore) {
                KAFFINITY mask = info->Processor.GroupMask[0].Mask;
                DWORD bit = 0;
                if (_BitScanForward64(&bit, mask)) {
                    raw_cores.push_back({static_cast<std::uint32_t>(bit), info->Processor.EfficiencyClass});
                    max_eff = std::max(max_eff, info->Processor.EfficiencyClass);
                }
            } else if (info->Relationship == RelationCache) {
                const auto& c = info->Cache;
                if (c.Level == 1 && (c.Type == CacheData || c.Type == CacheUnified)) p.l1d_bytes = c.CacheSize;
                else if (c.Level == 2) p.l2_bytes = c.CacheSize;
                else if (c.Level == 3) p.l3_bytes = c.CacheSize;
            } else if (info->Relationship == RelationNumaNode) {
                numa_nodes_set.insert(info->NumaNode.NodeNumber);
            }
            offset += info->Size;
        }
        p.numa_nodes = std::max<std::size_t>(1, numa_nodes_set.size());
        p.cores.clear();
        p.p_core_count = 0;
        p.e_core_count = 0;
        for (const auto& rc : raw_cores) {
            CoreInfo ci;
            ci.os_cpu_id = rc.cpu_id;
            ci.numa_node = 0;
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
#endif

    if (p.cores.empty()) {
        p.physical_cores = p.logical_cores;
        p.p_core_count = p.physical_cores;
        for (std::size_t i = 0; i < p.physical_cores; ++i) {
            p.cores.push_back(CoreInfo{static_cast<std::uint32_t>(i), 0, CoreKind::Performance, 1.0});
        }
    }

    p.derive_cache_tiles_from_hierarchy();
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
    if (auto* v = root.get("has_amx_bf16"))    p.has_amx_bf16    = v->as_bool(p.has_amx_bf16);
    if (auto* v = root.get("has_neon"))        p.has_neon        = v->as_bool(p.has_neon);

    if (auto* v = root.get("physical_cores")) p.physical_cores = v->as_size(p.physical_cores);
    if (auto* v = root.get("logical_cores"))  p.logical_cores  = v->as_size(p.logical_cores);
    if (auto* v = root.get("p_core_count"))   p.p_core_count   = v->as_size(p.p_core_count);
    if (auto* v = root.get("e_core_count"))   p.e_core_count   = v->as_size(p.e_core_count);
    if (auto* v = root.get("numa_nodes"))     p.numa_nodes     = v->as_size(p.numa_nodes);
    if (auto* v = root.get("ram_mb"))         p.ram_mb         = v->as_size(p.ram_mb);

    if (auto* v = root.get("l1d_bytes")) p.l1d_bytes = v->as_size(p.l1d_bytes);
    if (auto* v = root.get("l2_bytes"))  p.l2_bytes  = v->as_size(p.l2_bytes);
    if (auto* v = root.get("l3_bytes"))  p.l3_bytes  = v->as_size(p.l3_bytes);

    if (auto* v = root.get("gemm_mr")) p.gemm_mr = v->as_size(p.gemm_mr);
    if (auto* v = root.get("gemm_nr")) p.gemm_nr = v->as_size(p.gemm_nr);
    if (auto* v = root.get("gemv_nr")) p.gemv_nr = v->as_size(p.gemv_nr);
    if (auto* v = root.get("tile_mc")) p.tile_mc = v->as_size(p.tile_mc);
    if (auto* v = root.get("tile_nc")) p.tile_nc = v->as_size(p.tile_nc);
    if (auto* v = root.get("tile_kc")) p.tile_kc = v->as_size(p.tile_kc);
    if (auto* v = root.get("prefetch_distance_bytes")) p.prefetch_distance_bytes = v->as_size(p.prefetch_distance_bytes);

    if (auto* v = root.get("p_core_gflops")) p.p_core_gflops = v->as_double(p.p_core_gflops);
    if (auto* v = root.get("e_core_gflops")) p.e_core_gflops = v->as_double(p.e_core_gflops);
    if (auto* v = root.get("e_to_p_ratio"))  p.e_to_p_ratio  = v->as_double(p.e_to_p_ratio);
    if (auto* v = root.get("mem_bw_gbps"))   p.mem_bw_gbps   = v->as_double(p.mem_bw_gbps);
    if (auto* v = root.get("optimal_gemv_threads")) p.optimal_gemv_threads = v->as_size(p.optimal_gemv_threads);
    if (auto* v = root.get("optimal_gemm_threads")) p.optimal_gemm_threads = v->as_size(p.optimal_gemm_threads);

    if (auto* v = root.get("cores"); v && v->is_array() && !v->as_array().empty()) {
        p.cores.clear();
        for (const auto& elem : v->as_array()) {
            if (!elem.is_object()) continue;
            CoreInfo ci;
            if (auto* x = elem.get("os_cpu_id"))    ci.os_cpu_id    = static_cast<std::uint32_t>(x->as_size());
            if (auto* x = elem.get("numa_node"))    ci.numa_node    = static_cast<std::uint32_t>(x->as_size());
            if (auto* x = elem.get("kind"))         ci.kind         = (x->as_string_or("P") == "E") ? CoreKind::Efficiency : CoreKind::Performance;
            if (auto* x = elem.get("speed_weight")) ci.speed_weight = x->as_double(1.0);
            p.cores.push_back(ci);
        }
    }

    return p;
}

Status HardwareProfile::save_json(const std::filesystem::path& path) const {
    std::ofstream f(path);
    if (!f) return fail(ErrorCode::IoError, "Cannot write hardware profile: " + path.string());

    auto esc = [](const std::string& s) {
        std::string o;
        for (char c : s) {
            if (c == '"' || c == '\\') o.push_back('\\');
            o.push_back(c);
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
    f << "  \"has_amx_bf16\": " << (has_amx_bf16 ? "true" : "false") << ",\n";
    f << "  \"has_neon\": " << (has_neon ? "true" : "false") << ",\n";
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
    f << "  \"gemm_mr\": " << gemm_mr << ",\n";
    f << "  \"gemm_nr\": " << gemm_nr << ",\n";
    f << "  \"gemv_nr\": " << gemv_nr << ",\n";
    f << "  \"tile_mc\": " << tile_mc << ",\n";
    f << "  \"tile_nc\": " << tile_nc << ",\n";
    f << "  \"tile_kc\": " << tile_kc << ",\n";
    f << "  \"prefetch_distance_bytes\": " << prefetch_distance_bytes << ",\n";
    f << "  \"p_core_gflops\": " << p_core_gflops << ",\n";
    f << "  \"e_core_gflops\": " << e_core_gflops << ",\n";
    f << "  \"e_to_p_ratio\": " << e_to_p_ratio << ",\n";
    f << "  \"mem_bw_gbps\": " << mem_bw_gbps << ",\n";
    f << "  \"optimal_gemv_threads\": " << optimal_gemv_threads << ",\n";
    f << "  \"optimal_gemm_threads\": " << optimal_gemm_threads << ",\n";
    f << "  \"cores\": [\n";
    for (std::size_t i = 0; i < cores.size(); ++i) {
        const auto& c = cores[i];
        f << "    {\"os_cpu_id\": " << c.os_cpu_id
          << ", \"numa_node\": " << c.numa_node
          << ", \"kind\": \"" << (c.kind == CoreKind::Efficiency ? "E" : "P") << "\""
          << ", \"speed_weight\": " << c.speed_weight << "}"
          << (i + 1 < cores.size() ? "," : "") << "\n";
    }
    f << "  ]\n";
    f << "}\n";
    return {};
}

} // namespace kai
