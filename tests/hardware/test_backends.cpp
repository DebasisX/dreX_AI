// Hardware tests: every GPU / NPU backend DREX ships (CUDA, ROCm, OpenCL, Vulkan, Metal, DirectML, OpenVINO,
// QNN HTP, Hailo) plus the heterogeneous planner.
//
//  * backend_<name>_*   discovery, lifecycle, linear-op parity (all weight formats, M = 1 / 16 / 45) and
//                       FlashAttention parity against an FP64 reference built from llama.cpp-dequantised weights.
//                       Skipped (with the reason) when the device / driver is not present on this machine.
//  * resident_*         whole-model logits on the accelerator vs CPU-only (GPU-resident / tiered placement).
//  * planner_*          device-independent invariants of the O(1) roofline planner and capacity placement on
//                       synthetic phone / Pi+Hailo / RTX laptop / multi-GPU server / CPU-only profiles.
#include "common/drex_test.hpp"

#include "drex/profiler/hw_profile.hpp"
#include "drex/hal/backend.hpp"
#include "drex/planner/hetero_planner.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/execution/runtime.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <functional>
#include <random>
#include <sstream>

using namespace drex;
using namespace drex::hal;
namespace fs = std::filesystem;

namespace {

struct Factory { const char* name; std::function<std::vector<std::unique_ptr<IComputeBackend>>()> make; };

std::vector<Factory> factories() {
    auto one = [](std::unique_ptr<IComputeBackend> (*f)()) {
        return [f] { std::vector<std::unique_ptr<IComputeBackend>> v; if (auto b = f()) v.push_back(std::move(b)); return v; };
    };
    std::vector<Factory> out;
#if !defined(__ANDROID__) && !defined(__APPLE__)
    out.push_back({"cuda", [] { return create_all_cuda_backends(); }});
    out.push_back({"rocm", [] { return create_all_rocm_backends(); }});
    out.push_back({"openvino", one(create_openvino_backend)});
#endif
#if defined(__APPLE__)
    out.push_back({"metal", one(create_metal_backend)});
#endif
    out.push_back({"opencl", one(create_opencl_backend)});
    out.push_back({"vulkan", one(create_vulkan_backend)});
    out.push_back({"qnn_htp", one(create_qnn_htp_backend)});
#if defined(_WIN32)
    out.push_back({"directml", one(create_directml_backend)});
#endif
#if !defined(__ANDROID__)
    out.push_back({"hailo", one(create_hailo_backend)});
#endif
    return out;
}

struct Live { std::vector<std::unique_ptr<IComputeBackend>> backends; std::string reason; };

Live open_backend(const std::string& name) {
    Live l;
    for (auto& f : factories()) {
        if (name != f.name) continue;
        for (auto& b : f.make()) {
            if (!b) continue;
            // DREX backends become available only after a successful initialize() (lazy driver loading)
            if (auto st = b->initialize(); !st || !b->is_available()) {
                l.reason = st ? "initialize reported unavailable" : st.error().message;
                continue;
            }
            l.backends.push_back(std::move(b));
        }
        if (l.backends.empty() && l.reason.empty()) l.reason = "no device enumerated";
        return l;
    }
    l.reason = "backend not compiled for this platform";
    return l;
}

double rel_l2(const std::vector<double>& a, const std::vector<double>& b) {
    double n = 0, d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) { n += (a[i] - b[i]) * (a[i] - b[i]); d += a[i] * a[i]; }
    return std::sqrt(n / std::max(d, 1e-30));
}

void linear_parity(drex_test::Ctx& t, const std::string& name) {
    Live l = open_backend(name);
    if (l.backends.empty()) t.skip(name + ": " + l.reason);
    const auto vpath = fs::path(drex_test::fixture_dir("core")) / "kernel_vectors.gguf";
    auto g = GgufArchive::open(vpath);
    if (!g) t.skip("kernel_vectors.gguf missing (tests/core/gen_kernel_vectors.py)");
    const std::size_t N = g->get_u64("vectors.n"), K = g->get_u64("vectors.k");
    const float* x = reinterpret_cast<const float*>(g->get("x")->ptr);
    std::stringstream fl(g->get_str("vectors.formats"));
    std::vector<std::string> formats;
    for (std::string f; std::getline(fl, f, ',');) formats.push_back(f);
    for (auto& bk : l.backends) {
        const std::string dev = name + "[" + bk->caps().name + "]";
        for (const auto& fmt : formats) {
            auto W = QuantLinearWeight::from_gguf(*g->get("w." + fmt));
            const float* wref = reinterpret_cast<const float*>(g->get("ref." + fmt)->ptr);
            auto shard = bk->upload_weight_shard(*W, 0, N);
            if (!shard) { t.note(dev + " " + fmt + ": upload unsupported (" + shard.error().message + ")"); continue; }
            double worst = 0.0;
            for (std::size_t M : {std::size_t{1}, std::size_t{16}, std::size_t{45}}) {
                std::vector<bf16> xb(M * K), y(M * N);
                for (std::size_t i = 0; i < M * K; ++i) xb[i] = bf16::from_float(x[i % (17 * K)]);
                LinearOpDesc d;
                d.input_x = xb.data(); d.output_y = y.data(); d.weight = &*W;
                d.M = M; d.N_total = N; d.K = K; d.row_begin = 0; d.row_count = N;
                auto tk = bk->launch_linear_async(d, &*shard);
                if (!t.expect(tk.has_value(), dev + " " + fmt + ": launch_linear_async")) break;
                if (!t.expect(bk->wait(*tk).has_value(), dev + " " + fmt + ": wait")) break;
                std::vector<double> ref(M * N), got(M * N);
                for (std::size_t m = 0; m < M; ++m)
                    for (std::size_t n = 0; n < N; ++n) {
                        double acc = 0;
                        for (std::size_t k = 0; k < K; ++k) acc += double(xb[m * K + k].to_float()) * wref[n * K + k];
                        ref[m * N + n] = acc;
                        got[m * N + n] = y[m * N + n].to_float();
                    }
                worst = std::max(worst, rel_l2(ref, got));
            }
            bk->free_buffer(*shard);
            t.expect(worst <= 3e-2, dev + " " + fmt + ": rel_l2=" + std::to_string(worst));
        }
        bk->shutdown();
    }
}

void flash_parity(drex_test::Ctx& t, const std::string& name) {
    Live l = open_backend(name);
    if (l.backends.empty()) t.skip(name + ": " + l.reason);
    std::mt19937 rng(9);
    std::normal_distribution<float> nd;
    const std::size_t H = 8, Hkv = 2, D = 64, past = 40, sq = 7, max_seq = 64;
    std::vector<bf16> Q(sq * H * D), Kc(Hkv * max_seq * D), Vc(Hkv * max_seq * D), O(sq * H * D);
    for (auto* v : {&Q, &Kc, &Vc}) for (auto& z : *v) z = bf16::from_float(nd(rng));
    for (auto& bk : l.backends) {
        FlashGqaDesc d{Q.data(), Kc.data(), Vc.data(), O.data(), sq, past, max_seq, H, Hkv, D};
        auto st = bk->execute_flash_gqa(d);
        if (!st) { t.note(name + ": FlashAttention not offered (" + st.error().message + ")"); continue; }
        double err = 0;
        for (std::size_t q = 0; q < sq; ++q)
            for (std::size_t h = 0; h < H; ++h) {
                const std::size_t kvh = h / (H / Hkv), qpos = past + q;
                std::vector<double> s;
                for (std::size_t p = 0; p <= qpos; ++p) {
                    double dd = 0;
                    for (std::size_t i = 0; i < D; ++i) dd += double(Q[(q * H + h) * D + i].to_float()) * Kc[(kvh * max_seq + p) * D + i].to_float();
                    s.push_back(dd / std::sqrt(double(D)));
                }
                const double mx = *std::max_element(s.begin(), s.end());
                double z = 0;
                for (auto& v : s) { v = std::exp(v - mx); z += v; }
                for (std::size_t i = 0; i < D; ++i) {
                    double acc = 0;
                    for (std::size_t p = 0; p <= qpos; ++p) acc += s[p] / z * Vc[(kvh * max_seq + p) * D + i].to_float();
                    err = std::max(err, std::fabs(acc - O[(q * H + h) * D + i].to_float()));
                }
            }
        t.expect(err <= 2e-2, name + ": FlashAttention max_err=" + std::to_string(err));
    }
}

} // namespace

#define BACKEND_TESTS(nm)                                                                                    \
    DREX_TEST(backend_##nm##_linear_parity_all_formats, "hardware," #nm) { linear_parity(t, #nm); }          \
    DREX_TEST(backend_##nm##_flash_attention_parity, "hardware," #nm) { flash_parity(t, #nm); }

BACKEND_TESTS(cuda)
BACKEND_TESTS(rocm)
BACKEND_TESTS(opencl)
BACKEND_TESTS(vulkan)
BACKEND_TESTS(metal)
BACKEND_TESTS(directml)
BACKEND_TESTS(openvino)
BACKEND_TESTS(qnn_htp)
BACKEND_TESTS(hailo)

DREX_TEST(backend_discovery_lifecycle_never_crashes, "hardware") {
    int seen = 0;
    for (auto& f : factories()) {
        for (auto& b : f.make()) {
            ++seen;
            auto st = b->initialize();
            if (st && b->is_available()) t.note(std::string(f.name) + ": available (" + b->caps().name + ")");
            else t.note(std::string(f.name) + ": unavailable (" + (st ? std::string("no device") : st.error().message) + ")");
            b->shutdown();
            b->shutdown(); // idempotent
        }
    }
    t.expect(true, "all backend factories constructed and torn down");
    (void)seen;
}

// Whole-model parity on the accelerator: GPU-resident / tiered / per-op placement vs CPU-only and vs the
// HuggingFace oracle. DREX only offloads with a probed hardware profile (`drex_probe --output <json>`), passed in
// DREX_TEST_HW_PROFILE (tests/run_all.py generates it when a GPU/NPU backend is present).
DREX_TEST(resident_model_accelerator_vs_cpu_vs_oracle, "hardware,resident") {
    const char* prof = std::getenv("DREX_TEST_HW_PROFILE");
    if (!prof || !fs::exists(prof)) t.skip("no probed hardware profile (set DREX_TEST_HW_PROFILE; run_all.py does this)");
    const fs::path fx = fs::path(drex_test::fixture_dir("models")) / "qwen2";
    if (!fs::exists(fx / "ref.json")) t.skip("model fixtures missing (tests/models/build_reference_models.py)");
    const std::vector<std::size_t> prompt = {1, 17, 42, 99, 3, 250, 7, 311, 64, 128, 5, 401, 23, 77, 190, 2, 333, 12, 480, 9};
    auto run = [&](const fs::path& model, std::uint8_t mask, std::string& placement) {
        RuntimeOptions o;
        o.hw_profile_path = prof;
        o.max_seq_len = 128;
        o.hw_mask = mask;
        o.enable_hetero = true;
        DrexRuntime rt(o);
        auto st = rt.load_model(model);
        if (!st) throw std::runtime_error(st.error().message);
        auto lg = rt.forward_logits(prompt);
        if (!lg) throw std::runtime_error(lg.error().message);
        if (auto* m = rt.model()) placement = m->placement_summary();
        return std::vector<double>(lg->begin(), lg->end());
    };
    int offloaded = 0;
    for (const char* q : {"f32", "q8_0", "q4_0", "q4_k", "q6_k", "mix_q4_k_m", "mix_iq3_xxs"}) {
        const fs::path model = fx / (std::string("model-") + q + ".gguf");
        if (!fs::exists(model)) continue;
        std::vector<float> ref(8 * 512);
        {
            std::ifstream f(fx / (std::string("ref_logits-") + q + ".bin"), std::ios::binary);
            f.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(float)));
        }
        std::vector<double> oracle(ref.end() - 512, ref.end()); // prefix length 20 is the last oracle row
        std::string p_cpu, p_gpu;
        const auto cpu = run(model, kMaskCPU, p_cpu);
        const auto gpu = run(model, kMaskGPU, p_gpu);
        offloaded += p_gpu.find("CPU-Only") == std::string::npos;
        const double e_cpu = rel_l2(cpu, gpu), e_ora = rel_l2(oracle, gpu);
        t.note(std::string(q) + ": [" + p_gpu + "] rel_l2 vs CPU " + std::to_string(e_cpu) + ", vs oracle " + std::to_string(e_ora));
        t.expect(e_cpu <= 6e-2 && e_ora <= 0.15, std::string(q) + ": accelerator logits deviate (vs CPU " +
                                                      std::to_string(e_cpu) + ", vs oracle " + std::to_string(e_ora) + ")");
    }
    t.expect(offloaded > 0, "at least one format was actually placed on the accelerator");
}

// ------------------------------------------------------------------------------------------------
// Planner invariants on synthetic device profiles (no hardware needed)
// ------------------------------------------------------------------------------------------------
namespace {
AcceleratorProfile accel(DeviceClass cls, BackendKind bk, const char* nm, bool uma, double fp16, double int8, double bw,
                         double launch_us, std::size_t vram_mb) {
    AcceleratorProfile a;
    a.caps.device_class = cls; a.caps.backend = bk; a.caps.name = nm; a.caps.available = true;
    a.caps.is_uma = uma; a.caps.supports_zero_copy = uma; a.caps.supports_fp16 = true;
    a.caps.global_mem_mb = vram_mb;
    a.launch_latency_us = launch_us; a.sync_latency_us = launch_us / 3; a.cache_flush_us = 2;
    a.peak_fp32_gflops = fp16 / 2; a.peak_fp16_gflops = fp16; a.peak_int8_gops = int8; a.peak_int4_gops = int8;
    a.mem_bw_gbps = bw;
    if (!uma) { a.h2d_bw_gbps = 12.0; a.d2h_bw_gbps = 12.0; }
    return a;
}
struct Profile { const char* name; HardwareProfile hw; };
std::vector<Profile> profiles() {
    auto base = [](double gf, double bw) {
        HardwareProfile hw = HardwareProfile::probe_live();
        hw.accelerators.clear();
        hw.peak_gflops = gf; hw.vnni_peak_gflops = gf * 2; hw.mem_bw_gbps = bw;
        hw.compute_roofline_metrics();
        return hw;
    };
    std::vector<Profile> out;
    { auto hw = base(180, 42); // Snapdragon 8 Elite phone: Adreno 830 (UMA) + Hexagon HTP
      hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::OpenCL, "Adreno 830", true, 3000, 4000, 60, 35, 0));
      hw.accelerators.push_back(accel(DeviceClass::NPU, BackendKind::QnnHtp, "Hexagon v79", true, 6000, 12000, 55, 120, 0));
      out.push_back({"android_s25_ultra", hw}); }
    { auto hw = base(40, 17); // Raspberry Pi 5 + VideoCore VII + Hailo-8L over PCIe x1
      hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::Vulkan, "VideoCore VII", true, 80, 80, 12, 60, 0));
      hw.accelerators.push_back(accel(DeviceClass::NPU, BackendKind::Hailo, "Hailo-8L", false, 3000, 13000, 8, 180, 0));
      out.push_back({"edge_rpi5_hailo", hw}); }
    { auto hw = base(600, 45); // i7 laptop + RTX 5050 (8 GB)
      hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::CUDA, "RTX 5050", false, 2247, 750, 259, 17.5, 8150));
      out.push_back({"laptop_rtx", hw}); }
    { auto hw = base(3000, 300); // dual-socket server + 2 x 80 GB GPUs
      hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::CUDA, "H100-a", false, 400000, 800000, 3350, 8, 81920));
      hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::CUDA, "H100-b", false, 400000, 800000, 3350, 8, 81920));
      out.push_back({"server_2xh100", hw}); }
    out.push_back({"cpu_only", base(300, 40)});
    return out;
}
} // namespace

DREX_TEST(planner_row_partition_invariants_all_profiles, "hardware,planner") {
    const WeightFormat fmts[] = {WeightFormat::BF16, WeightFormat::GGUF_Q8_0, WeightFormat::GGUF_Q4_K};
    for (auto& p : profiles()) {
        HeterogeneousPlanner pl(p.hw);
        for (auto [M, N, K] : std::vector<std::array<std::size_t, 3>>{{1, 64, 64}, {1, 4096, 4096}, {128, 4096, 2048},
                                                                      {512, 11008, 4096}, {7, 151936, 896}}) {
            for (auto f : fmts) {
                const auto plan = pl.plan_linear(M, N, K, f);
                const std::string id = std::string(p.name) + " M=" + std::to_string(M) + " N=" + std::to_string(N);
                t.expect(plan.cpu_rows + plan.gpu_rows + plan.npu_rows == N, id + ": rows cover N exactly");
                // disjoint, contiguous ranges
                std::vector<std::pair<std::size_t, std::size_t>> r;
                if (plan.cpu_rows) r.emplace_back(plan.cpu_begin, plan.cpu_rows);
                if (plan.gpu_rows) r.emplace_back(plan.gpu_begin, plan.gpu_rows);
                if (plan.npu_rows) r.emplace_back(plan.npu_begin, plan.npu_rows);
                std::sort(r.begin(), r.end());
                std::size_t cur = 0;
                bool contiguous = true;
                for (auto [b, c] : r) { contiguous &= (b == cur); cur = b + c; }
                t.expect(contiguous && cur == N, id + ": disjoint contiguous shards");
                t.expect(plan.speedup_est >= 0.999, id + ": predicted no slower than CPU-only (" + std::to_string(plan.speedup_est) + ")");
                if (M == 1 && N == 64) t.expect(!plan.uses_gpu() && !plan.uses_npu(), id + ": tiny op stays on CPU");
            }
        }
    }
}

DREX_TEST(planner_hw_mask_is_respected, "hardware,planner") {
    for (auto& p : profiles()) {
        HeterogeneousPlanner pl(p.hw);
        for (std::uint8_t mask : {kMaskCPU, std::uint8_t(kMaskCPU | kMaskGPU), std::uint8_t(kMaskCPU | kMaskNPU), kMaskAll}) {
            pl.set_allowed_mask(mask);
            const auto plan = pl.plan_linear(256, 8192, 4096, WeightFormat::GGUF_Q8_0);
            const std::string id = std::string(p.name) + " mask=" + std::to_string(mask);
            if (!(mask & kMaskGPU)) t.expect(plan.gpu_rows == 0, id + ": no GPU rows when GPU masked off");
            if (!(mask & kMaskNPU)) t.expect(plan.npu_rows == 0, id + ": no NPU rows when NPU masked off");
        }
    }
}

DREX_TEST(planner_capacity_placement_tiers, "hardware,planner") {
    auto fp = [](std::size_t layers, std::size_t mb_per_layer) {
        ModelMemoryFootprint f;
        f.layer_weight_bytes.assign(layers, mb_per_layer * 1024ull * 1024ull);
        f.kv_bytes_per_layer = 4ull << 20; f.lm_head_bytes = 256ull << 20; f.activation_workspace_bytes = 64ull << 20;
        f.hidden_size = 2048; f.intermediate_size = 8192; f.vocab_size = 151936; f.max_seq_len = 4096;
        return f;
    };
    for (auto& p : profiles()) {
        HeterogeneousPlanner pl(p.hw);
        const std::string n = p.name;
        const std::size_t vram = p.hw.accelerators.empty() ? 0 : p.hw.accelerators[0].caps.global_mem_mb * 1024ull * 1024ull;
        const auto small = pl.plan_model_placement(fp(24, 16), vram, 0);
        const auto huge = pl.plan_model_placement(fp(80, 400), vram, 0);
        t.expect(small.gpu_layers + small.npu_layers + small.cpu_layers == small.num_layers, n + ": small model layers accounted");
        t.expect(huge.gpu_layers + huge.npu_layers + huge.cpu_layers == huge.num_layers, n + ": huge model layers accounted");
        t.expect(huge.gpu_used_bytes <= std::max<std::size_t>(huge.gpu_budget_bytes, 1) || huge.gpu_layers == 0,
                 n + ": tiered placement stays within the GPU budget");
        if (n == "laptop_rtx") {
            t.expect(small.mode == PlacementMode::GpuResidentFull, n + ": 0.5B-class model goes fully GPU-resident");
            t.expect(huge.mode != PlacementMode::GpuResidentFull, n + ": 32 GB model does not claim full residency on 8 GB");
        }
        if (n == "cpu_only") t.expect(small.mode == PlacementMode::CpuOnly, n + ": no accelerator -> CpuOnly");
    }
}

DREX_TEST(planner_thermal_derate_never_increases_offload, "hardware,planner") {
    auto profs = profiles();
    HeterogeneousPlanner pl(profs[0].hw); // phone
    const auto cool = pl.plan_linear(128, 8192, 4096, WeightFormat::GGUF_Q8_0);
    pl.set_thermal_headroom(1.0f);
    const auto hot = pl.plan_linear(128, 8192, 4096, WeightFormat::GGUF_Q8_0);
    t.expect(hot.gpu_rows + hot.npu_rows <= cool.gpu_rows + cool.npu_rows,
             "throttling headroom does not move more rows onto GPU/NPU (" + std::to_string(cool.gpu_rows + cool.npu_rows) +
                 " -> " + std::to_string(hot.gpu_rows + hot.npu_rows) + ")");
}

DREX_TEST_MAIN("DREX hardware backends & planner")
