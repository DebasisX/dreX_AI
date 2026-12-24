// Core kernel tests: every weight format, every GEMM/GEMV shape class, RoPE, norms, attention, sampling.
//
// References are independent of DREX:
//   * quantised weights are dequantised by gguf-py (llama.cpp's reference dequantiser) at generation time
//     (python/tests/fixtures/gen_kernel_vectors.py -> tests/fixtures/kernels/kernel_vectors.gguf),
//   * RoPE inverse frequencies come from HF transformers' ROPE_INIT_FUNCTIONS,
//   * everything else is checked against straightforward FP64 loops written here.
#include "framework/drex_test.hpp"

#include "drex/models/layers/lm_head.hpp"
#include "drex/models/model_config.hpp"
#include "drex/models/layers/rope.hpp"
#include "drex/kernels/cpu/gemm.hpp"
#include "drex/profiler/hw_profile.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/loader/gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <tuple>
#include <vector>

#ifdef near
#undef near
#endif

using namespace drex;

namespace {

struct Env {
    HardwareProfile hw = HardwareProfile::probe_live();
    RuntimePlanner planner{hw};
    ThreadPool pool{hw};
};
Env& env() {
    static Env e;
    return e;
}

struct Vectors {
    std::unique_ptr<GgufArchive> g;
    std::size_t N = 0, K = 0, M_MAX = 0;
    std::vector<std::string> formats;
};

std::vector<std::string> split(const std::string& s, char d) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, d)) if (!item.empty()) out.push_back(item);
    return out;
}

Vectors& vectors(drex_test::Ctx& t) {
    static Vectors v;
    static bool loaded = false;
    if (!loaded) {
        loaded = true;
        const auto path = std::filesystem::path(drex_test::fixture_dir("kernels")) / "kernel_vectors.gguf";
        auto g = GgufArchive::open(path);
        if (g) {
            v.g = std::make_unique<GgufArchive>(std::move(*g));
            v.N = v.g->get_u64("vectors.n");
            v.K = v.g->get_u64("vectors.k");
            v.M_MAX = v.g->get_u64("vectors.m_max");
            v.formats = split(v.g->get_str("vectors.formats"), ',');
        }
    }
    if (!v.g) t.skip("tests/fixtures/kernels/kernel_vectors.gguf missing: run python/tests/fixtures/gen_kernel_vectors.py");
    return v;
}

const float* f32_tensor(Vectors& v, const std::string& name) {
    auto tv = v.g->get(name);
    if (!tv || tv->type != GgmlType::F32) throw std::runtime_error("missing F32 tensor " + name);
    return reinterpret_cast<const float*>(tv->ptr);
}

double rel_l2(const std::vector<double>& ref, const std::vector<double>& got) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        num += (ref[i] - got[i]) * (ref[i] - got[i]);
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

// Activations are BF16 in DREX; INT-dot formats also quantise them to Q8 per 32-block.
double linear_tol(const std::string& fmt) {
    if (fmt == "f32" || fmt == "f16" || fmt == "bf16") return 4e-3;
    return 2.5e-2;
}

std::vector<bf16> to_bf16(const float* p, std::size_t n) {
    std::vector<bf16> o(n);
    for (std::size_t i = 0; i < n; ++i) o[i] = bf16::from_float(p[i]);
    return o;
}

// out[m, n] = sum_k bf16(x[m, k]) * Wref[n, k] in FP64
std::vector<double> ref_linear(const std::vector<bf16>& xb, const float* wref, std::size_t M, std::size_t N, std::size_t K) {
    std::vector<double> out(M * N);
    for (std::size_t m = 0; m < M; ++m)
        for (std::size_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (std::size_t k = 0; k < K; ++k) acc += static_cast<double>(xb[m * K + k].to_float()) * wref[n * K + k];
            out[m * N + n] = acc;
        }
    return out;
}

std::vector<double> drex_linear(const QuantLinearWeight& W, const std::vector<bf16>& xb, std::size_t M) {
    auto& e = env();
    std::vector<float> out(M * W.rows);
    ops::linear_quant_f32_out(mdspan2d<float>(out.data(), M, W.rows), mdspan2d<const bf16>(xb.data(), M, W.cols), W,
                              nullptr, e.planner, e.pool);
    return {out.begin(), out.end()};
}

std::vector<double> drex_linear_bf16(const QuantLinearWeight& W, const std::vector<bf16>& xb, std::size_t M) {
    auto& e = env();
    std::vector<bf16> out(M * W.rows);
    ops::linear_quant_bf16_out(mdspan2d<bf16>(out.data(), M, W.rows), mdspan2d<const bf16>(xb.data(), M, W.cols), W,
                               nullptr, e.planner, e.pool);
    std::vector<double> o(out.size());
    for (std::size_t i = 0; i < o.size(); ++i) o[i] = out[i].to_float();
    return o;
}

const std::size_t kMs[] = {1, 2, 3, 4, 5, 8, 17};

// Number of elements whose bits differ (batch invariance is exact: no tolerance).
std::size_t n_diff(const std::vector<double>& a, const std::vector<double>& b) {
    std::size_t d = 0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) d += (a[i] != b[i]);
    return d + (a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
}

// Every row of an M-row linear must be bit-identical to the same row computed alone (M = 1), for the FP32- and
// BF16-output kernels. Returns the number of differing outputs.
std::size_t batch_rows_vs_single(const QuantLinearWeight& W, const std::vector<bf16>& xb, std::size_t M, std::size_t K) {
    std::size_t d = 0;
    const auto bat = drex_linear(W, xb, M), bat16 = drex_linear_bf16(W, xb, M);
    for (std::size_t m = 0; m < M; ++m) {
        std::vector<bf16> xr(xb.begin() + m * K, xb.begin() + (m + 1) * K);
        const auto one = drex_linear(W, xr, 1), one16 = drex_linear_bf16(W, xr, 1);
        d += n_diff(one, std::vector<double>(bat.begin() + m * W.rows, bat.begin() + (m + 1) * W.rows));
        d += n_diff(one16, std::vector<double>(bat16.begin() + m * W.rows, bat16.begin() + (m + 1) * W.rows));
    }
    return d;
}

long ordered_bf16(double v) {
    const auto bits = static_cast<long>(bf16::from_float(static_cast<float>(v)).bits);
    return (bits & 0x8000) ? -(bits & 0x7fff) : bits;
}

// Largest FP32 difference relative to the row maximum, and BF16 drift in units in the last place.
struct BatchDrift { double f32_rel = 0.0; long bf16_ulps = 0; };
BatchDrift batch_rows_drift(const QuantLinearWeight& W, const std::vector<bf16>& xb, std::size_t M, std::size_t K) {
    BatchDrift r;
    const auto bat = drex_linear(W, xb, M), bat16 = drex_linear_bf16(W, xb, M);
    for (std::size_t m = 0; m < M; ++m) {
        std::vector<bf16> xr(xb.begin() + m * K, xb.begin() + (m + 1) * K);
        const auto one = drex_linear(W, xr, 1), one16 = drex_linear_bf16(W, xr, 1);
        double row_max = 0.0, d_max = 0.0;
        for (std::size_t n = 0; n < W.rows; ++n) {
            row_max = std::max(row_max, std::fabs(one[n]));
            d_max = std::max(d_max, std::fabs(one[n] - bat[m * W.rows + n]));
            r.bf16_ulps = std::max(r.bf16_ulps, std::labs(ordered_bf16(one16[n]) - ordered_bf16(bat16[m * W.rows + n])));
        }
        if (row_max > 0.0) r.f32_rel = std::max(r.f32_rel, d_max / row_max);
    }
    return r;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Quantised weight formats (all 17 GGUF types DREX loads)
// ---------------------------------------------------------------------------------------------
DREX_TEST(quant_dequant_matches_llamacpp_reference, "core,quant,dequant") {
    auto& v = vectors(t);
    for (const auto& fmt : v.formats) {
        auto tv = v.g->get("w." + fmt);
        auto W = tv ? QuantLinearWeight::from_gguf(*tv) : Result<QuantLinearWeight>(fail(ErrorCode::IoError, "x"));
        if (!t.expect(W.has_value(), fmt + ": from_gguf failed")) continue;
        const float* ref = f32_tensor(v, "ref." + fmt);
        std::vector<float> row(v.K);
        double max_err = 0.0, max_ref = 0.0;
        for (std::size_t n = 0; n < v.N; ++n) {
            ops::dequantize_row_to_f32(*W, n, row.data());
            for (std::size_t k = 0; k < v.K; ++k) {
                max_err = std::max(max_err, std::fabs(static_cast<double>(row[k]) - ref[n * v.K + k]));
                max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref[n * v.K + k])));
            }
        }
        t.expect(max_err <= 1e-5 * std::max(1.0, max_ref) + 1e-7,
                 fmt + ": dequantize_row_to_f32 max_err=" + std::to_string(max_err) + " (max|w|=" + std::to_string(max_ref) + ")");
    }
}

DREX_TEST(quant_linear_all_formats_all_M_vs_fp64, "core,quant,gemm,gemv") {
    auto& v = vectors(t);
    const float* x = f32_tensor(v, "x");
    for (const auto& fmt : v.formats) {
        auto tv = v.g->get("w." + fmt);
        auto W = QuantLinearWeight::from_gguf(*tv);
        if (!t.expect(W.has_value(), fmt + ": from_gguf")) continue;
        const float* wref = f32_tensor(v, "ref." + fmt);
        double worst = 0.0;
        std::size_t worst_m = 0;
        for (std::size_t M : kMs) {
            auto xb = to_bf16(x, M * v.K);
            const double e1 = rel_l2(ref_linear(xb, wref, M, v.N, v.K), drex_linear(*W, xb, M));
            const double e2 = rel_l2(ref_linear(xb, wref, M, v.N, v.K), drex_linear_bf16(*W, xb, M));
            if (std::max(e1, e2) > worst) { worst = std::max(e1, e2); worst_m = M; }
        }
        t.expect(worst <= linear_tol(fmt), fmt + ": linear rel_l2=" + std::to_string(worst) + " at M=" +
                                               std::to_string(worst_m) + " (tol " + std::to_string(linear_tol(fmt)) + ")");
    }
}

// Batched decode (M=B) must agree with single-sequence decode (M=1) row by row; otherwise B>1 generations
// silently diverge from B=1 (the B=1 vs B=2 greedy mismatch seen for IQ3_XXS / IQ4_XS models).
DREX_TEST(quant_linear_batch_rows_match_single_row, "core,quant,batching") {
    // Batched decode / prefill run M > 1 rows through these kernels and single-sequence decode runs M = 1: a token's
    // outputs must be bit-identical either way, or greedy decode would depend on what else shares the batch.
    // F16 is the one exception (bounded last-bit drift, see below).
    auto& v = vectors(t);
    const float* x = f32_tensor(v, "x");
    for (const auto& fmt : v.formats) {
        auto W = QuantLinearWeight::from_gguf(*v.g->get("w." + fmt));
        if (!W) continue;
        for (std::size_t M : kMs) {
            const auto xb = to_bf16(x, M * v.K);
            if (fmt == "f16") {
                // F16 keeps two fast kernels: the decode GEMV splits each dot product across SIMD lanes, the batched
                // GEMM accumulates along K per output. Same sums, different rounding order, so allow last-bit drift
                // (measured ~2e-7 of the row max at K=512) but nothing a real bug would produce.
                const BatchDrift dr = batch_rows_drift(*W, xb, M, v.K);
                char msg[160];
                std::snprintf(msg, sizeof msg, "f16: M=%zu rows vs M=1: f32 drift %.2e of row max (<= 1e-5), "
                              "bf16 drift %ld ulp (<= 1)", M, dr.f32_rel, dr.bf16_ulps);
                t.expect(dr.f32_rel <= 1e-5 && dr.bf16_ulps <= 1, msg);
                continue;
            }
            const std::size_t d = batch_rows_vs_single(*W, xb, M, v.K);
            t.expect(d == 0, fmt + ": M=" + std::to_string(M) + " rows vs M=1: " + std::to_string(d) + " outputs differ");
        }
    }
}

// Fused gate+up+SwiGLU and fused QKV must equal the unfused ops and be M-consistent for every format
// (decode with B sequences runs M=B through these kernels; prefill runs M=seq).
DREX_TEST(fused_gate_up_swiglu_and_qkv_all_formats, "core,quant,fused,batching") {
    auto& v = vectors(t);
    auto& e = env();
    const float* x = f32_tensor(v, "x");
    const std::size_t half = 16; // split the 37-row tensor into gate [0,16) / up [16,32) and q/k/v slices
    for (const auto& fmt : v.formats) {
        auto W = QuantLinearWeight::from_gguf(*v.g->get("w." + fmt));
        if (!W) continue;
        const auto Wg = W->slice_rows(0, half), Wu = W->slice_rows(half, half);
        const auto Wq = W->slice_rows(0, 20), Wk = W->slice_rows(20, 8), Wv = W->slice_rows(28, 8);
        double worst_ref = 0.0, worst_m = 0.0, worst_qkv = 0.0;
        std::vector<double> full_gu, full_qkv;
        for (std::size_t M : {v.M_MAX, std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{5}}) {
            auto xb = to_bf16(x, M * v.K);
            std::vector<bf16> o(M * half);
            ops::fused_gate_up_swiglu_quant_bf16(mdspan2d<bf16>(o.data(), M, half), mdspan2d<const bf16>(xb.data(), M, v.K),
                                                 Wg, Wu, e.planner, e.pool);
            const auto g = drex_linear(Wg, xb, M), u = drex_linear(Wu, xb, M);
            std::vector<double> want(M * half), got(M * half);
            for (std::size_t i = 0; i < M * half; ++i) {
                want[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];
                got[i] = o[i].to_float();
            }
            worst_ref = std::max(worst_ref, rel_l2(want, got));
            if (M == v.M_MAX) full_gu = got;
            else if (fmt == "f16" && M == 1) {
                std::vector<float> gate(g.begin(), g.end()), up(u.begin(), u.end());
                std::vector<bf16> unfused(half);
                ops::apply_swiglu_f32_to_bf16(gate.data(), up.data(), unfused.data(), half);
                for (std::size_t i = 0; i < half; ++i)
                    t.expect(o[i].bits == unfused[i].bits, "f16: fused and separate GEMV agree at " + std::to_string(i));

                // As in the F16 linear test, GEMV and GEMM use different reduction orders.
                long drift = 0;
                for (std::size_t i = 0; i < got.size(); ++i)
                    drift = std::max(drift, std::labs(ordered_bf16(full_gu[i]) - ordered_bf16(got[i])));
                t.expect(drift <= 1, "f16: fused SwiGLU GEMV vs GEMM drift " + std::to_string(drift) + " BF16 ULP");
            } else {
                std::vector<double> sub(full_gu.begin(), full_gu.begin() + M * half);
                worst_m += static_cast<double>(n_diff(sub, got));
            }
            std::vector<bf16> q(M * 20), k(M * 8), vv(M * 8);
            ops::fused_qkv_quant_bf16_out(mdspan2d<bf16>(q.data(), M, 20), mdspan2d<bf16>(k.data(), M, 8),
                                          mdspan2d<bf16>(vv.data(), M, 8), mdspan2d<const bf16>(xb.data(), M, v.K),
                                          Wq, nullptr, Wk, nullptr, Wv, nullptr, e.planner, e.pool);
            std::vector<double> cat;
            for (std::size_t m = 0; m < M; ++m) {
                for (std::size_t i = 0; i < 20; ++i) cat.push_back(q[m * 20 + i].to_float());
                for (std::size_t i = 0; i < 8; ++i) cat.push_back(k[m * 8 + i].to_float());
                for (std::size_t i = 0; i < 8; ++i) cat.push_back(vv[m * 8 + i].to_float());
            }
            if (M == v.M_MAX) full_qkv = cat;
            else {
                std::vector<double> sub(full_qkv.begin(), full_qkv.begin() + cat.size());
                worst_qkv += static_cast<double>(n_diff(sub, cat));
            }
        }
        t.expect(worst_ref <= 1.5e-2, fmt + ": fused gate/up vs unfused rel_l2=" + std::to_string(worst_ref));
        t.expect(worst_m == 0, fmt + ": fused gate/up M=1..5 vs M=17 rows: " + std::to_string(worst_m) + " outputs differ");
        t.expect(worst_qkv == 0, fmt + ": fused qkv M=1..5 vs M=17 rows: " + std::to_string(worst_qkv) + " outputs differ");
    }
}

DREX_TEST(quant_argmax_lm_head_matches_linear, "core,quant,lm_head") {
    auto& v = vectors(t);
    const float* x = f32_tensor(v, "x");
    auto& e = env();
    for (const auto& fmt : v.formats) {
        auto W = QuantLinearWeight::from_gguf(*v.g->get("w." + fmt));
        if (!W) continue;
        auto xb = to_bf16(x, v.K);
        const auto logits = drex_linear(*W, xb, 1);
        const std::size_t want = static_cast<std::size_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        const std::size_t got = ops::linear_argmax_quant(std::span<const bf16>(xb.data(), v.K), *W, e.planner, e.pool);
        // allow a near-tie (fused argmax may accumulate in a different order)
        t.expect(got == want || std::fabs(logits[got] - logits[want]) <= 1e-3 * (std::fabs(logits[want]) + 1.0),
                 fmt + ": linear_argmax_quant=" + std::to_string(got) + " vs argmax(linear)=" + std::to_string(want));
    }
}

// Greedy decode must not depend on batch size: B=1 uses linear_argmax_quant, B>1 linear_batch_argmax_quant.
// Both must return exactly argmax(linear_quant_f32_out) (ties broken toward the lower id).
DREX_TEST(argmax_single_vs_batched_lm_head_consistent, "core,quant,lm_head,batching") {
    auto& v = vectors(t);
    auto& e = env();
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const auto& fmt : v.formats) {
        auto W = QuantLinearWeight::from_gguf(*v.g->get("w." + fmt));
        if (!W) continue;
        int mism_single = 0, mism_batch = 0;
        const int trials = 200;
        for (int tr = 0; tr < trials; ++tr) {
            const std::size_t M = 3;
            std::vector<bf16> xb(M * v.K);
            for (auto& z : xb) z = bf16::from_float(nd(rng));
            const auto logits = drex_linear(*W, xb, M);
            std::vector<std::size_t> batch_ids(M);
            ops::linear_batch_argmax_quant(mdspan2d<const bf16>(xb.data(), M, v.K), batch_ids, *W, e.planner, e.pool);
            for (std::size_t m = 0; m < M; ++m) {
                const auto first = logits.begin() + m * v.N;
                const std::size_t want = static_cast<std::size_t>(std::max_element(first, first + v.N) - first);
                const std::size_t single = ops::linear_argmax_quant(std::span<const bf16>(xb.data() + m * v.K, v.K), *W, e.planner, e.pool);
                mism_single += (single != want);
                mism_batch += (batch_ids[m] != want);
            }
        }
        t.expect(mism_single == 0 && mism_batch == 0,
                 fmt + ": argmax mismatches vs argmax(linear) over " + std::to_string(3 * trials) + " rows: single=" +
                     std::to_string(mism_single) + " batched=" + std::to_string(mism_batch));
    }
}

DREX_TEST(convert_and_pack_all_runtime_formats, "core,quant,pack_b,vnni") {
    auto& v = vectors(t);
    const float* x = f32_tensor(v, "x");
    const float* wsrc = f32_tensor(v, "ref.f32");
    auto src = QuantLinearWeight::from_gguf(*v.g->get("w.f32"));
    if (!t.expect(src.has_value(), "f32 source")) return;
    struct Case { const char* name; WeightFormat fmt; bool pack; std::size_t nr; double tol; };
    const Case cases[] = {
        {"bf16", WeightFormat::BF16, false, 0, 6e-3},          {"bf16_packed_nr4", WeightFormat::BF16, true, 4, 6e-3},
        {"bf16_packed_nr8", WeightFormat::BF16, true, 8, 6e-3}, {"bf16_vnni2", WeightFormat::BF16_VNNI2, true, 0, 6e-3},
        {"bf16_packed_nr16", WeightFormat::BF16, true, 16, 6e-3}, {"bf16_vnni2_nr8", WeightFormat::BF16_VNNI2, true, 8, 6e-3},
        {"bf16_vnni2_nr16", WeightFormat::BF16_VNNI2, true, 16, 6e-3}, {"f32", WeightFormat::F32, false, 0, 4e-3},
        {"f32_packed_nr8", WeightFormat::F32, true, 8, 4e-3},   {"q8_0", WeightFormat::GGUF_Q8_0, false, 0, 1.5e-2},
        {"q8_vnni4", WeightFormat::Q8_VNNI4, true, 0, 1.5e-2},  {"q4_0", WeightFormat::GGUF_Q4_0, false, 0, 1.0e-1},
        {"q4_vnni4", WeightFormat::Q4_VNNI4, true, 0, 1.0e-1},
    };
    for (const auto& c : cases) {
        std::vector<numa::NumaBuffer<std::uint8_t>> arena;
        QuantLinearWeight W = convert_and_pack_weight(*src, c.fmt, c.pack, arena, &env().pool, c.nr);
        // Quantisation error is judged over the full M_MAX x N output (single rows are too noisy for 4-bit);
        // every M must still agree with the M_MAX result row-for-row (checked in the batch test).
        auto xb = to_bf16(x, v.M_MAX * v.K);
        const double err = rel_l2(ref_linear(xb, wsrc, v.M_MAX, v.N, v.K), drex_linear(W, xb, v.M_MAX));
        std::size_t ndiff = 0;
        for (std::size_t M : kMs) ndiff += batch_rows_vs_single(W, to_bf16(x, M * v.K), M, v.K);
        // gate/up SwiGLU and QKV through the same packed weight must be M-consistent too
        std::vector<bf16> xb17 = to_bf16(x, v.M_MAX * v.K);
        std::vector<bf16> o17(v.M_MAX * W.rows), o1(W.rows);
        ops::fused_gate_up_swiglu_quant_bf16(mdspan2d<bf16>(o17.data(), v.M_MAX, W.rows),
                                             mdspan2d<const bf16>(xb17.data(), v.M_MAX, v.K), W, W, env().planner, env().pool);
        for (std::size_t m = 0; m < v.M_MAX; ++m) {
            ops::fused_gate_up_swiglu_quant_bf16(mdspan2d<bf16>(o1.data(), 1, W.rows),
                                                 mdspan2d<const bf16>(xb17.data() + m * v.K, 1, v.K), W, W, env().planner, env().pool);
            for (std::size_t i = 0; i < W.rows; ++i) ndiff += (o1[i].bits != o17[m * W.rows + i].bits);
        }
        t.expect(err <= c.tol && ndiff == 0, std::string(c.name) + ": rel_l2=" + std::to_string(err) +
                                                  " M=1 vs batched rows: " + std::to_string(ndiff) + " outputs differ");
    }
}

// On-load quantisation must produce exactly the blocks llama.cpp's reference quantiser produces, so a model
// converted by DREX at load time behaves like the same model quantised to GGUF by llama.cpp.
DREX_TEST(onload_q8_0_q4_0_bitexact_with_llamacpp_reference, "core,quant") {
    auto& v = vectors(t);
    auto src = QuantLinearWeight::from_gguf(*v.g->get("w.f32"));
    for (auto [name, fmt, bytes] : {std::tuple{"q8_0", WeightFormat::GGUF_Q8_0, 34u}, std::tuple{"q4_0", WeightFormat::GGUF_Q4_0, 18u}}) {
        std::vector<numa::NumaBuffer<std::uint8_t>> arena;
        QuantLinearWeight W = convert_and_pack_weight(*src, fmt, false, arena, nullptr);
        auto ref = v.g->get(std::string("w.") + name);
        const std::size_t total = v.N * (v.K / 32) * bytes;
        const auto* a = static_cast<const std::uint8_t*>(W.ptr);
        std::size_t diff = 0;
        for (std::size_t i = 0; i < total; ++i) diff += (a[i] != ref->ptr[i]);
        t.expect(diff == 0, std::string(name) + ": " + std::to_string(diff) + " of " + std::to_string(total) +
                                " bytes differ from llama.cpp reference blocks");
    }
}

// ---------------------------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------------------------
DREX_TEST(rope_inv_freq_matches_transformers_all_scaling_types, "core,rope") {
    auto& v = vectors(t);
    const auto cases = split(v.g->get_str("rope.cases"), ',');
    if (cases.empty()) t.skip("no RoPE cases in fixtures (transformers unavailable at generation time)");
    const auto tmp = std::filesystem::temp_directory_path() / "drex_rope_case_config.json";
    for (const auto& c : cases) {
        { std::ofstream f(tmp); f << v.g->get_str("rope." + c + ".config"); }
        auto cfg = ModelConfig::from_json_file(tmp);
        if (!t.expect(cfg.has_value(), c + ": config parse")) continue;
        const std::size_t rot = cfg->is_mla() ? cfg->qk_rope_head_dim : cfg->rotary_dim();
        auto tv = v.g->get("rope." + c + ".inv_freq");
        const float* hf = reinterpret_cast<const float*>(tv->ptr);
        const std::size_t half = tv->numel();
        if (!t.expect(half == rot / 2, c + ": rotary_dim " + std::to_string(rot) + " vs HF " + std::to_string(2 * half))) continue;
        const RopeScalingConfig sc = cfg->make_rope_scaling(/*max_seq=*/2048);
        double attn = 0.0;
        const auto inv = compute_rope_inv_freq(cfg->rope_theta, rot, sc, attn);
        double max_rel = 0.0;
        for (std::size_t j = 0; j < half; ++j) max_rel = std::max(max_rel, std::fabs(inv[j] - hf[j]) / std::fabs(hf[j]));
        t.expect(max_rel <= 2e-5, c + ": inv_freq max_rel=" + std::to_string(max_rel));
        t.near(attn, v.g->get_f32("rope." + c + ".attn"), 2e-5, c + ": attention scaling");
    }
    std::filesystem::remove(tmp);
}

// transformers 5.x writes `rope_parameters` (theta inside, nested per layer type for Gemma 3) where 4.x wrote
// top-level `rope_theta` + `rope_scaling`. Both layouts of the same model must give identical RoPE tables.
DREX_TEST(rope_parameters_v5_layout_matches_v4_rope_scaling, "core,rope") {
    const auto tmp = std::filesystem::temp_directory_path() / "drex_rope_layout_config.json";
    auto parse = [&](const std::string& body) {
        { std::ofstream f(tmp); f << "{\"model_type\":\"llama\",\"hidden_size\":512,\"num_attention_heads\":4,"
                                     "\"num_key_value_heads\":2,\"intermediate_size\":64,\"num_hidden_layers\":1,"
                                     "\"vocab_size\":64," << body << "}"; }
        return ModelConfig::from_json_file(tmp);
    };
    std::string longf = "[";
    for (int i = 0; i < 48; ++i) longf += (i ? "," : "") + std::to_string(1.0 + 0.7 * i);
    longf += "]";
    std::string shortf = "[";
    for (int i = 0; i < 48; ++i) shortf += (i ? "," : "") + std::to_string(1.0 + 0.03 * i);
    shortf += "]";
    struct Pair { const char* name; std::string v4, v5; float local_theta; };
    const Pair pairs[] = {
        {"default", R"("rope_theta":10000.0)",
                    R"("rope_parameters":{"rope_type":"default","rope_theta":10000.0})", 0.0f},
        {"gemma3", R"("head_dim":256,"rope_theta":1000000.0,"rope_local_base_freq":10000.0,)"
                   R"("rope_scaling":{"rope_type":"linear","factor":8.0})",
                   R"("head_dim":256,"rope_parameters":{"full_attention":{"rope_type":"linear","factor":8.0,)"
                   R"("rope_theta":1000000.0},"sliding_attention":{"rope_type":"default","rope_theta":10000.0}})",
                   10000.0f},
        {"llama3", R"("max_position_embeddings":131072,"rope_theta":500000.0,"rope_scaling":{"rope_type":"llama3",)"
                   R"("factor":32.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":8192})",
                   R"("max_position_embeddings":131072,"rope_parameters":{"rope_type":"llama3","rope_theta":500000.0,)"
                   R"("factor":32.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":8192})",
                   0.0f},
        {"yarn_mscale", R"("max_position_embeddings":163840,"rope_theta":10000.0,"rope_scaling":{"rope_type":"yarn",)"
                        R"("factor":40.0,"beta_fast":32,"beta_slow":1,"mscale":0.707,"mscale_all_dim":1.0,)"
                        R"("original_max_position_embeddings":4096})",
                        R"("max_position_embeddings":163840,"rope_parameters":{"rope_type":"yarn","rope_theta":10000.0,)"
                        R"("factor":40.0,"beta_fast":32,"beta_slow":1,"mscale":0.707,"mscale_all_dim":1.0,)"
                        R"("original_max_position_embeddings":4096})", 0.0f},
        {"longrope", R"("max_position_embeddings":131072,"original_max_position_embeddings":4096,)"
                     R"("partial_rotary_factor":0.75,"rope_theta":10000.0,"rope_scaling":{"type":"longrope",)"
                     R"("short_factor":)" + shortf + R"(,"long_factor":)" + longf + "}",
                     R"("max_position_embeddings":131072,"original_max_position_embeddings":4096,)"
                     R"("partial_rotary_factor":0.75,"rope_parameters":{"type":"longrope","rope_type":"longrope",)"
                     R"("rope_theta":10000.0,"original_max_position_embeddings":4096,"partial_rotary_factor":0.75,)"
                     R"("short_factor":)" + shortf + R"(,"long_factor":)" + longf + "}", 0.0f},
    };
    for (const auto& p : pairs) {
        const std::string n = p.name;
        auto a = parse(p.v4);
        auto b = parse(p.v5);
        if (!t.expect(a.has_value() && b.has_value(), n + ": config parse")) continue;
        t.near(b->rope_theta, a->rope_theta, 0.0, n + ": rope_theta");
        t.near(b->rope_local_base_freq, p.local_theta, 0.0, n + ": sliding-window theta (v5)");
        t.near(a->rope_local_base_freq, p.local_theta, 0.0, n + ": sliding-window theta (v4)");
        t.expect(a->rotary_dim() == b->rotary_dim(), n + ": rotary_dim");
        const RopeScalingConfig sa = a->make_rope_scaling(2048), sb = b->make_rope_scaling(2048);
        t.expect(sa.type == sb.type, n + ": type '" + sa.type + "' vs '" + sb.type + "'");
        t.near(sb.factor, sa.factor, 0.0, n + ": factor");
        t.expect(sa.orig_max_pos == sb.orig_max_pos, n + ": original_max_position_embeddings");
        t.expect(sa.freq_factors == sb.freq_factors, n + ": short/long factors");
        double attn_a = 0.0, attn_b = 0.0;
        const auto ia = compute_rope_inv_freq(a->rope_theta, a->rotary_dim(), sa, attn_a);
        const auto ib = compute_rope_inv_freq(b->rope_theta, b->rotary_dim(), sb, attn_b);
        t.expect(ia == ib, n + ": inv_freq identical");
        t.near(attn_b, attn_a, 0.0, n + ": attention scaling");
        t.near(b->attn_softmax_mscale(), a->attn_softmax_mscale(), 0.0, n + ": softmax mscale");
    }
    std::filesystem::remove(tmp);
}

DREX_TEST(rope_apply_half_split_and_interleaved_vs_fp64, "core,rope") {
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (bool inter : {false, true}) {
        for (std::size_t dim : {32u, 64u, 96u, 128u}) {
            RopeScalingConfig sc;
            sc.interleaved = inter;
            RotaryEmbedding rope(64, dim, 10000.f, false, {16, 24, 24}, sc);
            std::vector<bf16> h(dim);
            for (auto& x : h) x = bf16::from_float(nd(rng));
            std::vector<double> orig(dim);
            for (std::size_t i = 0; i < dim; ++i) orig[i] = h[i].to_float();
            const std::size_t pos = 37;
            rope.apply_head(h, pos);
            double max_err = 0.0;
            for (std::size_t j = 0; j < dim / 2; ++j) {
                const double ang = pos / std::pow(10000.0, 2.0 * j / dim);
                const std::size_t a = inter ? 2 * j : j, b = inter ? 2 * j + 1 : j + dim / 2;
                const double ra = orig[a] * std::cos(ang) - orig[b] * std::sin(ang);
                const double rb = orig[b] * std::cos(ang) + orig[a] * std::sin(ang);
                max_err = std::max({max_err, std::fabs(ra - h[a].to_float()), std::fabs(rb - h[b].to_float())});
            }
            t.expect(max_err <= 2e-2, std::string(inter ? "interleaved" : "half_split") + " dim=" + std::to_string(dim) +
                                          " max_err=" + std::to_string(max_err));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Norms, attention, GEMM, sampling
// ---------------------------------------------------------------------------------------------
DREX_TEST(rms_norm_and_fused_residual_vs_fp64, "core,norm") {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (std::size_t n : {7u, 64u, 255u, 896u, 4096u}) {
        for (bool zc : {false, true}) {
            std::vector<bf16> x(n), g(n), out(n), res(n), delta(n), out2(n);
            for (std::size_t i = 0; i < n; ++i) {
                x[i] = bf16::from_float(nd(rng)); g[i] = bf16::from_float(nd(rng) * 0.5f);
                res[i] = x[i]; delta[i] = bf16::from_float(nd(rng));
            }
            ops::rms_norm_row_bf16(x, g, out, 1e-6f, zc);
            double ss = 0.0;
            for (auto v : x) ss += double(v.to_float()) * v.to_float();
            const double inv = 1.0 / std::sqrt(ss / n + 1e-6);
            double err = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double gw = zc ? 1.0 + g[i].to_float() : g[i].to_float();
                err = std::max(err, std::fabs(x[i].to_float() * inv * gw - out[i].to_float()) / (std::fabs(x[i].to_float() * inv * gw) + 1e-2));
            }
            t.expect(err <= 1.6e-2, "rms_norm n=" + std::to_string(n) + " zc=" + std::to_string(zc) + " err=" + std::to_string(err));

            ops::fused_residual_rms_norm_row_bf16(res, delta, g, out2, 1e-6f, zc);
            double ss2 = 0.0;
            std::vector<double> sum(n);
            for (std::size_t i = 0; i < n; ++i) { sum[i] = double(x[i].to_float()) + delta[i].to_float(); ss2 += sum[i] * sum[i]; }
            const double inv2 = 1.0 / std::sqrt(ss2 / n + 1e-6);
            double err2 = 0.0, err_res = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double gw = zc ? 1.0 + g[i].to_float() : g[i].to_float();
                const double want = bf16::from_float(static_cast<float>(sum[i])).to_float() * inv2 * gw;
                err2 = std::max(err2, std::fabs(want - out2[i].to_float()) / (std::fabs(want) + 1e-2));
                err_res = std::max(err_res, std::fabs(sum[i] - res[i].to_float()) / (std::fabs(sum[i]) + 1e-2));
            }
            t.expect(err2 <= 2e-2 && err_res <= 1e-2, "fused_residual_rms_norm n=" + std::to_string(n) + " err=" +
                                                          std::to_string(err2) + " res_err=" + std::to_string(err_res));
        }
    }
}

namespace {
// FP64 reference attention for Q[seq_q, H*D] against K/V caches [Hkv, max_seq, D]
std::vector<double> ref_attention(const std::vector<bf16>& Q, const std::vector<bf16>& Kc, const std::vector<bf16>& Vc,
                                  std::size_t seq_q, std::size_t past, std::size_t H, std::size_t Hkv, std::size_t D,
                                  std::size_t max_seq, std::size_t window, float softcap, float scale) {
    std::vector<double> out(seq_q * H * D, 0.0);
    for (std::size_t q = 0; q < seq_q; ++q)
        for (std::size_t h = 0; h < H; ++h) {
            const std::size_t kvh = h / (H / Hkv);
            const std::size_t qpos = past + q;
            const std::size_t start = (window > 0 && qpos + 1 > window) ? qpos + 1 - window : 0;
            std::vector<double> s;
            for (std::size_t p = start; p <= qpos; ++p) {
                double d = 0.0;
                for (std::size_t i = 0; i < D; ++i)
                    d += double(Q[(q * H + h) * D + i].to_float()) * Kc[(kvh * max_seq + p) * D + i].to_float();
                d *= scale;
                if (softcap > 0.f) d = softcap * std::tanh(d / softcap);
                s.push_back(d);
            }
            const double mx = *std::max_element(s.begin(), s.end());
            double z = 0.0;
            for (auto& v : s) { v = std::exp(v - mx); z += v; }
            for (std::size_t j = 0; j < s.size(); ++j)
                for (std::size_t i = 0; i < D; ++i)
                    out[(q * H + h) * D + i] += s[j] / z * Vc[(kvh * max_seq + start + j) * D + i].to_float();
        }
    return out;
}
} // namespace

DREX_TEST(flash_gqa_attention_vs_fp64_masks_softcap_gqa, "core,attention") {
    auto& e = env();
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    struct Case { std::size_t seq_q, past, H, Hkv, D, window; float softcap, scale; const char* name; };
    const Case cases[] = {
        {9, 0, 8, 2, 64, 0, 0.f, 0.f, "prefill_gqa4"},       {1, 40, 8, 2, 64, 0, 0.f, 0.f, "decode_gqa4"},
        {1, 300, 4, 4, 128, 0, 0.f, 0.f, "decode_long_mha"}, {6, 10, 4, 1, 64, 5, 0.f, 0.f, "sliding_window_mqa"},
        {5, 3, 4, 2, 64, 0, 50.f, 0.f, "softcap"},           {4, 4, 4, 2, 64, 0, 0.f, 0.0625f, "scale_override"},
        {1, 700, 8, 2, 64, 256, 0.f, 0.f, "decode_window_split_kv"},
        {20, 0, 4, 2, 64, 6, 50.f, 0.125f, "gemma2_prefill_window_softcap_scale"},
        {1, 19, 4, 2, 64, 6, 50.f, 0.125f, "gemma2_decode_window_softcap_scale"},
        {12, 0, 4, 2, 64, 6, 0.f, 0.125f, "prefill_window_scale"},
        {12, 0, 4, 2, 64, 6, 50.f, 0.f, "prefill_window_softcap"},
    };
    for (const auto& c : cases) {
        const std::size_t max_seq = c.past + c.seq_q + 3;
        std::vector<bf16> Q(c.seq_q * c.H * c.D), Kc(c.Hkv * max_seq * c.D), Vc(c.Hkv * max_seq * c.D), O(c.seq_q * c.H * c.D);
        for (auto& v : Q) v = bf16::from_float(nd(rng));
        for (auto& v : Kc) v = bf16::from_float(nd(rng));
        for (auto& v : Vc) v = bf16::from_float(nd(rng));
        const float scale = c.scale > 0 ? c.scale : 1.0f / std::sqrt(float(c.D));
        ops::flash_gqa_bf16(mdspan2d<bf16>(O.data(), c.seq_q, c.H * c.D), mdspan2d<const bf16>(Q.data(), c.seq_q, c.H * c.D),
                            mdspan3d<const bf16>(Kc.data(), c.Hkv, max_seq, c.D), mdspan3d<const bf16>(Vc.data(), c.Hkv, max_seq, c.D),
                            c.past, c.H, c.Hkv, c.D, e.planner, e.pool, c.window, c.softcap, c.scale);
        const auto ref = ref_attention(Q, Kc, Vc, c.seq_q, c.past, c.H, c.Hkv, c.D, max_seq, c.window, c.softcap, scale);
        std::vector<double> got(O.size());
        for (std::size_t i = 0; i < O.size(); ++i) got[i] = O[i].to_float();
        const double err = rel_l2(ref, got);
        t.expect(err <= 1e-2, std::string(c.name) + ": rel_l2=" + std::to_string(err));
    }
}

DREX_TEST(bf16_gemm_gemv_odd_shapes_vs_fp64, "core,gemm,gemv") {
    auto& e = env();
    std::mt19937 rng(8);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto [M, N, K] : std::vector<std::array<std::size_t, 3>>{{1, 1, 1}, {1, 37, 129}, {2, 64, 64}, {3, 5, 7},
                                                                  {5, 130, 257}, {17, 33, 1024}, {64, 96, 96}}) {
        std::vector<bf16> A(M * K), W(N * K), C(M * N);
        for (auto& v : A) v = bf16::from_float(nd(rng));
        for (auto& v : W) v = bf16::from_float(nd(rng));
        std::vector<float> bias(N);
        for (auto& b : bias) b = nd(rng);
        ops::linear_bf16_out(mdspan2d<bf16>(C.data(), M, N), mdspan2d<const bf16>(A.data(), M, K),
                             mdspan2d<const bf16>(W.data(), N, K), bias.data(), e.planner, e.pool);
        std::vector<double> ref(M * N), got(M * N);
        for (std::size_t m = 0; m < M; ++m)
            for (std::size_t n = 0; n < N; ++n) {
                double acc = bias[n];
                for (std::size_t k = 0; k < K; ++k) acc += double(A[m * K + k].to_float()) * W[n * K + k].to_float();
                ref[m * N + n] = acc;
                got[m * N + n] = C[m * N + n].to_float();
            }
        const double err = rel_l2(ref, got);
        t.expect(err <= 6e-3, "linear_bf16_out M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" +
                                  std::to_string(K) + " rel_l2=" + std::to_string(err));
    }
}

DREX_TEST(sampling_presence_frequency_penalties_count_output_only, "core,sampling") {
    LmHead head;
    const std::vector<float> logits = {0.0f, 3.0f, 2.6f, 2.2f, -1.0f};
    std::mt19937_64 rng(1);
    SamplingParams p;
    p.temperature = 0.0f;
    t.expect(!SamplingParams{}.has_penalties() && SamplingParams{}.is_plain_greedy(), "defaults are plain greedy");

    // Token 1 appears only in the prompt: presence/frequency penalties must ignore it.
    const std::vector<std::size_t> recent = {1, 4, 4};   // prompt tail + output
    const std::vector<std::size_t> generated = {4};      // output only
    p.presence_penalty = 1.0f;
    t.expect(!p.is_plain_greedy(), "a penalty disables the zero-logits greedy fast path");
    t.expect(head.sample_from_logits(logits, p, rng, recent, generated) == 1,
             "presence penalty does not touch prompt-only tokens");
    // Once token 1 has been generated, presence 0.5 takes it from 3.0 to 2.5 < 2.6.
    const std::vector<std::size_t> gen1 = {1};
    p.presence_penalty = 0.5f;
    t.expect(head.sample_from_logits(logits, p, rng, gen1, gen1) == 2, "presence penalty demotes a generated token");
    // Frequency scales with the count: 1 generated twice -> 3.0 - 2*0.3 = 2.4 < 2.6.
    p.presence_penalty = 0.0f;
    p.frequency_penalty = 0.3f;
    const std::vector<std::size_t> gen11 = {1, 1};
    t.expect(head.sample_from_logits(logits, p, rng, gen11, gen1) == 1, "frequency 0.3 x1 keeps token 1 (2.7 > 2.6)");
    t.expect(head.sample_from_logits(logits, p, rng, gen11, gen11) == 2, "frequency 0.3 x2 demotes token 1 (2.4 < 2.6)");
    // Combined: presence + frequency on two tokens, repeat penalty on the window.
    p.presence_penalty = 0.2f;
    p.frequency_penalty = 0.1f;
    const std::vector<std::size_t> gen12 = {1, 2};
    t.expect(head.sample_from_logits(logits, p, rng, gen12, gen12) == 1, "3.0-0.3 = 2.7 still beats 2.6-0.3");
    // Repeat penalty is applied first, then presence/frequency.
    p.repeat_penalty = 1.1f;   // token 1: 3.0/1.1 - 0.3 = 2.43 > untouched token 3 (2.2)
    t.expect(head.sample_from_logits(logits, p, rng, gen12, gen12) == 1, "repeat + presence + frequency compose (1)");
    p.repeat_penalty = 1.25f;  // token 1: 3.0/1.25 - 0.3 = 2.1, token 2: 2.6/1.25 - 0.3 = 1.78 < 2.2
    t.expect(head.sample_from_logits(logits, p, rng, gen12, gen12) == 3, "repeat + presence + frequency compose (3)");
}

DREX_TEST(sampling_greedy_topk_topp_minp_repeat_penalty_seeded, "core,sampling") {
    LmHead head;
    std::vector<float> logits = {0.1f, 2.0f, 1.9f, -1.0f, 0.5f, 1.95f};
    std::mt19937_64 rng(1);
    SamplingParams p;
    p.temperature = 0.0f;
    t.expect(head.sample_from_logits(logits, p, rng) == 1, "greedy picks argmax");

    std::vector<std::size_t> recent = {1};
    p.repeat_penalty = 1.5f;
    t.expect(head.sample_from_logits(logits, p, rng, recent) == 5, "repeat penalty demotes recently used argmax");
    p.repeat_penalty = 1.0f;

    p.temperature = 1.0f; p.top_k = 1; p.top_p = 1.0f;
    for (int i = 0; i < 20; ++i) t.expect(head.sample_from_logits(logits, p, rng) == 1, "top_k=1 is greedy");

    p.top_k = 0; p.top_p = 0.01f;
    for (int i = 0; i < 20; ++i) t.expect(head.sample_from_logits(logits, p, rng) == 1, "tiny top_p keeps only top token");

    p.top_p = 1.0f; p.min_p = 0.9f;
    for (int i = 0; i < 50; ++i) {
        const auto s = head.sample_from_logits(logits, p, rng);
        t.expect(s == 1 || s == 5 || s == 2, "min_p=0.9 keeps only tokens within 90% of the max prob");
    }

    p.min_p = 0.0f; p.top_k = 0; p.temperature = 0.8f;
    std::mt19937_64 r1(42), r2(42);
    std::vector<std::size_t> a, b;
    for (int i = 0; i < 64; ++i) { a.push_back(head.sample_from_logits(logits, p, r1)); b.push_back(head.sample_from_logits(logits, p, r2)); }
    t.expect(a == b, "same seed -> identical sample stream");
    std::vector<int> hist(6, 0);
    std::mt19937_64 r3(7);
    for (int i = 0; i < 4000; ++i) hist[head.sample_from_logits(logits, p, r3)]++;
    t.expect(hist[3] < hist[1] && hist[1] > 300, "sampling distribution follows softmax(logits/T)");
}

// ---------------------------------------------------------------------------------------------
// Profile schema v6: every kernel variant drex_probe can select must be numerically identical
// in meaning (same FP64 reference), so a tuned profile can never change model outputs.
// ---------------------------------------------------------------------------------------------
namespace {

// float -> IEEE fp16 bits for values exactly representable in fp16 (normal range, <= 11 mantissa bits)
std::uint16_t f16_bits_exact(float f) {
    if (f == 0.0f) return 0;
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xFF) - 127 + 15;
    const std::uint32_t mant = (u >> 13) & 0x3FFu;
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | mant);
}

std::vector<double> ref_linear_bias(const std::vector<bf16>& x, const std::vector<float>& w, const std::vector<float>& bias,
                                    std::size_t M, std::size_t N, std::size_t K) {
    std::vector<double> out(M * N);
    for (std::size_t m = 0; m < M; ++m)
        for (std::size_t n = 0; n < N; ++n) {
            double acc = bias.empty() ? 0.0 : bias[n];
            for (std::size_t k = 0; k < K; ++k) acc += static_cast<double>(x[m * K + k].to_float()) * w[n * K + k];
            out[m * N + n] = acc;
        }
    return out;
}

} // namespace

DREX_TEST(f16_gemv_gemm_all_policy_variants_vs_fp64, "core,gemv,gemm,v6") {
    auto& e = env();
    std::mt19937 rng(61);
    std::uniform_int_distribution<int> wi(-64, 64);
    std::normal_distribution<float> nd(0.f, 1.f);
    // K = 1536 unaliased, 2048 (4 KiB rows: L1d-way aliased on 4 KiB-way caches), 1000 odd tail
    for (std::size_t K : {std::size_t{1536}, std::size_t{2048}, std::size_t{1000}}) {
        const std::size_t N = 37; // not a multiple of any NR
        std::vector<float> wf(N * K);
        std::vector<std::uint16_t> wh(N * K);
        for (std::size_t i = 0; i < N * K; ++i) {
            wf[i] = static_cast<float>(wi(rng)) / 64.0f;
            wh[i] = f16_bits_exact(wf[i]);
        }
        std::vector<float> bias(N);
        for (auto& b : bias) b = nd(rng);
        QuantLinearWeight W(WeightFormat::F16, reinterpret_cast<const std::uint8_t*>(wh.data()), N, K);

        std::size_t combos = 0, bad = 0;
        double worst = 0.0;
        // M = 1: GEMV NR x unroll x prefetch hint x distance x BF16-direct activations
        {
            std::vector<bf16> x(K);
            for (auto& v : x) v = bf16::from_float(nd(rng));
            const auto ref = ref_linear_bias(x, wf, bias, 1, N, K);
            for (std::size_t nr : {1, 2, 4, 8})
                for (std::size_t un : {4, 8})
                    for (PrefetchHint h : {PrefetchHint::None, PrefetchHint::T0, PrefetchHint::NTA})
                        for (std::size_t pf : {std::size_t{0}, std::size_t{256}})
                            for (bool direct : {false, true}) {
                                CpuDtypeKernelPolicy pol = e.planner.policy(WeightFormat::F16);
                                pol.tuned = true;
                                pol.gemv_nr = pol.gemv_nr_aliased = nr;
                                pol.gemv_k_unroll = un;
                                pol.gemv_prefetch_hint = pol.gemv_prefetch_hint_aliased = h;
                                pol.gemv_prefetch_bytes = pol.gemv_prefetch_bytes_aliased = pf;
                                pol.direct_bf16_act = direct;
                                RuntimePlanner pl(e.hw);
                                pl.set_policy(WeightFormat::F16, pol);
                                std::vector<bf16> out(N);
                                ops::linear_quant_bf16_out(mdspan2d<bf16>(out.data(), 1, N), mdspan2d<const bf16>(x.data(), 1, K),
                                                           W, bias.data(), pl, e.pool);
                                std::vector<double> got(N);
                                for (std::size_t i = 0; i < N; ++i) got[i] = out[i].to_float();
                                const double err = rel_l2(ref, got);
                                worst = std::max(worst, err);
                                ++combos;
                                if (err > 6e-3) {
                                    ++bad;
                                    t.expect(false, "f16 gemv K=" + std::to_string(K) + " nr=" + std::to_string(nr) +
                                                        " unroll=" + std::to_string(un) + " hint=" + prefetch_hint_name(h) +
                                                        " pf=" + std::to_string(pf) + " direct=" + std::to_string(direct) +
                                                        " rel_l2=" + std::to_string(err));
                                }
                            }
        }
        // M > 1: GEMM MR x MC (+ direct BF16 activations)
        for (std::size_t M : {std::size_t{3}, std::size_t{7}, std::size_t{13}}) {
            std::vector<bf16> x(M * K);
            for (auto& v : x) v = bf16::from_float(nd(rng));
            const auto ref = ref_linear_bias(x, wf, bias, M, N, K);
            for (std::size_t mr : {1, 2, 4, 6, 8})
                for (std::size_t mc : {std::size_t{8}, std::size_t{48}})
                    for (bool direct : {false, true}) {
                        CpuDtypeKernelPolicy pol = e.planner.policy(WeightFormat::F16);
                        pol.tuned = true;
                        pol.gemm_mr = mr;
                        pol.gemm_mc = mc;
                        pol.direct_bf16_act = direct;
                        RuntimePlanner pl(e.hw);
                        pl.set_policy(WeightFormat::F16, pol);
                        std::vector<bf16> out(M * N);
                        ops::linear_quant_bf16_out(mdspan2d<bf16>(out.data(), M, N), mdspan2d<const bf16>(x.data(), M, K),
                                                   W, bias.data(), pl, e.pool);
                        std::vector<double> got(M * N);
                        for (std::size_t i = 0; i < got.size(); ++i) got[i] = out[i].to_float();
                        const double err = rel_l2(ref, got);
                        worst = std::max(worst, err);
                        ++combos;
                        if (err > 6e-3) {
                            ++bad;
                            t.expect(false, "f16 gemm K=" + std::to_string(K) + " M=" + std::to_string(M) + " mr=" +
                                                std::to_string(mr) + " mc=" + std::to_string(mc) + " direct=" +
                                                std::to_string(direct) + " rel_l2=" + std::to_string(err));
                        }
                    }
        }
        t.expect(bad == 0, "f16 K=" + std::to_string(K) + ": " + std::to_string(combos) +
                               " policy variants match FP64 (worst rel_l2=" + std::to_string(worst) + ")");
    }
}

DREX_TEST(vnni4_kb_blocks_and_mc_variants_vs_fp64, "core,gemm,vnni,v6") {
    // Blocking knobs of the row kernels only: tile kernels (test_tile.cpp) take over larger batches and have none of them
    struct RowKernels { RowKernels() { (void)tile::select_kernel("off"); } ~RowKernels() { (void)tile::select_kernel(""); } } row_kernels;
    auto& e = env();
    std::mt19937 rng(62);
    std::normal_distribution<float> nd(0.f, 1.f);
    // 136 rows: several NR panels + a partial one, and enough outputs that 4-bit quantisation
    // noise of a single activation row averages out against the FP64 reference
    const std::size_t N = 136;
    // 128 blocks (multiple of every kb) and 49 blocks (odd tail for every kb)
    for (std::size_t K : {std::size_t{4096}, std::size_t{1568}}) {
        std::vector<float> wf(N * K);
        for (auto& v : wf) v = nd(rng) * 0.05f;
        QuantLinearWeight src(WeightFormat::F32, reinterpret_cast<const std::uint8_t*>(wf.data()), N, K);
        for (auto [fmt, tol, name] : std::vector<std::tuple<WeightFormat, double, const char*>>{
                 {WeightFormat::Q8_VNNI4, 1.5e-2, "q8_vnni4"}, {WeightFormat::Q4_VNNI4, 1.0e-1, "q4_vnni4"}}) {
            std::vector<numa::NumaBuffer<std::uint8_t>> arena;
            QuantLinearWeight W = convert_and_pack_weight(src, fmt, true, arena, &e.pool);
            if (!t.expect(W.valid() && W.format == fmt, std::string(name) + " packed")) continue;
            for (std::size_t M : {std::size_t{1}, std::size_t{5}, std::size_t{64}}) {
                std::vector<bf16> x(M * K);
                for (auto& v : x) v = bf16::from_float(nd(rng));
                const auto ref = ref_linear_bias(x, wf, {}, M, N, K);
                std::vector<double> first;
                double worst = 0.0, spread = 0.0;
                for (std::size_t kb : {32, 48, 64, 96})
                    for (std::size_t mc : {std::size_t{0}, std::size_t{16}, std::size_t{48}}) {
                        CpuDtypeKernelPolicy pol = e.planner.policy(fmt);
                        pol.tuned = true;
                        pol.gemm_kb_blocks = kb;
                        pol.gemm_mc = mc;
                        RuntimePlanner pl(e.hw);
                        pl.set_policy(fmt, pol);
                        std::vector<float> out(M * N);
                        ops::linear_quant_f32_out(mdspan2d<float>(out.data(), M, N), mdspan2d<const bf16>(x.data(), M, K),
                                                  W, nullptr, pl, e.pool);
                        std::vector<double> got(out.begin(), out.end());
                        worst = std::max(worst, rel_l2(ref, got));
                        if (first.empty()) first = got;
                        else               spread = std::max(spread, rel_l2(first, got));
                    }
                t.expect(worst <= tol && spread <= 1e-5,
                         std::string(name) + " K=" + std::to_string(K) + " M=" + std::to_string(M) +
                             ": kb {32,48,64,96} x mc {0,16,48} worst rel_l2=" + std::to_string(worst) +
                             " variant spread=" + std::to_string(spread));
                // K=4096 with M=64 takes the L1d K-tiled 12-row path: rows must still match the M=1 GEMV bit for bit
                const std::size_t nd_rows = batch_rows_vs_single(W, x, M, K);
                t.expect(nd_rows == 0, std::string(name) + " K=" + std::to_string(K) + " M=" + std::to_string(M) +
                                           " rows vs M=1: " + std::to_string(nd_rows) + " outputs differ");
            }
        }
    }
}

DREX_TEST(flash_gqa_tile_bc_and_split_kv_variants_vs_fp64, "core,attention,v6") {
    auto& e = env();
    std::mt19937 rng(63);
    std::normal_distribution<float> nd(0.f, 1.f);
    struct Case { std::size_t seq_q, past, H, Hkv, D, window; const char* name; };
    const Case cases[] = {
        {1, 700, 8, 2, 64, 0, "decode_long_gqa"},   {1, 333, 4, 4, 128, 0, "decode_odd_len_mha"},
        {13, 50, 8, 2, 64, 0, "prefill_gqa_hd64"},  {9, 0, 4, 1, 128, 0, "prefill_mqa_hd128"},
        {1, 600, 8, 2, 64, 200, "decode_window"},   {6, 31, 4, 2, 256, 0, "prefill_hd256"},
    };
    for (std::size_t bc : {16, 32, 64})
        for (std::size_t pbc : {std::size_t{0}, std::size_t{16}, std::size_t{64}})
            for (std::size_t split_min : {std::size_t{64}, std::size_t{1} << 20}) {
                HardwareProfile hw = e.hw;
                hw.attention.cpu_tile_bc         = bc;
                hw.attention.cpu_prefill_tile_bc = pbc;
                hw.attention.split_kv_min_len    = split_min;
                hw.attention.split_kv_max_splits = 4;
                RuntimePlanner pl(hw);
                for (const auto& c : cases) {
                    const std::size_t max_seq = c.past + c.seq_q + 5;
                    std::vector<bf16> Q(c.seq_q * c.H * c.D), Kc(c.Hkv * max_seq * c.D), Vc(c.Hkv * max_seq * c.D),
                        O(c.seq_q * c.H * c.D);
                    for (auto& v : Q) v = bf16::from_float(nd(rng));
                    for (auto& v : Kc) v = bf16::from_float(nd(rng));
                    for (auto& v : Vc) v = bf16::from_float(nd(rng));
                    const float scale = 1.0f / std::sqrt(float(c.D));
                    ops::flash_gqa_bf16(mdspan2d<bf16>(O.data(), c.seq_q, c.H * c.D),
                                        mdspan2d<const bf16>(Q.data(), c.seq_q, c.H * c.D),
                                        mdspan3d<const bf16>(Kc.data(), c.Hkv, max_seq, c.D),
                                        mdspan3d<const bf16>(Vc.data(), c.Hkv, max_seq, c.D), c.past, c.H, c.Hkv, c.D, pl,
                                        e.pool, c.window, 0.f, 0.f);
                    const auto ref = ref_attention(Q, Kc, Vc, c.seq_q, c.past, c.H, c.Hkv, c.D, max_seq, c.window, 0.f, scale);
                    std::vector<double> got(O.size());
                    for (std::size_t i = 0; i < O.size(); ++i) got[i] = O[i].to_float();
                    const double err = rel_l2(ref, got);
                    if (err > 1e-2) {
                        t.expect(false, std::string(c.name) + " B_c=" + std::to_string(bc) + " prefill_B_c=" +
                                            std::to_string(pbc) + " split_min=" + std::to_string(split_min) +
                                            " rel_l2=" + std::to_string(err));
                    }
                }
            }
    t.expect(true, "flash_gqa: B_c {16,32,64} x prefill B_c {legacy,16,64} x split-KV {on,off} cases checked");
}

// Equal logits: the lowest index wins, whichever thread computed which part (work stealing changes that every time)
DREX_TEST(argmax_ties_do_not_depend_on_threads, "core,threads") {
    auto& e = env();
    const std::size_t V = 4096, K = 256;
    std::vector<bf16> zero(3 * K, bf16::from_float(0.0f));
    std::size_t wrong = 0;
    for (const WeightFormat f : {WeightFormat::F16, WeightFormat::BF16, WeightFormat::GGUF_Q8_0}) {
        std::vector<std::uint8_t> raw(V * (f == WeightFormat::GGUF_Q8_0 ? K / 32 * 34 : 2 * K), 0);
        const QuantLinearWeight w(f, raw.data(), V, K);
        for (int i = 0; i < 300; ++i) {
            wrong += ops::linear_argmax_quant(std::span<const bf16>(zero.data(), K), w, e.planner, e.pool) != 0;
            std::size_t ids[3] = {1, 1, 1};
            ops::linear_batch_argmax_quant(mdspan2d<const bf16>(zero.data(), 3, K), ids, w, e.planner, e.pool);
            wrong += (ids[0] != 0) + (ids[1] != 0) + (ids[2] != 0);
        }
    }
    t.expect(wrong == 0, std::to_string(wrong) + " results were not the first row");
}
