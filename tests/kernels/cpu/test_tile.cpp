// Tile kernels against a double-precision reference: every kernel of this CPU, every storage format, edge shapes
#include "tests/framework/drex_test.hpp"

#include "drex/common/parallel.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/kernels/cpu/tile/tile_kernel.hpp"
#include "drex/planner/planner.hpp"

#include <cmath>
#include <random>
#include <string>
#include <vector>

using namespace drex;

namespace {

struct KernelScope { // restores the default kernel when a test ends
    ~KernelScope() { (void)tile::select_kernel(""); }
};

const HardwareProfile& hw() {
    static const HardwareProfile p = HardwareProfile::probe_live();
    return p;
}

// Random bytes with sane block scales: every bit pattern of the quantized values is exercised
QuantLinearWeight random_weight(WeightFormat f, std::size_t N, std::size_t K, std::vector<std::uint8_t>& raw,
                                std::vector<aligned_vector<std::uint8_t>>& arena, ThreadPool& pool, std::mt19937& rng) {
    if (f == WeightFormat::BF16_VNNI2 || f == WeightFormat::Q8_VNNI4 || f == WeightFormat::Q4_VNNI4) {
        const WeightFormat base = f == WeightFormat::BF16_VNNI2 ? WeightFormat::BF16
                                : f == WeightFormat::Q8_VNNI4 ? WeightFormat::GGUF_Q8_0 : WeightFormat::GGUF_Q4_0;
        return convert_and_pack_weight(random_weight(base, N, K, raw, arena, pool, rng), f, true, arena, &pool, 16);
    }
    std::normal_distribution<float> nd(0.0f, 0.1f);
    QuantLinearWeight w(f, nullptr, N, K);
    raw.resize(N * w.row_bytes());
    const auto put16 = [&](std::size_t at, std::uint16_t v) { std::memcpy(raw.data() + at, &v, 2); };
    const auto half = [&](float v) { return f32_to_fp16(v); };
    if (f == WeightFormat::F32) for (std::size_t i = 0; i < N * K; ++i) { const float v = nd(rng); std::memcpy(raw.data() + 4 * i, &v, 4); }
    else if (f == WeightFormat::F16) for (std::size_t i = 0; i < N * K; ++i) put16(2 * i, half(nd(rng)));
    else if (f == WeightFormat::BF16) for (std::size_t i = 0; i < N * K; ++i) { const bf16 v = bf16::from_float(nd(rng)); std::memcpy(raw.data() + 2 * i, &v, 2); }
    else {
        for (auto& b : raw) b = static_cast<std::uint8_t>(rng());
        const bool k_quant = f == WeightFormat::GGUF_Q4_K || f == WeightFormat::GGUF_Q5_K || f == WeightFormat::GGUF_Q6_K || f == WeightFormat::GGUF_Q2_K;
        const std::size_t block = w.row_bytes() / (K / (k_quant ? 256 : 32));
        for (std::size_t at = 0; at < raw.size(); at += block) {
            const float d = 0.001f + 0.001f * static_cast<float>(rng() % 100) / 100.0f;
            if (f == WeightFormat::GGUF_Q6_K) put16(at + 208, half(d));
            else if (f == WeightFormat::GGUF_Q2_K) { put16(at + 80, half(d)); put16(at + 82, half(d)); }
            else {
                put16(at, half(d));
                if (f == WeightFormat::GGUF_Q4_1 || f == WeightFormat::GGUF_Q5_1) put16(at + 2, half(-8.0f * d));
                if (f == WeightFormat::GGUF_Q4_K || f == WeightFormat::GGUF_Q5_K) put16(at + 2, half(8.0f * d));
            }
        }
    }
    w.ptr = raw.data();
    return w;
}

} // namespace

DREX_TEST(tile_linear_matches_reference, "kernels,cpu,tile") {
    if (tile::available_kernels().empty()) t.skip("no tile kernel for this CPU");
    KernelScope scope;
    ThreadPool pool(hw());
    const RuntimePlanner planner(hw());
    std::mt19937 rng(11);
    const std::vector<WeightFormat> formats{
        WeightFormat::F32, WeightFormat::F16, WeightFormat::BF16, WeightFormat::BF16_VNNI2, WeightFormat::GGUF_Q8_0, WeightFormat::Q8_VNNI4,
        WeightFormat::GGUF_Q4_0, WeightFormat::Q4_VNNI4, WeightFormat::GGUF_Q4_1, WeightFormat::GGUF_Q5_0, WeightFormat::GGUF_Q5_1,
        WeightFormat::GGUF_Q4_K, WeightFormat::GGUF_Q5_K, WeightFormat::GGUF_Q6_K, WeightFormat::GGUF_Q2_K};
    struct Shape { std::size_t M, N, K; };
    for (const WeightFormat f : formats) {
        const bool dense = tile::is_dense_format(f);
        for (Shape s : {Shape{16, 32, 256}, {17, 48, 512}, {33, 33, 768}, {65, 7, 1024}, {47, 70, 291}}) {
            if (!dense && s.K % 256 != 0) continue;
            std::vector<std::uint8_t> raw;
            std::vector<aligned_vector<std::uint8_t>> arena;
            const QuantLinearWeight w = random_weight(f, s.N, s.K, raw, arena, pool, rng);
            if (!t.expect(w.valid(), std::string("weight ") + weight_format_profile_key(f))) continue;
            std::vector<bf16> a(s.M * s.K);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (auto& v : a) v = bf16::from_float(nd(rng));
            std::vector<float> bias(s.N), row(s.K);
            for (auto& v : bias) v = nd(rng);
            std::vector<double> ref(s.M * s.N), mag(s.M * s.N);
            for (std::size_t n = 0; n < s.N; ++n) {
                ops::dequantize_row_to_f32(w, n, row.data());
                for (std::size_t m = 0; m < s.M; ++m) {
                    double v = bias[n], g = std::abs(bias[n]);
                    for (std::size_t k = 0; k < s.K; ++k) {
                        const double p = static_cast<double>(a[m * s.K + k].to_float()) * row[k];
                        v += p; g += std::abs(p);
                    }
                    ref[m * s.N + n] = v; mag[m * s.N + n] = g;
                }
            }
            for (const tile::TileKernel* k : tile::available_kernels()) {
                (void)tile::select_kernel(k->name);
                std::vector<float> c(s.M * s.N, -1.0f);
                tile::linear_with(k, c.data(), a.data(), s.M, s.K, w, bias.data(), hw().l2_bytes, pool, pool.num_workers());
                double worst = 0.0;
                for (std::size_t i = 0; i < c.size(); ++i) worst = std::max(worst, std::abs(c[i] - ref[i]) / mag[i]);
                // BF16 panels round each weight to 8 significant bits; F32 panels only accumulate rounding
                const double tol = k->panel == tile::PanelType::Bf16Pairs ? 3e-3 : 3e-6;
                t.expect(worst < tol, std::string(k->name) + " " + weight_format_profile_key(f) + " M=" + std::to_string(s.M) + " N=" +
                         std::to_string(s.N) + " K=" + std::to_string(s.K) + " error " + std::to_string(worst));
            }
        }
    }
}

// A row's result must not depend on how many other rows are computed with it, nor on the thread count
DREX_TEST(tile_linear_is_batch_and_thread_invariant, "kernels,cpu,tile") {
    if (tile::available_kernels().empty()) t.skip("no tile kernel for this CPU");
    KernelScope scope;
    ThreadPool pool(hw());
    std::mt19937 rng(5);
    std::vector<std::uint8_t> raw;
    std::vector<aligned_vector<std::uint8_t>> arena;
    const std::size_t N = 96, K = 1024, M = 100;
    std::vector<bf16> a(M * K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : a) v = bf16::from_float(nd(rng));
    for (const WeightFormat f : {WeightFormat::BF16, WeightFormat::GGUF_Q4_K}) {
        const QuantLinearWeight w = random_weight(f, N, K, raw, arena, pool, rng);
        for (const tile::TileKernel* k : tile::available_kernels()) {
            (void)tile::select_kernel(k->name);
            std::vector<float> all(M * N), one(M * N), part(40 * N);
            tile::linear_with(k, all.data(), a.data(), M, K, w, nullptr, hw().l2_bytes, pool, pool.num_workers());
            tile::linear_with(k, one.data(), a.data(), M, K, w, nullptr, 64 * 1024, pool, 1); // other cache blocking, one thread
            tile::linear_with(k, part.data(), a.data() + 21 * K, 40, K, w, nullptr, hw().l2_bytes, pool, pool.num_workers());
            t.expect(all == one, std::string(k->name) + ": same bits with one thread and small blocks");
            t.expect(std::equal(part.begin(), part.end(), all.begin() + 21 * N), std::string(k->name) + ": same bits in a smaller batch");
        }
    }
}

DREX_TEST(tile_fused_operators_match_separate_ones, "kernels,cpu,tile") {
    if (tile::available_kernels().empty()) t.skip("no tile kernel for this CPU");
    KernelScope scope;
    ThreadPool pool(hw());
    const RuntimePlanner planner(hw());
    std::mt19937 rng(9);
    const std::size_t M = 69, K = 256;
    std::vector<std::uint8_t> r0, r1, r2;
    std::vector<aligned_vector<std::uint8_t>> arena;
    const QuantLinearWeight q = random_weight(WeightFormat::GGUF_Q4_K, 70, K, r0, arena, pool, rng);
    const QuantLinearWeight k = random_weight(WeightFormat::GGUF_Q4_K, 20, K, r1, arena, pool, rng);
    const QuantLinearWeight v = random_weight(WeightFormat::GGUF_Q6_K, 20, K, r2, arena, pool, rng);
    std::vector<bf16> a(M * K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& x : a) x = bf16::from_float(nd(rng));
    const auto same = [](const std::vector<bf16>& x, const std::vector<bf16>& y) { return std::memcmp(x.data(), y.data(), x.size() * 2) == 0; };
    for (const tile::TileKernel* kern : tile::available_kernels()) {
        (void)tile::select_kernel(kern->name);
        std::vector<bf16> qo(M * 70), ko(M * 20), vo(M * 20), q1(M * 70), k1(M * 20), v1(M * 20);
        const mdspan2d<const bf16> A(a.data(), M, K);
        ops::fused_qkv_quant_bf16_out({qo.data(), M, 70}, {ko.data(), M, 20}, {vo.data(), M, 20}, A, q, nullptr, k, nullptr, v, nullptr, planner, pool);
        ops::linear_quant_bf16_out({q1.data(), M, 70}, A, q, nullptr, planner, pool);
        ops::linear_quant_bf16_out({k1.data(), M, 20}, A, k, nullptr, planner, pool);
        ops::linear_quant_bf16_out({v1.data(), M, 20}, A, v, nullptr, planner, pool);
        t.expect(same(qo, q1) && same(ko, k1) && same(vo, v1), std::string(kern->name) + ": fused QKV");

        std::vector<bf16> g(M * 20), gf(M * 20), uf(M * 20);
        ops::fused_gate_up_swiglu_quant_bf16({g.data(), M, 20}, A, k, v, planner, pool);
        double worst = 0.0;
        for (std::size_t i = 0; i < g.size(); ++i) {
            const double x = k1[i].to_float(), want = x / (1.0 + std::exp(-x)) * v1[i].to_float();
            worst = std::max(worst, std::abs(g[i].to_float() - want) / (0.05 + std::abs(want)));
        }
        t.expect(worst < 0.03, std::string(kern->name) + ": SwiGLU error " + std::to_string(worst));
    }
}
