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
    if (tile::is_compact(f)) {
        const WeightFormat base = file_format(f);
        return convert_and_pack_weight(random_weight(base, N, K, raw, arena, pool, rng), f, true, arena, &pool);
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
        WeightFormat::GGUF_Q4_K, WeightFormat::GGUF_Q5_K, WeightFormat::GGUF_Q6_K, WeightFormat::GGUF_Q2_K,
        WeightFormat::Q4_K_PANELS, WeightFormat::Q5_K_PANELS, WeightFormat::Q6_K_PANELS, WeightFormat::Q8_0_PANELS, WeightFormat::Q4_0_PANELS};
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
                // and integer panels also quantize the activations to 8 bits
                const double tol = k->panel == tile::PanelType::Bf16Pairs || tile::Int8Rows::handles(*k, w) ? 3e-3 : 3e-6;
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
    for (const WeightFormat f : {WeightFormat::BF16, WeightFormat::GGUF_Q4_K, WeightFormat::GGUF_Q6_K, WeightFormat::Q5_K_PANELS}) {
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
        ops::fused_qkv_quant_bf16_out(mdspan2d<bf16>(qo.data(), M, 70), mdspan2d<bf16>(ko.data(), M, 20), mdspan2d<bf16>(vo.data(), M, 20), A, q, nullptr, k, nullptr, v, nullptr, planner, pool);
        // One operator uses one arithmetic: when a kernel has no integer path for one of the formats, all weights run in float
        if (tile::Int8Rows::handles(*kern, q) != tile::Int8Rows::handles(*kern, v)) (void)tile::select_kernel("avx2_f32_6x32"); // only the AVX2 kernel lacks some
        ops::linear_quant_bf16_out(mdspan2d<bf16>(q1.data(), M, 70), A, q, nullptr, planner, pool);
        ops::linear_quant_bf16_out(mdspan2d<bf16>(k1.data(), M, 20), A, k, nullptr, planner, pool);
        ops::linear_quant_bf16_out(mdspan2d<bf16>(v1.data(), M, 20), A, v, nullptr, planner, pool);
        t.expect(same(qo, q1) && same(ko, k1) && same(vo, v1), std::string(kern->name) + ": fused QKV");

        (void)tile::select_kernel(kern->name);
        std::vector<bf16> g(M * 20), gf(M * 20), uf(M * 20);
        ops::fused_gate_up_swiglu_quant_bf16(mdspan2d<bf16>(g.data(), M, 20), A, k, v, planner, pool);
        double worst = 0.0;
        for (std::size_t i = 0; i < g.size(); ++i) {
            const double x = k1[i].to_float(), want = x / (1.0 + std::exp(-x)) * v1[i].to_float();
            worst = std::max(worst, std::abs(g[i].to_float() - want) / (0.05 + std::abs(want)));
        }
        t.expect(worst < 0.03, std::string(kern->name) + ": SwiGLU error " + std::to_string(worst));
    }
}

// 8-wide packed Q8 / Q4 weights with the run-time selected integer kernel: right values, and one row = any batch
DREX_TEST(int8_panels_match_reference_and_single_rows, "kernels,cpu,tile,quant") {
    KernelScope scope;
    ThreadPool pool(hw());
    const RuntimePlanner planner(hw());
    std::mt19937 rng(21);
    bool any = false;
    for (const tile::TileKernel* kern : tile::available_kernels()) {
        if (kern->int8 == nullptr || kern->int8->q4 == nullptr) continue;
        any = true;
        (void)tile::select_kernel(kern->name);
        for (const auto [base, packed] : {std::pair{WeightFormat::GGUF_Q8_0, WeightFormat::Q8_VNNI4}, std::pair{WeightFormat::GGUF_Q4_0, WeightFormat::Q4_VNNI4},
                                          std::pair{WeightFormat::GGUF_Q4_K, WeightFormat::Q4_VNNI4}}) {
            const std::size_t M = 31, N = 77, K = 1536;
            std::vector<std::uint8_t> raw;
            std::vector<aligned_vector<std::uint8_t>> arena;
            const QuantLinearWeight src = random_weight(base, N, K, raw, arena, pool, rng), w = convert_and_pack_weight(src, packed, true, arena, &pool, 8);
            const std::string what = std::string(kern->name) + " " + weight_format_profile_key(base) + " packed: ";
            if (!t.expect(w.format == packed && w.pack_nr == 8, what + "8-wide panels")) continue;
            std::vector<bf16> a(M * K), all(M * N), one(N);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (auto& v : a) v = bf16::from_float(nd(rng));
            std::vector<float> bias(N), row(K);
            for (auto& v : bias) v = nd(rng);
            ops::linear_quant_bf16_out(mdspan2d<bf16>(all.data(), M, N), mdspan2d<const bf16>(a.data(), M, K), w, bias.data(), planner, pool);
            double worst = 0.0;
            for (std::size_t n = 0; n < N; ++n) {
                ops::dequantize_row_to_f32(src, n, row.data());
                for (std::size_t m = 0; m < M; ++m) {
                    double v = bias[n], g = std::abs(bias[n]);
                    for (std::size_t k = 0; k < K; ++k) { const double p = static_cast<double>(a[m * K + k].to_float()) * row[k]; v += p; g += std::abs(p); }
                    worst = std::max(worst, std::abs(all[m * N + n].to_float() - v) / g);
                }
            }
            t.expect(worst < 3e-3, what + "error " + std::to_string(worst));
            std::size_t differ = 0;
            for (const std::size_t batch : {1u, 2u, 5u, 7u, 13u}) {
                std::vector<bf16> part(batch * N);
                ops::linear_quant_bf16_out(mdspan2d<bf16>(part.data(), batch, N), mdspan2d<const bf16>(a.data() + 9 * K, batch, K), w, bias.data(), planner, pool);
                for (std::size_t i = 0; i < part.size(); ++i) differ += part[i].bits != all[9 * N + i].bits;
            }
            t.expect(differ == 0, what + std::to_string(differ) + " values depend on the batch size");
        }
    }
    if (!any) t.skip("no integer panel kernel for this CPU");
}

// The kernels for compact panels: every instruction set of this CPU, any batch, and every operator that takes weights
DREX_TEST(compact_panels_match_reference_and_single_rows, "kernels,cpu,tile,quant") {
    if (tile::compact_kernel() == nullptr) t.skip("no kernel for compact panels on this CPU");
    ThreadPool pool(hw());
    const RuntimePlanner planner(hw());
    std::mt19937 rng(33);
    for (const WeightFormat gguf : {WeightFormat::GGUF_Q4_K, WeightFormat::GGUF_Q5_K, WeightFormat::GGUF_Q6_K, WeightFormat::GGUF_Q8_0, WeightFormat::GGUF_Q4_0}) {
        const WeightFormat f = tile::compact_format(gguf);
        const std::size_t M = 19, N = 77, K = 2816; // several cache passes, a partly filled last panel
        std::vector<std::uint8_t> raw;
        std::vector<aligned_vector<std::uint8_t>> arena;
        const QuantLinearWeight src = random_weight(gguf, N, K, raw, arena, pool, rng);
        std::vector<bf16> a(M * K);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : a) v = bf16::from_float(nd(rng));
        std::vector<double> ref(M * N), mag(M * N);
        std::vector<float> row(K);
        for (std::size_t n = 0; n < N; ++n) {
            ops::dequantize_row_to_f32(src, n, row.data());
            for (std::size_t m = 0; m < M; ++m)
                for (std::size_t k = 0; k < K; ++k) { const double p = static_cast<double>(a[m * K + k].to_float()) * row[k]; ref[m * N + n] += p; mag[m * N + n] += std::abs(p); }
        }
        aligned_vector<tile::ActBlockQ8> q(M * K / 32);
        for (std::size_t m = 0; m < M; ++m) ops::vnni::quantize_bf16_row_act_q8(a.data() + m * K, q.data() + m * K / 32, K);
        for (const tile::CompactKernel* k : {tile::avx512_vnni_compact_kernel(), tile::avx_vnni_compact_kernel(), tile::avx2_compact_kernel()}) {
            if (k == nullptr || k->run(f) == nullptr) continue;
            const std::string what = std::string(k->name) + " " + weight_format_profile_key(f) + ": ";
            const std::size_t L = k->lanes, panels = (N + L - 1) / L, bytes = K / tile::compact_cols(f) * tile::compact_block(f, L).bytes, wide = panels * L;
            aligned_vector<std::uint8_t> p(panels * bytes);
            for (std::size_t i = 0; i < panels; ++i)
                tile::pack_compact_panel(gguf, raw.data() + i * L * src.row_bytes(), src.row_bytes(), std::min(L, N - i * L), K, L, p.data() + i * bytes);
            std::vector<std::uint8_t> back(src.row_bytes());
            std::size_t lost = 0;
            for (std::size_t n = 0; n < N; ++n) {
                tile::unpack_compact_row(gguf, p.data() + n / L * bytes, n % L, L, K, back.data());
                lost += std::memcmp(back.data(), raw.data() + n * src.row_bytes(), back.size()) != 0;
            }
            t.expect(lost == 0, what + std::to_string(lost) + " rows changed in the round trip");
            std::vector<float> c(M * wide), one(wide);
            k->run(f)(q.data(), M, p.data(), panels, K / 32, c.data(), wide);
            const std::size_t R = k->strip_rows(f), per = K / 32 * tile::ActStrip::block_bytes(R);
            aligned_vector<std::uint8_t> strips((M + R - 1) / R * per);
            for (std::size_t m = 0; m < M; m += R) tile::pack_act_strip(q.data() + m * K / 32, K / 32, std::min(R, M - m), R, K / 32, strips.data() + m / R * per);
            std::vector<float> from_strips(M * wide);
            k->run_strips(f)(strips.data(), M, p.data(), panels, K / 32, from_strips.data(), wide);
            t.expect(from_strips == c, what + "interleaved activations give the same bits");
            double worst = 0.0;
            for (std::size_t m = 0; m < M; ++m) for (std::size_t n = 0; n < N; ++n) worst = std::max(worst, std::abs(c[m * wide + n] - ref[m * N + n]) / mag[m * N + n]);
            t.expect(worst < 3e-3, what + "error " + std::to_string(worst));
            std::size_t differ = 0;
            for (std::size_t m = 0; m < M; ++m) {
                k->run(f)(q.data() + m * K / 32, 1, p.data(), panels, K / 32, one.data(), wide);
                differ += !std::equal(one.begin(), one.end(), c.begin() + static_cast<std::ptrdiff_t>(m * wide));
            }
            t.expect(differ == 0, what + std::to_string(differ) + " rows depend on the batch size");
        }
        // Through the operators: ranges that start inside a panel, fused layers, full logits and the token pick agree
        const QuantLinearWeight w = convert_and_pack_weight(src, f, true, arena, &pool), v = convert_and_pack_weight(src.slice_rows(3, 21), f, true, arena, &pool);
        if (!w.pack_nr) continue; // no kernel for this format on this CPU
        const std::string what = std::string(weight_format_profile_key(f)) + " operators: ";
        std::vector<float> bias(N, 0.25f);
        std::vector<bf16> out(M * N), kq(M * N), kk(M * 21), kv(M * 21), first(N);
        std::vector<float> logits(M * N);
        const mdspan2d<const bf16> A(a.data(), M, K);
        ops::linear_quant_bf16_out(mdspan2d<bf16>(out.data(), M, N), A, w, bias.data(), planner, pool);
        ops::fused_qkv_quant_bf16_out(mdspan2d<bf16>(kq.data(), M, N), mdspan2d<bf16>(kk.data(), M, 21), mdspan2d<bf16>(kv.data(), M, 21), A, w, bias.data(), v, nullptr, v, nullptr, planner, pool);
        ops::linear_quant_f32_out(mdspan2d<float>(logits.data(), M, N), A, w, bias.data(), planner, pool);
        std::size_t differ = 0;
        for (std::size_t i = 0; i < out.size(); ++i) differ += out[i].bits != kq[i].bits || out[i].bits != bf16::from_float(logits[i]).bits;
        for (std::size_t m = 0; m < M; ++m) {
            ops::linear_quant_bf16_out(mdspan2d<bf16>(first.data(), 1, N), mdspan2d<const bf16>(a.data() + m * K, 1, K), w, bias.data(), planner, pool);
            for (std::size_t n = 0; n < N; ++n) differ += first[n].bits != out[m * N + n].bits;
        }
        t.expect(differ == 0, what + std::to_string(differ) + " values differ between operators or batch sizes");
        std::vector<std::size_t> ids(M);
        ops::linear_batch_argmax_quant(A, ids, w, planner, pool);
        std::size_t wrong = 0;
        for (std::size_t m = 0; m < M; ++m) {
            const auto top = static_cast<std::size_t>(std::max_element(logits.begin() + static_cast<std::ptrdiff_t>(m * N), logits.begin() + static_cast<std::ptrdiff_t>((m + 1) * N)) - logits.begin()) - m * N;
            wrong += ids[m] != top;
            wrong += ops::linear_argmax_quant(std::span<const bf16>(a.data() + m * K, K), w, planner, pool) != top;
        }
        t.expect(wrong == 0, what + std::to_string(wrong) + " wrong tokens");
        std::vector<float> r0(K), r1(K);
        ops::dequantize_row_to_f32(src, 50, r0.data());
        ops::dequantize_row_to_f32(w, 50, r1.data());
        t.expect(r0 == r1, what + "a row reads back unchanged");
    }
}

DREX_TEST(int8_cache_rows_decode_to_the_exact_product, "kernels,cpu,attention") {
    std::vector<std::uint8_t> row(255);
    for (std::size_t i = 0; i < row.size(); ++i) row[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>(i) - 127));
    for (const float scale : {0.01f, 0.013f, 0.0179f, 1.0f, 3.3e-5f}) {
        std::vector<float> f(row.size(), 0.0f);
        ops::kv_detail::axpy_f32_quant_kv(f.data(), 1.0f, row.data(), scale, row.size(), 1);
        std::vector<bf16> b(row.size());
        simd::f32_to_bf16_row(f.data(), b.data(), b.size());
        for (std::size_t i = 0; i < row.size(); ++i) {
            const float want = static_cast<float>(static_cast<int>(i) - 127) * scale;
            if (f[i] == want && b[i].bits == bf16::from_float(want).bits) continue;
            t.expect(false, "scale " + std::to_string(scale) + ", " + std::to_string(static_cast<int>(i) - 127) + ": " + std::to_string(f[i]) + " and bits " + std::to_string(b[i].bits) +
                                ", not " + std::to_string(want) + " and " + std::to_string(bf16::from_float(want).bits));
            break;
        }
    }
    t.expect(true, "255 values at five scales");
}

DREX_TEST(tile_attention_matches_reference_for_every_kv_store, "kernels,cpu,tile,attention") {
    if (tile::available_kernels().empty()) t.skip("no tile kernel for this CPU");
    KernelScope scope;
    ThreadPool pool(hw());
    const RuntimePlanner planner(hw());
    std::mt19937 rng(5);
    struct Case { std::size_t queries, past, H, G, D, window; float softcap; };
    const Case cases[] = {
        {16, 0, 4, 2, 64, 0, 0.0f},   {77, 0, 4, 1, 48, 0, 0.0f},    {200, 0, 2, 2, 128, 0, 0.0f}, {33, 611, 4, 2, 64, 0, 0.0f},
        {1, 0, 4, 2, 64, 0, 0.0f},    {1, 700, 8, 2, 64, 0, 0.0f},   {5, 333, 6, 2, 128, 0, 0.0f},  {3, 90, 7, 1, 80, 40, 0.0f},
        {15, 17, 3, 3, 30, 0, 4.0f},  {2, 1000, 2, 1, 256, 0, 0.0f},
        {130, 300, 2, 1, 32, 97, 0.0f}, {50, 0, 2, 2, 30, 7, 0.0f},  {64, 40, 2, 1, 256, 0, 5.0f}, {19, 500, 3, 3, 64, 256, 3.0f}};
    for (const Case& c : cases) {
        const std::size_t T = c.past + c.queries, cap = T + 5, W = c.H * c.D, block = 24, pages = (cap + block - 1) / block, layers = 2;
        std::normal_distribution<float> nd(0.0f, 0.6f);
        // int8 cache; the bf16 caches hold the same values, so all three stores must give the same bits
        std::vector<std::uint8_t> k8(c.G * cap * c.D), v8(k8.size());
        std::vector<float> ks(c.G * cap), vs(ks.size());
        std::vector<bf16> k(k8.size()), v(k8.size()), q(c.queries * W);
        for (auto& x : q) x = bf16::from_float(nd(rng));
        for (std::size_t r = 0; r < ks.size(); ++r) {
            ks[r] = 0.01f + 0.001f * static_cast<float>(rng() % 9);
            vs[r] = 0.01f + 0.001f * static_cast<float>(rng() % 9);
            for (std::size_t d = 0; d < c.D; ++d) {
                // int, not int8_t: MSVC 19.44 turns static_cast<float>(static_cast<int8_t>(rng() % 255 - 127)) into numbers below -128
                const int a = static_cast<int>(rng() % 255) - 127, b = static_cast<int>(rng() % 255) - 127;
                k8[r * c.D + d] = static_cast<std::uint8_t>(a); v8[r * c.D + d] = static_cast<std::uint8_t>(b);
                k[r * c.D + d] = bf16::from_float(static_cast<float>(a) * ks[r]); v[r * c.D + d] = bf16::from_float(static_cast<float>(b) * vs[r]);
            }
        }
        // Both stores hold the same values: checked here and after the engine has run
        const auto stores_agree = [&](const std::string& when) {
            std::size_t wrong = 0;
            std::string first;
            for (std::size_t i = 0; i < k8.size(); ++i) {
                const int a = static_cast<std::int8_t>(k8[i]), b = static_cast<std::int8_t>(v8[i]);
                const float x = static_cast<float>(a) * ks[i / c.D], y = static_cast<float>(b) * vs[i / c.D];
                if (bf16::from_float(x).bits == k[i].bits && bf16::from_float(y).bits == v[i].bits) continue;
                if (++wrong <= 6) first += " [" + std::to_string(i) + ": k " + std::to_string(a) + "*" + std::to_string(ks[i / c.D]) + "=" + std::to_string(k[i].to_float()) + "?, v " +
                                           std::to_string(b) + "*" + std::to_string(vs[i / c.D]) + "=" + std::to_string(v[i].to_float()) + "?]";
            }
            t.expect(wrong == 0, "test data " + when + ", q=" + std::to_string(c.queries) + ": " + std::to_string(wrong) + " of " + std::to_string(k8.size()) + " values differ" + first);
        };
        stores_agree("at the start");
        std::vector<std::uint32_t> table(pages);
        for (std::size_t i = 0; i < pages; ++i) table[i] = static_cast<std::uint32_t>(pages - 1 - i);
        std::vector<bf16> kp(pages * layers * c.G * block * c.D), vp(kp.size());
        for (std::size_t g = 0; g < c.G; ++g)
            for (std::size_t p = 0; p < cap; ++p) {
                const std::size_t at = ((table[p / block] * layers + 1) * c.G + g) * block * c.D + p % block * c.D;
                std::copy_n(k.data() + (g * cap + p) * c.D, c.D, kp.data() + at);
                std::copy_n(v.data() + (g * cap + p) * c.D, c.D, vp.data() + at);
            }

        const double scale = 1.0 / std::sqrt(static_cast<double>(c.D));
        std::vector<double> ref(c.queries * W);
        for (std::size_t i = 0; i < c.queries; ++i)
            for (std::size_t h = 0; h < c.H; ++h) {
                const std::size_t g = h / (c.H / c.G), hi = c.past + i + 1, lo = c.window > 0 && hi > c.window ? hi - c.window : 0;
                std::vector<double> s(hi, 0.0);
                double top = -1e300, sum = 0.0;
                for (std::size_t p = lo; p < hi; ++p) {
                    for (std::size_t d = 0; d < c.D; ++d) s[p] += static_cast<double>(q[i * W + h * c.D + d].to_float()) * k[(g * cap + p) * c.D + d].to_float();
                    s[p] *= scale;
                    if (c.softcap > 0.0f) s[p] = c.softcap * std::tanh(s[p] / c.softcap);
                    top = std::max(top, s[p]);
                }
                for (std::size_t p = lo; p < hi; ++p) sum += s[p] = std::exp(s[p] - top);
                for (std::size_t p = lo; p < hi; ++p)
                    for (std::size_t d = 0; d < c.D; ++d) ref[i * W + h * c.D + d] += s[p] / sum * v[(g * cap + p) * c.D + d].to_float();
            }

        const auto dense = [&](std::size_t from, std::size_t n, ThreadPool& pl, bf16* out) {
            ops::flash_gqa_bf16(mdspan2d<bf16>(out, n, W), mdspan2d<const bf16>(q.data() + from * W, n, W), mdspan3d<const bf16>(k.data(), c.G, cap, c.D),
                                mdspan3d<const bf16>(v.data(), c.G, cap, c.D), c.past + from, c.H, c.G, c.D, planner, pl, c.window, c.softcap);
        };
        const auto same = [](const std::vector<bf16>& a, const std::vector<bf16>& b) {
            return std::equal(a.begin(), a.end(), b.begin(), [](bf16 x, bf16 y) { return x.bits == y.bits; });
        };
        const auto int8 = [&](bf16* out) {
            ops::flash_gqa_quant_kv(mdspan2d<bf16>(out, c.queries, W), mdspan2d<const bf16>(q.data(), c.queries, W), k8.data(), v8.data(), ks.data(), vs.data(),
                                    c.D, 1, cap, c.past, c.H, c.G, c.D, planner, pool, c.window, c.softcap);
        };
        const auto error = [&](const std::vector<bf16>& a) {
            double err = 0.0, norm = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) { const double d = a[i].to_float() - ref[i]; err += d * d; norm += ref[i] * ref[i]; }
            return std::sqrt(err / norm);
        };
        { // The code for CPUs without a tile kernel
            (void)tile::select_kernel("off");
            std::vector<bf16> a(q.size()), b(q.size());
            dense(0, c.queries, pool, a.data());
            int8(b.data());
            stores_agree("after the engine ran");
            t.expect(error(a) < 1e-2 && error(b) < 1e-2, "no tile kernel, q=" + std::to_string(c.queries) + ": relative errors " + std::to_string(error(a)) + " and, int8 cache, " + std::to_string(error(b)));
        }
        for (const tile::TileKernel* kern : tile::available_kernels()) {
            (void)tile::select_kernel(kern->name);
            const std::string what = std::string(kern->name) + " q=" + std::to_string(c.queries) + " past=" + std::to_string(c.past) + " D=" + std::to_string(c.D) + ": ";
            std::vector<bf16> out(q.size()), other(q.size());
            dense(0, c.queries, pool, out.data());
            t.expect(error(out) < 4e-3, what + "relative error " + std::to_string(error(out)));

            HardwareProfile one = hw();
            one.physical_cores = 1;
            one.cores.resize(std::min<std::size_t>(1, one.cores.size()));
            ThreadPool single(one);
            dense(0, c.queries, single, other.data());
            t.expect(same(out, other), what + "one thread gives the same bits");
            if (c.queries >= 2 * tile::kMinQueries) {
                const std::size_t cut = c.queries - tile::kMinQueries;
                dense(0, cut, pool, other.data());
                dense(cut, tile::kMinQueries, pool, other.data() + cut * W);
                t.expect(same(out, other), what + "a prompt in two parts gives the same bits");
            }
            if (c.queries < tile::kMinQueries) {
                for (std::size_t i = 0; i < c.queries; ++i) dense(i, 1, pool, other.data() + i * W);
                t.expect(same(out, other), what + "queries one by one give the same bits");
                // Two copies of the sequence in one paged batch, the second one shorter
                std::vector<bf16> q2(q), out2((2 * c.queries - 1) * W);
                q2.insert(q2.end(), q.begin(), q.end() - static_cast<std::ptrdiff_t>(W));
                const std::size_t both[] = {c.queries, c.queries - 1}, pasts[] = {c.past, c.past};
                std::vector<std::uint32_t> tables(table);
                tables.insert(tables.end(), table.begin(), table.end());
                const std::size_t rows = 2 * c.queries - 1;
                ops::flash_gqa_paged_bf16(mdspan2d<bf16>(out2.data(), rows, W), mdspan2d<const bf16>(q2.data(), rows, W), kp.data(), vp.data(), 1, layers, block,
                                          both, pasts, tables, pages, c.H, c.G, c.D, planner, pool, c.window, c.softcap);
                std::vector<bf16> want(out);
                want.insert(want.end(), out.begin(), out.end() - static_cast<std::ptrdiff_t>(W));
                t.expect(same(out2, want), what + "a paged batch gives the same bits");
            }
            const std::size_t lens[] = {c.queries}, past[] = {c.past};
            ops::flash_gqa_paged_bf16(mdspan2d<bf16>(other.data(), c.queries, W), mdspan2d<const bf16>(q.data(), c.queries, W), kp.data(), vp.data(), 1, layers, block,
                                      lens, past, table, pages, c.H, c.G, c.D, planner, pool, c.window, c.softcap);
            t.expect(same(out, other), what + "paged cache gives the same bits");
            int8(other.data());
            std::size_t differ = 0;
            double most = 0.0;
            for (std::size_t i = 0; i < out.size(); ++i)
                if (out[i].bits != other[i].bits) { ++differ; most = std::max(most, std::abs(static_cast<double>(out[i].to_float()) - other[i].to_float())); }
            t.expect(differ == 0, what + "int8 cache gives the same bits (" + std::to_string(differ) + " of " + std::to_string(out.size()) + " differ, by up to " + std::to_string(most) + ")");
        }
    }
}
