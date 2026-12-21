#pragma once

#include "drex/common/weight_format.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace drex::strategy {

enum class WorkloadClass : std::uint8_t {
    TextPrefill, TextDecode, Attention, Speculative, Multimodal, ImageGeneration, ImageEdit, Server,
    Text, // one request end to end: TTFT and inter-token latency together
};

inline const char* workload_class_name(WorkloadClass c) noexcept {
    switch (c) {
        case WorkloadClass::TextPrefill:     return "prefill";
        case WorkloadClass::TextDecode:      return "decode";
        case WorkloadClass::Attention:       return "attention";
        case WorkloadClass::Speculative:     return "speculative";
        case WorkloadClass::Multimodal:      return "multimodal";
        case WorkloadClass::ImageGeneration: return "image_gen";
        case WorkloadClass::ImageEdit:       return "image_edit";
        case WorkloadClass::Server:          return "server";
        case WorkloadClass::Text:            return "text";
    }
    return "unknown";
}

// Length bucket = smallest power of two >= n, with 1, 2, 3 and 4 kept exact because
// single-token and very small batches run different kernels.
inline std::size_t length_bucket(std::size_t n) noexcept {
    if (n <= 4) return std::max<std::size_t>(1, n);
    constexpr std::size_t kTop = std::size_t{1} << (sizeof(std::size_t) * 8 - 1);
    return n > kTop ? kTop : std::bit_ceil(n);
}

// One linear operator as the kernels see it. N and K are exactly the values given to
// RuntimePlanner::plan_linear_for_format, so a tuned policy can be installed under the same key.
struct OperatorShape {
    std::string  role;                  // "qkv", "attn_out", "ffn_gate_up", "ffn_down", "lm_head", ...
    WeightFormat fmt              = WeightFormat::Empty;
    std::size_t  N                = 0;  // output rows
    std::size_t  K                = 0;  // input width
    std::size_t  row_bytes        = 0;  // weight row stride
    std::size_t  stream_row_bytes = 0;  // bytes streamed per output row (gate + up: 2 * row_bytes)
    std::size_t  per_forward      = 0;  // executions in one forward pass
    bool         last_token_only  = false; // runs with M = 1 even in prefill (LM head)

    bool same_kernel_key(const OperatorShape& o) const noexcept {
        return fmt == o.fmt && N == o.N && K == o.K && row_bytes == o.row_bytes &&
               stream_row_bytes == o.stream_row_bytes && last_token_only == o.last_token_only;
    }
    double bytes_per_forward() const noexcept {
        return static_cast<double>(N) * static_cast<double>(stream_row_bytes) * static_cast<double>(per_forward);
    }
    double flops_per_forward(std::size_t tokens) const noexcept {
        const double m = last_token_only ? 1.0 : static_cast<double>(tokens);
        const double streams = row_bytes > 0 ? static_cast<double>(stream_row_bytes) / static_cast<double>(row_bytes) : 1.0;
        return 2.0 * m * static_cast<double>(N) * static_cast<double>(K) * streams * static_cast<double>(per_forward);
    }
};

// What a loaded model needs from the hardware. Filled by IModel implementations.
struct ModelWorkload {
    std::string architecture;
    std::string kv_dtype;
    std::size_t layers = 0, hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, vocab = 0;
    std::size_t max_seq_len        = 0;
    std::size_t kv_bytes_per_token = 0;
    std::size_t sliding_window     = 0;
    bool        tied_embeddings    = false;
    bool        multimodal         = false;
    std::size_t bos_token_id       = 0;
    bool        add_bos_token      = false;
    std::vector<OperatorShape> ops;

    // Zero denotes full attention. Some models alternate full and local layers.
    std::vector<std::size_t> attention_windows;

    double attention_pairs(std::size_t tokens, bool decode) const noexcept {
        double pairs = 0;
        for (std::size_t i = 0; i < layers; ++i) {
            const auto window = i < attention_windows.size() ? attention_windows[i] : sliding_window;
            const double w = static_cast<double>(window ? std::min(window, tokens) : tokens);
            pairs += decode ? w : w * (2.0 * tokens - w + 1) / 2;
        }
        return pairs;
    }
    double attention_flops(std::size_t tokens, bool decode) const noexcept {
        return 4.0 * heads * head_dim * attention_pairs(tokens, decode);
    }
    double kv_read_bytes(std::size_t tokens) const noexcept {
        return layers ? attention_pairs(tokens, true) * kv_bytes_per_token / layers : 0;
    }

    // Identical shapes are merged: one measurement covers all their executions
    void add(OperatorShape op) {
        if (op.N == 0 || op.K == 0 || op.per_forward == 0) return;
        if (op.stream_row_bytes == 0) op.stream_row_bytes = op.row_bytes;
        for (OperatorShape& e : ops) {
            if (!e.same_kernel_key(op)) continue;
            e.per_forward += op.per_forward;
            if (("+" + e.role + "+").find("+" + op.role + "+") == std::string::npos) e.role += "+" + op.role;
            return;
        }
        ops.push_back(std::move(op));
    }

    // Weight bytes read to produce one token: the memory-bound part of the ITL
    double decode_bytes() const noexcept {
        double b = 0.0;
        for (const OperatorShape& o : ops) b += o.bytes_per_forward();
        return b;
    }

    // T_model = sum(frequency * T_op). `op_us(op)` is the time of one execution in microseconds.
    template <typename F>
    double weighted_us(F&& op_us) const {
        double t = 0.0;
        for (const OperatorShape& o : ops) t += static_cast<double>(o.per_forward) * op_us(o);
        return t;
    }

    // Tuning order: operators that move the most bytes per token first
    std::vector<std::size_t> by_cost() const {
        std::vector<std::size_t> idx(ops.size());
        for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
        std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) {
            return ops[a].bytes_per_forward() > ops[b].bytes_per_forward();
        });
        return idx;
    }
};

// FNV-1a over length-prefixed fields. Stable across runs, platforms and compilers.
class Fingerprint {
public:
    Fingerprint& add(std::string_view s) noexcept {
        add(static_cast<std::uint64_t>(s.size()));
        for (const char c : s) byte(static_cast<unsigned char>(c));
        return *this;
    }
    Fingerprint& add(std::uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) byte(static_cast<unsigned char>(v >> (8 * i)));
        return *this;
    }
    std::string hex() const {
        static constexpr char d[] = "0123456789abcdef";
        std::string s(16, '0');
        for (int i = 0; i < 16; ++i) s[static_cast<std::size_t>(i)] = d[(h_ >> (60 - 4 * i)) & 0xF];
        return s;
    }

private:
    void byte(unsigned char c) noexcept { h_ = (h_ ^ c) * 0x100000001B3ull; }
    std::uint64_t h_ = 0xCBF29CE484222325ull;
};

// Identifies everything about a model that can change which strategy wins (never its file path)
inline std::string workload_fingerprint(const ModelWorkload& w) {
    Fingerprint f;
    f.add(w.architecture).add(w.kv_dtype);
    // Context capacity only matters in size (does the KV cache fit?), not to the token
    for (const std::size_t v : {w.layers, w.hidden, w.heads, w.kv_heads, w.head_dim, w.vocab, length_bucket(w.max_seq_len),
                                w.kv_bytes_per_token, w.sliding_window})
        f.add(static_cast<std::uint64_t>(v));
    f.add(static_cast<std::uint64_t>((w.tied_embeddings ? 1u : 0u) | (w.multimodal ? 2u : 0u)));
    for (const auto window : w.attention_windows) f.add(static_cast<std::uint64_t>(window));
    for (const OperatorShape& o : w.ops) {
        f.add(static_cast<std::uint64_t>(o.fmt));
        for (const std::size_t v : {o.N, o.K, o.row_bytes, o.stream_row_bytes, o.per_forward})
            f.add(static_cast<std::uint64_t>(v));
        f.add(static_cast<std::uint64_t>(o.last_token_only ? 1 : 0));
    }
    return f.hex();
}

// <hardware>-<model>-<class>-p<prompt bucket>-b<batch bucket>-m<device mask>: a valid StrategyStore key
inline std::string strategy_key(std::string_view hardware_fp, std::string_view model_fp, WorkloadClass cls,
                                std::size_t prompt_tokens, std::size_t batch, std::uint8_t device_mask) {
    std::string k(hardware_fp);
    k += '-';
    k += model_fp;
    k += '-';
    k += workload_class_name(cls);
    k += "-p" + std::to_string(length_bucket(prompt_tokens));
    k += "-b" + std::to_string(length_bucket(batch));
    k += "-m" + std::to_string(static_cast<unsigned>(device_mask));
    return k;
}

} // namespace drex::strategy
