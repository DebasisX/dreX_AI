#pragma once
// Two-layer Llama GGUF files with random K-quant weights, small enough to write in every test run

#include "drex/loader/gguf.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace drex_test::tiny {

using drex::GgmlType;
namespace fs = std::filesystem;

inline constexpr std::uint32_t kHidden = 256, kFfn = 512, kLayers = 2, kHeads = 4, kKvHeads = 2, kVocab = 320;

struct Tensor { std::string name; std::vector<std::uint64_t> ne; GgmlType type; std::vector<std::uint8_t> data; };

// Random super-blocks of 256 columns with small, finite scales
inline std::vector<std::uint8_t> k_quant(GgmlType type, std::size_t rows, std::size_t cols, std::mt19937& rng) {
    const bool six = type == GgmlType::Q6_K;
    const std::size_t block = six ? 210 : 144;
    std::vector<std::uint8_t> out(rows * cols / 256 * block);
    for (auto& b : out) b = static_cast<std::uint8_t>(rng());
    const std::uint16_t d = 0x0A00, dmin = 0x1000; // about 1.8e-4 and 4.9e-4
    for (std::size_t p = 0; p < out.size(); p += block) {
        if (six) {
            for (std::size_t i = 0; i < 16; ++i) out[p + 192 + i] = static_cast<std::uint8_t>(16 + rng() % 48);
            std::memcpy(out.data() + p + 208, &d, 2);
        } else {
            std::memcpy(out.data() + p, &d, 2);
            std::memcpy(out.data() + p + 2, &dmin, 2);
        }
    }
    return out;
}

// Blocks of 32 columns: scale, smallest value, 4-bit steps
inline std::vector<std::uint8_t> q4_1(std::size_t rows, std::size_t cols, std::mt19937& rng) {
    std::vector<std::uint8_t> out(rows * cols / 32 * 20);
    for (auto& b : out) b = static_cast<std::uint8_t>(rng());
    const std::uint16_t d = 0x1C00, lowest = 0xABC0; // about 0.004 and -0.03
    for (std::size_t p = 0; p < out.size(); p += 20) { std::memcpy(out.data() + p, &d, 2); std::memcpy(out.data() + p + 2, &lowest, 2); }
    return out;
}

// `rare`: one matrix is Q4_1, as in the Q4_0 files of llama.cpp
inline void write_model(const fs::path& path, bool tied, unsigned seed, bool rare = false) {
    std::mt19937 rng(seed);
    std::vector<Tensor> tensors;
    const auto ones = [&](const std::string& name) {
        const std::vector<float> v(kHidden, 1.0f);
        std::vector<std::uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        tensors.push_back({name, {kHidden}, GgmlType::F32, b});
    };
    const auto matrix = [&](const std::string& name, GgmlType type, std::uint64_t cols, std::uint64_t rows) {
        tensors.push_back({name, {cols, rows}, type, k_quant(type, rows, cols, rng)});
    };
    const std::uint64_t kv = kHidden / kHeads * kKvHeads;
    matrix("token_embd.weight", GgmlType::Q4_K, kHidden, kVocab);
    ones("output_norm.weight");
    if (!tied) matrix("output.weight", GgmlType::Q6_K, kHidden, kVocab);
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        ones(b + "attn_norm.weight");
        ones(b + "ffn_norm.weight");
        matrix(b + "attn_q.weight", GgmlType::Q4_K, kHidden, kHidden);
        matrix(b + "attn_k.weight", GgmlType::Q4_K, kHidden, kv);
        matrix(b + "attn_v.weight", GgmlType::Q4_K, kHidden, kv);
        matrix(b + "attn_output.weight", GgmlType::Q4_K, kHidden, kHidden);
        matrix(b + "ffn_gate.weight", GgmlType::Q4_K, kHidden, kFfn);
        matrix(b + "ffn_up.weight", GgmlType::Q4_K, kHidden, kFfn);
        if (rare && l == 0) tensors.push_back({b + "ffn_down.weight", {kFfn, kHidden}, GgmlType::Q4_1, q4_1(kHidden, kFfn, rng)});
        else matrix(b + "ffn_down.weight", GgmlType::Q6_K, kFfn, kHidden);
    }

    std::ofstream f(path, std::ios::binary);
    const auto raw = [&](const auto& v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    const auto text = [&](const std::string& s) { raw(static_cast<std::uint64_t>(s.size())); f.write(s.data(), static_cast<std::streamsize>(s.size())); };
    const auto u32 = [&](const std::string& k, std::uint32_t v) { text(k); raw(std::uint32_t{4}); raw(v); };
    const auto f32 = [&](const std::string& k, float v) { text(k); raw(std::uint32_t{6}); raw(v); };
    f.write("GGUF", 4);
    raw(std::uint32_t{3});
    raw(static_cast<std::uint64_t>(tensors.size()));
    raw(std::uint64_t{13});
    text("general.architecture"); raw(std::uint32_t{8}); text("llama");
    u32("llama.embedding_length", kHidden);
    u32("llama.feed_forward_length", kFfn);
    u32("llama.block_count", kLayers);
    u32("llama.attention.head_count", kHeads);
    u32("llama.attention.head_count_kv", kKvHeads);
    u32("llama.context_length", 256);
    f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
    f32("llama.rope.freq_base", 10000.0f);
    // One readable token per id: "<17>"
    text("tokenizer.ggml.model"); raw(std::uint32_t{8}); text("gpt2");
    text("tokenizer.ggml.pre"); raw(std::uint32_t{8}); text("llama-bpe");
    text("tokenizer.ggml.tokens"); raw(std::uint32_t{9}); raw(std::uint32_t{8}); raw(std::uint64_t{kVocab});
    for (std::uint32_t i = 0; i < kVocab; ++i) text("<" + std::to_string(i) + ">");
    text("tokenizer.ggml.merges"); raw(std::uint32_t{9}); raw(std::uint32_t{8}); raw(std::uint64_t{0});
    std::uint64_t offset = 0;
    for (const Tensor& t : tensors) {
        text(t.name);
        raw(static_cast<std::uint32_t>(t.ne.size()));
        for (const std::uint64_t d : t.ne) raw(d);
        raw(static_cast<std::uint32_t>(t.type));
        raw(offset);
        offset = (offset + t.data.size() + 31) & ~std::uint64_t{31};
    }
    const auto pad = [&](std::size_t n) { for (; n % 32 != 0; ++n) f.put('\0'); };
    pad(static_cast<std::size_t>(f.tellp()));
    for (const Tensor& t : tensors) { f.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size())); pad(t.data.size()); }
}

struct Files {
    fs::path dir = fs::temp_directory_path() / ("drex_weight_prep_" + std::to_string(std::random_device{}()));
    fs::path untied = dir / "untied.gguf", tied = dir / "tied.gguf", draft = dir / "draft.gguf", rare = dir / "rare.gguf";
    Files() { fs::create_directories(dir); write_model(untied, false, 1); write_model(tied, true, 2); write_model(draft, true, 3); write_model(rare, false, 4, true); }
    ~Files() { std::error_code ec; fs::remove_all(dir, ec); }
};

} // namespace drex_test::tiny
