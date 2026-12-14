#pragma once

#include "drex/loader/gguf.hpp"
#include "drex/loader/json_lite.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace drex {

class BpeTokenizer {
public:
    static constexpr std::size_t kInvalidToken = std::numeric_limits<std::size_t>::max();

    enum class ChatTemplateKind { ChatML, Llama3, Phi, Gemma, Mistral, Plain };

    struct ChatMessage {
        std::string role;
        std::string content;
    };

    BpeTokenizer() { init_byte_tables(); }

    bool is_loaded() const noexcept { return !id_to_token_.empty(); }
    bool is_sentencepiece() const noexcept { return is_sentencepiece_; }
    std::size_t vocab_size() const noexcept { return id_to_token_.size(); }
    std::size_t eos_id() const noexcept { return eos_id_; }
    std::size_t bos_id() const noexcept { return bos_id_; }
    std::size_t im_end_id() const noexcept { return im_end_id_; }
    std::size_t im_start_id() const noexcept { return im_start_id_; }

    bool is_stop_token(std::size_t id) const noexcept {
        if (id == kInvalidToken) return false;
        return id == eos_id_ || id == im_end_id_ || id == eot_id_ || stop_ids_.contains(id);
    }

    ChatTemplateKind detect_chat_template() const noexcept {
        if (token_to_id_.contains("<|start_of_header_id|>") && token_to_id_.contains("<|eot_id|>")) {
            return ChatTemplateKind::Llama3;
        }
        if (token_to_id_.contains("<|user|>") && token_to_id_.contains("<|end|>")) {
            return ChatTemplateKind::Phi;
        }
        if (token_to_id_.contains("<start_of_turn>") && token_to_id_.contains("<end_of_turn>")) {
            return ChatTemplateKind::Gemma;
        }
        if (token_to_id_.contains("[INST]") && token_to_id_.contains("[/INST]") &&
            !token_to_id_.contains("<|im_start|>")) {
            return ChatTemplateKind::Mistral;
        }
        if (token_to_id_.contains("<|im_start|>")) {
            return ChatTemplateKind::ChatML;
        }
        return ChatTemplateKind::Plain;
    }

    const char* chat_template_name() const noexcept {
        switch (detect_chat_template()) {
            case ChatTemplateKind::Llama3:  return "llama3";
            case ChatTemplateKind::Phi:     return "phi";
            case ChatTemplateKind::Gemma:   return "gemma";
            case ChatTemplateKind::Mistral: return "mistral";
            case ChatTemplateKind::ChatML:  return "chatml";
            default:                        return "plain";
        }
    }

    std::string format_messages(const std::vector<ChatMessage>& msgs,
                                std::string_view system_prompt = "") const {
        std::string eff_sys(system_prompt);
        for (const auto& m : msgs) {
            if (m.role == "system" && !m.content.empty()) {
                eff_sys = m.content;
                break;
            }
        }
        const ChatTemplateKind kind = detect_chat_template();
        std::ostringstream ss;
        switch (kind) {
            case ChatTemplateKind::Llama3: {
                if (token_to_id_.contains("<|begin_of_text|>")) ss << "<|begin_of_text|>";
                if (!eff_sys.empty()) {
                    ss << "<|start_of_header_id|>system<|end_of_header_id|>\n\n" << eff_sys << "<|eot_id|>";
                }
                for (const auto& m : msgs) {
                    if (m.role == "system") continue;
                    std::string r = m.role.empty() ? "user" : m.role;
                    ss << "<|start_of_header_id|>" << r << "<|end_of_header_id|>\n\n" << m.content << "<|eot_id|>";
                }
                ss << "<|start_of_header_id|>assistant<|end_of_header_id|>\n\n";
                break;
            }
            case ChatTemplateKind::Phi: {
                if (!eff_sys.empty()) ss << "<|system|>" << eff_sys << "<|end|>";
                for (const auto& m : msgs) {
                    if (m.role == "system") continue;
                    const char* tag = (m.role == "assistant") ? "<|assistant|>" : "<|user|>";
                    ss << tag << m.content << "<|end|>";
                }
                ss << "<|assistant|>";
                break;
            }
            case ChatTemplateKind::Gemma: {
                if (token_to_id_.contains("<bos>")) ss << "<bos>";
                bool sys_pending = !eff_sys.empty();
                for (const auto& m : msgs) {
                    if (m.role == "system") continue;
                    const char* tag = (m.role == "assistant" || m.role == "model") ? "model" : "user";
                    ss << "<start_of_turn>" << tag << "\n";
                    if (sys_pending && std::string_view(tag) == "user") {
                        ss << eff_sys << "\n\n";
                        sys_pending = false;
                    }
                    ss << m.content << "<end_of_turn>\n";
                }
                ss << "<start_of_turn>model\n";
                break;
            }
            case ChatTemplateKind::Mistral: {
                if (token_to_id_.contains("<s>")) ss << "<s>";
                bool sys_pending = !eff_sys.empty();
                const bool has_eos_str = token_to_id_.contains("</s>");
                for (const auto& m : msgs) {
                    if (m.role == "system") continue;
                    if (m.role == "assistant") {
                        ss << m.content;
                        if (has_eos_str) ss << "</s>";
                    } else {
                        ss << "[INST] ";
                        if (sys_pending) { ss << eff_sys << "\n\n"; sys_pending = false; }
                        ss << m.content << " [/INST]";
                    }
                }
                break;
            }
            case ChatTemplateKind::ChatML: {
                if (!eff_sys.empty()) {
                    ss << "<|im_start|>system\n" << eff_sys << "<|im_end|>\n";
                }
                for (const auto& m : msgs) {
                    if (m.role == "system") continue;
                    std::string r = m.role.empty() ? "user" : m.role;
                    ss << "<|im_start|>" << r << "\n" << m.content << "<|im_end|>\n";
                }
                ss << "<|im_start|>assistant\n";
                break;
            }
            case ChatTemplateKind::Plain:
            default: {
                if (!eff_sys.empty()) ss << eff_sys << "\n\n";
                for (const auto& m : msgs) {
                    if (m.role == "system") continue;
                    ss << ((m.role == "assistant") ? "Assistant: " : "User: ") << m.content << "\n";
                }
                ss << "Assistant:";
                break;
            }
        }
        return ss.str();
    }

    std::string format_chat(std::string_view user_prompt, std::string_view system_prompt = "") const {
        std::vector<ChatMessage> msgs;
        msgs.push_back(ChatMessage{"user", std::string(user_prompt)});
        return format_messages(msgs, system_prompt);
    }

    bool load_from_gguf(const drex::GgufArchive& arch) {
        reset();
        if (!arch.has_str_array("tokenizer.ggml.tokens")) return false;
        const auto& tokens = arch.get_str_array("tokenizer.ggml.tokens");
        if (tokens.empty()) return false;

        if (arch.get_str("tokenizer.ggml.model") == "llama") {
            is_sentencepiece_ = true;
        }

        id_to_token_ = tokens;
        token_to_id_.reserve(tokens.size() * 2);
        const auto& tok_types = arch.get_i32_array("tokenizer.ggml.token_type");
        const bool has_tok_types = (tok_types.size() == tokens.size());
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            token_to_id_[tokens[i]] = i;
            if (has_tok_types && tok_types[i] == 3) {
                register_special(tokens[i], i);
            } else {
                register_if_special(tokens[i], i);
            }
        }

        const std::string pre = arch.get_str("tokenizer.ggml.pre");
        if (pre == "llama-bpe" || pre == "llama3" || pre == "llama-v3" ||
            pre == "deepseek-llm" || pre == "deepseek3" || pre == "gpt-4o" ||
            pre == "o200k" || pre == "phi4") {
            digit_group_max_ = 3;
        }

        bool has_explicit_eos = arch.has_u64("tokenizer.ggml.eos_token_id");
        if (has_explicit_eos) {
            eos_id_ = arch.get_u64("tokenizer.ggml.eos_token_id", eos_id_);
        }
        if (arch.has_u64("tokenizer.ggml.bos_token_id")) {
            bos_id_ = arch.get_u64("tokenizer.ggml.bos_token_id", bos_id_);
        }

        if (arch.has_str_array("tokenizer.ggml.merges")) {
            const auto& merges = arch.get_str_array("tokenizer.ggml.merges");
            merges_.reserve(merges.size() * 2);
            for (std::size_t r = 0; r < merges.size(); ++r) {
                const std::string& m = merges[r];
                auto sp = m.find(' ');
                if (sp != std::string::npos) {
                    merges_[m] = r;
                }
            }
        }
        finalize_specials(has_explicit_eos);
        return true;
    }

    bool load_from_tokenizer_json(const std::filesystem::path& json_path) {
        reset();
        std::ifstream f(json_path, std::ios::binary);
        if (!f) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        auto parsed = drex::json::Parser(ss.str()).parse();
        if (!parsed || !parsed->is_object()) return false;

        const auto* model = parsed->get("model");
        if (!model || !model->is_object()) return false;

        const auto* vocab = model->get("vocab");
        if (!vocab || !vocab->is_object()) return false;

        std::size_t max_id = 0;
        bool has_entries = false;
        for (const auto& [k, v] : vocab->as_object()) {
            max_id = std::max(max_id, v.as_size());
            has_entries = true;
        }
        if (const auto* added = parsed->get("added_tokens"); added && added->is_array()) {
            for (const auto& item : added->as_array()) {
                if (auto* id_v = item.get("id")) {
                    max_id = std::max(max_id, id_v->as_size());
                    has_entries = true;
                }
            }
        }
        if (!has_entries) return false;
        id_to_token_.resize(max_id + 1);
        token_to_id_.reserve((max_id + 1) * 2);

        for (const auto& [k, v] : vocab->as_object()) {
            std::size_t id = v.as_size();
            if (id < id_to_token_.size()) {
                id_to_token_[id] = k;
                token_to_id_[k] = id;
                register_if_special(k, id);
            }
        }
        if (const auto* added = parsed->get("added_tokens"); added && added->is_array()) {
            for (const auto& item : added->as_array()) {
                const auto* id_v = item.get("id");
                const auto* content_v = item.get("content");
                if (!id_v || !content_v) continue;
                std::size_t id = id_v->as_size();
                std::string tok = content_v->as_string_or("");
                if (id < id_to_token_.size() && !tok.empty()) {
                    id_to_token_[id] = tok;
                    token_to_id_[tok] = id;
                    register_special(tok, id);
                }
            }
        }

        if (const auto* merges = model->get("merges"); merges && merges->is_array()) {
            const auto& arr = merges->as_array();
            merges_.reserve(arr.size() * 2);
            for (std::size_t r = 0; r < arr.size(); ++r) {
                if (arr[r].is_string()) {
                    merges_[arr[r].as_string()] = r;
                } else if (arr[r].is_array() && arr[r].as_array().size() == 2) {
                    const auto& pair = arr[r].as_array();
                    if (pair[0].is_string() && pair[1].is_string()) {
                        merges_[pair[0].as_string() + " " + pair[1].as_string()] = r;
                    }
                }
            }
        }
        finalize_specials(false);
        return !id_to_token_.empty();
    }

    std::vector<std::size_t> encode(std::string_view text) const {
        std::vector<std::size_t> out;
        if (text.empty() || id_to_token_.empty()) return out;

        std::size_t pos = 0;
        while (pos < text.size()) {
            // Check for special token match at current offset
            std::size_t matched_len = 0;
            std::size_t matched_id  = 0;
            if (special_first_char_[static_cast<unsigned char>(text[pos])]) {
                for (const auto& [sp_str, sp_id] : special_tokens_) {
                    if (sp_str.size() > matched_len &&
                        pos + sp_str.size() <= text.size() &&
                        text.substr(pos, sp_str.size()) == sp_str) {
                        matched_len = sp_str.size();
                        matched_id  = sp_id;
                    }
                }
            }
            if (matched_len > 0) {
                out.push_back(matched_id);
                pos += matched_len;
                continue;
            }

            // Find next byte that could start a special token
            std::size_t next_sp = text.size();
            if (!special_tokens_.empty()) {
                for (std::size_t scan = pos + 1; scan < text.size(); ++scan) {
                    if (special_first_char_[static_cast<unsigned char>(text[scan])]) {
                        bool hit = false;
                        for (const auto& [sp_str, _] : special_tokens_) {
                            if (scan + sp_str.size() <= text.size() &&
                                text.substr(scan, sp_str.size()) == sp_str) {
                                hit = true;
                                break;
                            }
                        }
                        if (hit) {
                            next_sp = scan;
                            break;
                        }
                    }
                }
            }

            if (is_sentencepiece_) {
                encode_sentencepiece_chunk(text.substr(pos, next_sp - pos), pos == 0, out);
            } else {
                encode_plain_chunk(text.substr(pos, next_sp - pos), out);
            }
            pos = next_sp;
        }
        return out;
    }

    std::string decode_token_raw(std::size_t id) const {
        if (id >= id_to_token_.size()) return "";
        const std::string& tok = id_to_token_[id];
        if (special_id_set_.count(id) > 0) return "";
        if (is_sentencepiece_) {
            return sentencepiece_token_to_bytes(tok);
        }
        return gpt2_token_to_bytes(tok);
    }

    // Streaming UTF-8 decoder: buffers partial multi-byte UTF-8 sequences across tokens.
    struct StreamDecoder {
        std::string pending;

        std::string push(const BpeTokenizer& tok, std::size_t id) {
            std::string raw = tok.decode_token_raw(id);
            if (raw.empty()) return "";
            pending.append(raw);
            return drain_valid_utf8();
        }

        std::string flush() {
            std::string out = std::move(pending);
            pending.clear();
            return out;
        }

    private:
        std::string drain_valid_utf8() {
            std::size_t valid_end = 0;
            std::size_t i = 0;
            while (i < pending.size()) {
                unsigned char c = static_cast<unsigned char>(pending[i]);
                std::size_t need = 1;
                if (c < 0x80) need = 1;
                else if ((c & 0xE0) == 0xC0) need = 2;
                else if ((c & 0xF0) == 0xE0) need = 3;
                else if ((c & 0xF8) == 0xF0) need = 4;
                else {
                    // Invalid leading byte: emit replacement or skip byte
                    ++i;
                    valid_end = i;
                    continue;
                }
                if (i + need > pending.size()) break; // wait for next token
                i += need;
                valid_end = i;
            }
            if (valid_end == 0) return "";
            std::string out = pending.substr(0, valid_end);
            pending.erase(0, valid_end);
            return out;
        }
    };

private:
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, std::size_t> token_to_id_;
    std::unordered_map<std::string, std::size_t> merges_;
    std::vector<std::pair<std::string, std::size_t>> special_tokens_;
    std::array<bool, 256> special_first_char_{};
    std::unordered_map<std::size_t, bool> special_id_set_;
    std::array<std::string, 256> byte_to_gpt2_;
    std::unordered_map<std::uint32_t, std::uint8_t> gpt2_cp_to_byte_;

    std::size_t eos_id_          = kInvalidToken;
    std::size_t im_end_id_       = kInvalidToken;
    std::size_t im_start_id_     = kInvalidToken;
    std::size_t bos_id_          = kInvalidToken;
    std::size_t eot_id_          = kInvalidToken;
    std::unordered_set<std::size_t> stop_ids_;
    std::size_t max_tok_bytes_   = 32;
    std::size_t digit_group_max_ = 1;
    bool        is_sentencepiece_ = false;

    static std::string cp_to_utf8(std::uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void init_byte_tables() {
        std::uint32_t n = 0;
        for (std::uint32_t b = 0; b < 256; ++b) {
            bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            std::uint32_t cp = direct ? b : (256u + n++);
            byte_to_gpt2_[b] = cp_to_utf8(cp);
            gpt2_cp_to_byte_[cp] = static_cast<std::uint8_t>(b);
        }
    }

    void reset() {
        id_to_token_.clear();
        token_to_id_.clear();
        merges_.clear();
        special_tokens_.clear();
        special_first_char_.fill(false);
        special_id_set_.clear();
        eos_id_          = kInvalidToken;
        im_end_id_       = kInvalidToken;
        im_start_id_     = kInvalidToken;
        bos_id_          = kInvalidToken;
        eot_id_          = kInvalidToken;
        stop_ids_.clear();
        max_tok_bytes_   = 32;
        digit_group_max_ = 1;
        is_sentencepiece_ = false;
    }

    void register_special(const std::string& tok, std::size_t id) {
        if (!tok.empty() && special_id_set_.count(id) == 0) {
            special_tokens_.emplace_back(tok, id);
            special_id_set_[id] = true;
        }
    }

    void register_if_special(const std::string& tok, std::size_t id) {
        if (tok.size() >= 5 && tok.starts_with("<|") && tok.ends_with("|>")) {
            register_special(tok, id);
        } else if (tok == "<tool_call>" || tok == "</tool_call>" ||
                   tok == "<think>" || tok == "</think>" ||
                   tok == "<s>" || tok == "</s>" ||
                   tok == "<bos>" || tok == "<eos>" ||
                   tok == "<start_of_turn>" || tok == "<end_of_turn>" ||
                   tok == "[INST]" || tok == "[/INST]") {
            register_special(tok, id);
        }
    }

    void finalize_specials(bool preserve_eos = false) {
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        special_first_char_.fill(false);
        for (const auto& [sp, _] : special_tokens_) {
            if (!sp.empty()) special_first_char_[static_cast<unsigned char>(sp[0])] = true;
        }

        // Auto-detect SentencePiece vocabularies (▁ / <0x0A>) when not GPT-2 byte-BPE (Ġ)
        if (!is_sentencepiece_) {
            bool has_sp = token_to_id_.contains("<0x0A>");
            bool has_gpt2 = false;
            for (const auto& t : id_to_token_) {
                if (t.find("\xe2\x96\x81") != std::string::npos) has_sp = true;
                if (t.find("\xc4\xa0") != std::string::npos)     has_gpt2 = true;
                if (has_gpt2) break;
            }
            if (has_sp && !has_gpt2) {
                is_sentencepiece_ = true;
            }
        }
        max_tok_bytes_ = 1;
        for (const auto& t : id_to_token_) {
            if (t.size() > max_tok_bytes_) max_tok_bytes_ = t.size();
        }
        max_tok_bytes_ = std::min<std::size_t>(max_tok_bytes_, 64);

        if (auto it = token_to_id_.find("<|im_end|>"); it != token_to_id_.end()) {
            im_end_id_ = it->second;
            if (!preserve_eos) eos_id_ = it->second;
        } else if (auto it2 = token_to_id_.find("<|endoftext|>"); it2 != token_to_id_.end()) {
            if (!preserve_eos) eos_id_ = it2->second;
            im_end_id_ = it2->second;
        } else if (auto it3 = token_to_id_.find("</s>"); it3 != token_to_id_.end()) {
            if (!preserve_eos) eos_id_ = it3->second;
        } else if (auto it4 = token_to_id_.find("<eos>"); it4 != token_to_id_.end()) {
            if (!preserve_eos) eos_id_ = it4->second;
        }
        if (auto it = token_to_id_.find("<|im_start|>"); it != token_to_id_.end()) {
            im_start_id_ = it->second;
        }
        for (const char* eot_tok : {"<|eot_id|>", "<end_of_turn>", "<|end|>"}) {
            if (auto it = token_to_id_.find(eot_tok); it != token_to_id_.end()) {
                eot_id_ = it->second;
                break;
            }
        }
        if (eos_id_ != kInvalidToken) stop_ids_.insert(eos_id_);
        for (const char* st : {"<|im_end|>", "<|eot_id|>", "<|end|>", "<end_of_turn>",
                               "<|end_of_text|>", "<|endoftext|>", "<eos>", "</s>"}) {
            if (auto it = token_to_id_.find(st); it != token_to_id_.end()) {
                stop_ids_.insert(it->second);
            }
        }
        if (digit_group_max_ == 1 && !is_sentencepiece_ &&
            (merges_.contains("1 2") || merges_.contains("1 0"))) {
            digit_group_max_ = 3;
        }
    }

    static std::string sentencepiece_token_to_bytes(std::string_view tok) {
        if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
            auto hex_val = [](char ch) -> int {
                if (ch >= '0' && ch <= '9') return ch - '0';
                if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
                if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
                return -1;
            };
            int hi = hex_val(tok[3]);
            int lo = hex_val(tok[4]);
            if (hi >= 0 && lo >= 0) {
                return std::string(1, static_cast<char>((hi << 4) | lo));
            }
        }
        std::string out;
        out.reserve(tok.size());
        for (std::size_t i = 0; i < tok.size();) {
            if (i + 2 < tok.size() &&
                static_cast<unsigned char>(tok[i]) == 0xE2 &&
                static_cast<unsigned char>(tok[i + 1]) == 0x96 &&
                static_cast<unsigned char>(tok[i + 2]) == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(tok[i]);
                ++i;
            }
        }
        return out;
    }

    std::string gpt2_token_to_bytes(std::string_view tok) const {
        std::string out;
        out.reserve(tok.size());
        std::size_t i = 0;
        while (i < tok.size()) {
            unsigned char c = static_cast<unsigned char>(tok[i]);
            std::uint32_t cp = 0;
            std::size_t adv = 1;
            if (c < 0x80) {
                cp = c;
            } else if ((c & 0xE0) == 0xC0 && i + 1 < tok.size()) {
                cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(tok[i + 1]) & 0x3F);
                adv = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < tok.size()) {
                cp = ((c & 0x0F) << 12) |
                     ((static_cast<unsigned char>(tok[i + 1]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(tok[i + 2]) & 0x3F);
                adv = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < tok.size()) {
                cp = ((c & 0x07) << 18) |
                     ((static_cast<unsigned char>(tok[i + 1]) & 0x3F) << 12) |
                     ((static_cast<unsigned char>(tok[i + 2]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(tok[i + 3]) & 0x3F);
                adv = 4;
            } else {
                out.push_back(static_cast<char>(c));
                ++i;
                continue;
            }
            auto it = gpt2_cp_to_byte_.find(cp);
            if (it != gpt2_cp_to_byte_.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out.append(tok.substr(i, adv));
            }
            i += adv;
        }
        return out;
    }

    static bool is_ascii_letter(unsigned char c) noexcept {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    }

    static bool is_ascii_digit(unsigned char c) noexcept {
        return c >= '0' && c <= '9';
    }

    static bool is_ws(unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }

    static bool is_letter_or_utf8(unsigned char c) noexcept {
        return is_ascii_letter(c) || c >= 0x80;
    }

    static bool is_punct_or_sym(unsigned char c) noexcept {
        return !is_ws(c) && !is_ascii_letter(c) && !is_ascii_digit(c) && c < 0x80;
    }

    static std::size_t match_contraction(std::string_view s, std::size_t i) noexcept {
        if (i + 1 >= s.size() || s[i] != '\'') return 0;
        char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i + 1])));
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (i + 2 < s.size()) {
            char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i + 2])));
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                return 3;
            }
        }
        return 0;
    }

    // Qwen2 regex-equivalent pre-tokenizer:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    void encode_plain_chunk(std::string_view s, std::vector<std::size_t>& out) const {
        std::size_t i = 0;
        const std::size_t n = s.size();
        while (i < n) {
            // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
            if (std::size_t clen = match_contraction(s, i); clen > 0) {
                bpe_encode_piece(s.substr(i, clen), out);
                i += clen;
                continue;
            }

            unsigned char c = static_cast<unsigned char>(s[i]);

            // 2a. \p{L}+
            if (is_letter_or_utf8(c)) {
                std::size_t j = i + 1;
                while (j < n && is_letter_or_utf8(static_cast<unsigned char>(s[j]))) ++j;
                bpe_encode_piece(s.substr(i, j - i), out);
                i = j;
                continue;
            }

            // 2b. [^\r\n\p{L}\p{N}]\p{L}+
            if (c != '\r' && c != '\n' && !is_ascii_digit(c) &&
                i + 1 < n && is_letter_or_utf8(static_cast<unsigned char>(s[i + 1]))) {
                std::size_t j = i + 2;
                while (j < n && is_letter_or_utf8(static_cast<unsigned char>(s[j]))) ++j;
                bpe_encode_piece(s.substr(i, j - i), out);
                i = j;
                continue;
            }

            // 3. \p{N}{1,digit_group_max_} (1 digit for Qwen2/GPT2, up to 3 digits for Llama 3 / GPT-4o / Phi-4)
            if (is_ascii_digit(c)) {
                std::size_t j = i + 1;
                while (j < n && (j - i) < digit_group_max_ &&
                       is_ascii_digit(static_cast<unsigned char>(s[j]))) {
                    ++j;
                }
                bpe_encode_piece(s.substr(i, j - i), out);
                i = j;
                continue;
            }

            // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
            if (is_punct_or_sym(c) ||
                (c == ' ' && i + 1 < n && is_punct_or_sym(static_cast<unsigned char>(s[i + 1])))) {
                std::size_t j = (c == ' ') ? (i + 2) : (i + 1);
                while (j < n && is_punct_or_sym(static_cast<unsigned char>(s[j]))) ++j;
                while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
                bpe_encode_piece(s.substr(i, j - i), out);
                i = j;
                continue;
            }

            // 5. \s*[\r\n]+
            {
                std::size_t j = i;
                std::size_t last_nl = std::string_view::npos;
                while (j < n && is_ws(static_cast<unsigned char>(s[j]))) {
                    if (s[j] == '\r' || s[j] == '\n') last_nl = j;
                    ++j;
                }
                if (last_nl != std::string_view::npos) {
                    bpe_encode_piece(s.substr(i, last_nl + 1 - i), out);
                    i = last_nl + 1;
                    continue;
                }
            }

            // 6. \s+(?!\S)|\s+
            if (is_ws(c)) {
                std::size_t j = i + 1;
                while (j < n && is_ws(static_cast<unsigned char>(s[j]))) ++j;
                if (j < n && (j - i) > 1) {
                    --j; // leave single space for next token
                }
                bpe_encode_piece(s.substr(i, j - i), out);
                i = j;
                continue;
            }

            // Fallback single byte
            bpe_encode_piece(s.substr(i, 1), out);
            ++i;
        }
    }

    void run_bpe_merges(std::vector<std::string>& word) const {
        if (merges_.empty() || word.size() <= 1) return;
        std::string key;
        while (word.size() > 1) {
            std::size_t best_rank = std::numeric_limits<std::size_t>::max();
            std::size_t best_idx  = std::numeric_limits<std::size_t>::max();

            for (std::size_t idx = 0; idx + 1 < word.size(); ++idx) {
                key.clear();
                key.reserve(word[idx].size() + 1 + word[idx + 1].size());
                key.append(word[idx]);
                key.push_back(' ');
                key.append(word[idx + 1]);
                auto it = merges_.find(key);
                if (it != merges_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx  = idx;
                }
            }
            if (best_idx == std::numeric_limits<std::size_t>::max()) break;

            word[best_idx].append(word[best_idx + 1]);
            word.erase(word.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
        }
    }

    void emit_sp_byte_fallback(unsigned char b, std::vector<std::size_t>& out) const {
        static constexpr char kHex[] = "0123456789ABCDEF";
        char hex_tok[7] = {'<', '0', 'x', kHex[(b >> 4) & 0xF], kHex[b & 0xF], '>', '\0'};
        if (auto it = token_to_id_.find(std::string(hex_tok, 6)); it != token_to_id_.end()) {
            out.push_back(it->second);
        }
    }

    void encode_sentencepiece_chunk(std::string_view chunk, bool at_start, std::vector<std::size_t>& out) const {
        if (chunk.empty()) return;
        std::string norm;
        norm.reserve(chunk.size() * 2 + 3);
        if (at_start && chunk[0] != ' ') {
            norm.append("\xe2\x96\x81");
        }
        for (char c : chunk) {
            if (c == ' ') {
                norm.append("\xe2\x96\x81");
            } else {
                norm.push_back(c);
            }
        }

        if (!merges_.empty()) {
            std::vector<std::string> word;
            for (std::size_t i = 0; i < norm.size();) {
                unsigned char c = static_cast<unsigned char>(norm[i]);
                std::size_t len = 1;
                if ((c & 0xE0) == 0xC0) len = 2;
                else if ((c & 0xF0) == 0xE0) len = 3;
                else if ((c & 0xF8) == 0xF0) len = 4;
                len = std::min(len, norm.size() - i);
                word.emplace_back(norm.substr(i, len));
                i += len;
            }
            run_bpe_merges(word);
            for (const auto& sym : word) {
                if (auto it = token_to_id_.find(sym); it != token_to_id_.end()) {
                    out.push_back(it->second);
                } else {
                    for (unsigned char b : sym) emit_sp_byte_fallback(b, out);
                }
            }
            return;
        }

        // Greedy longest-prefix match when SentencePiece vocab has no merge list (standard GGUF SP)
        for (std::size_t i = 0; i < norm.size();) {
            std::size_t max_len = std::min(max_tok_bytes_, norm.size() - i);
            bool matched = false;
            for (std::size_t len = max_len; len >= 1; --len) {
                if (auto it = token_to_id_.find(norm.substr(i, len)); it != token_to_id_.end()) {
                    out.push_back(it->second);
                    i += len;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                emit_sp_byte_fallback(static_cast<unsigned char>(norm[i]), out);
                ++i;
            }
        }
    }

    void bpe_encode_piece(std::string_view piece, std::vector<std::size_t>& out) const {
        if (piece.empty()) return;

        std::vector<std::string> word;
        word.reserve(piece.size());
        for (unsigned char b : piece) {
            word.push_back(byte_to_gpt2_[b]);
        }

        run_bpe_merges(word);

        for (const auto& sym : word) {
            auto it = token_to_id_.find(sym);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
            } else {
                // Fallback to individual byte tokens if symbol not directly in vocab
                std::string raw = gpt2_token_to_bytes(sym);
                for (unsigned char b : raw) {
                    auto bit = token_to_id_.find(byte_to_gpt2_[b]);
                    if (bit != token_to_id_.end()) out.push_back(bit->second);
                }
            }
        }
    }
};

} // namespace drex
