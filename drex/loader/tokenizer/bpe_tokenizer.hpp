#pragma once

#include "drex/loader/gguf.hpp"
#include "drex/common/json_lite.hpp"
#include "drex/loader/tokenizer/pretokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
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

    enum class ChatTemplateKind { ChatML, Llama3, Phi, Gemma, Mistral, DeepSeek, Plain };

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
        // DeepSeek-R1 (incl. the Qwen/Llama distills, which drop <|im_start|>) and DeepSeek-V3: full-width bars.
        if (token_to_id_.contains("<｜User｜>") && token_to_id_.contains("<｜Assistant｜>")) {
            return ChatTemplateKind::DeepSeek;
        }
        if (token_to_id_.contains("<|start_header_id|>") && token_to_id_.contains("<|eot_id|>")) {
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
            case ChatTemplateKind::DeepSeek: return "deepseek";
            case ChatTemplateKind::ChatML:  return "chatml";
            default:                        return "plain";
        }
    }

    // Earlier assistant turns go back into the prompt without their reasoning, like the official Qwen3 and
    // DeepSeek-R1 templates (content.split('</think>')[-1].lstrip('\n')). Feeding old reasoning back in
    // bloats the context and makes reasoning models loop.
    static std::string strip_reasoning(std::string_view content) {
        const auto pos = content.rfind("</think>");
        if (pos == std::string_view::npos) return std::string(content);
        std::string_view rest = content.substr(pos + 8);
        while (!rest.empty() && (rest.front() == '\n' || rest.front() == '\r' || rest.front() == ' ')) rest.remove_prefix(1);
        return std::string(rest);
    }

    std::string format_messages(const std::vector<ChatMessage>& in_msgs,
                                std::string_view system_prompt = "") const {
        std::vector<ChatMessage> msgs = in_msgs;
        for (auto& m : msgs) {
            if (m.role == "assistant" || m.role == "model") m.content = strip_reasoning(m.content);
        }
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
                    ss << "<|start_header_id|>system<|end_header_id|>\n\n" << eff_sys << "<|eot_id|>";
                }
                for (const auto& m : msgs) {
                    if (m.role == "system") continue;
                    std::string r = m.role.empty() ? "user" : m.role;
                    ss << "<|start_header_id|>" << r << "<|end_header_id|>\n\n" << m.content << "<|eot_id|>";
                }
                ss << "<|start_header_id|>assistant<|end_header_id|>\n\n";
                break;
            }
            case ChatTemplateKind::Phi: {
                // Phi-3 (SentencePiece vocab) puts a newline after every tag; Phi-4 / Phi-4-mini (o200k BPE) does not.
                const char* nl = is_sentencepiece_ ? "\n" : "";
                if (!eff_sys.empty()) ss << "<|system|>" << nl << eff_sys << "<|end|>" << nl;
                for (const auto& m : msgs) {
                    if (m.role == "system") continue;
                    const char* tag = (m.role == "assistant") ? "<|assistant|>" : "<|user|>";
                    ss << tag << nl << m.content << "<|end|>" << nl;
                }
                ss << "<|assistant|>" << nl;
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
            case ChatTemplateKind::DeepSeek: {
                // tokenizer_config.json chat_template of DeepSeek-R1 / R1-Distill (system text goes right after BOS).
                const std::string bos = "<｜begin▁of▁sentence｜>";
                const std::string eos = "<｜end▁of▁sentence｜>";
                if (token_to_id_.contains(bos)) ss << bos;
                ss << eff_sys;
                for (const auto& m : msgs) {
                    if (m.role == "system") continue;
                    if (m.role == "assistant") {
                        ss << "<｜Assistant｜>" << m.content << eos;
                    } else {
                        ss << "<｜User｜>" << m.content;
                    }
                }
                ss << "<｜Assistant｜>";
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

        pre_name_ = arch.get_str("tokenizer.ggml.pre");
        if (!is_sentencepiece_) {
            pretok_ = unicode::PreTokenizer(unicode::PreTokenizer::patterns_for_pre(pre_name_));
        }
        // HF `ignore_merges`: whole pre-token pieces already in the vocab skip BPE (Llama 3 / Tekken families)
        ignore_merges_ = unicode::PreTokenizer::ignores_merges(pre_name_);
        if (arch.has_f32_array("tokenizer.ggml.scores")) {
            scores_ = arch.get_f32_array("tokenizer.ggml.scores");
        }
        // llama.cpp: SPM vocabs prepend a dummy space unless `tokenizer.ggml.add_space_prefix` says otherwise (Gemma)
        add_space_prefix_ = is_sentencepiece_;
        if (arch.has_u64("tokenizer.ggml.add_space_prefix")) {
            add_space_prefix_ = arch.get_u64("tokenizer.ggml.add_space_prefix", 1) != 0;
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

        if (const auto* im = model->get("ignore_merges")) ignore_merges_ = im->as_bool(false);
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

        // Pre-tokenizer: Split(Regex) entries (possibly inside a Sequence), ByteLevel(use_regex) -> GPT-2 regex
        std::vector<std::string> patterns;
        bool byte_level_regex = false, metaspace_prefix = false;
        auto visit = [&](const json::Value* pt, auto&& self) -> void {
            if (!pt || !pt->is_object()) return;
            const auto* type = pt->get("type");
            const std::string t = (type && type->is_string()) ? type->as_string() : "";
            if (t == "Sequence") {
                if (const auto* arr = pt->get("pretokenizers"); arr && arr->is_array()) {
                    for (const auto& item : arr->as_array()) self(&item, self);
                }
            } else if (t == "Split") {
                if (const auto* pat = pt->get("pattern"); pat && pat->is_object()) {
                    if (const auto* rx = pat->get("Regex"); rx && rx->is_string()) patterns.push_back(rx->as_string());
                }
            } else if (t == "ByteLevel") {
                const auto* ur = pt->get("use_regex");
                byte_level_regex = !ur || ur->as_bool(true);
            } else if (t == "Metaspace") {
                const auto* ps = pt->get("prepend_scheme");
                const auto* ap = pt->get("add_prefix_space");
                metaspace_prefix = (ps && ps->is_string()) ? (ps->as_string() != "never") : (ap ? ap->as_bool(true) : true);
            }
        };
        visit(parsed->get("pre_tokenizer"), visit);
        if (const auto* norm = parsed->get("normalizer"); norm && norm->is_object()) {
            auto has_prepend = [&](const json::Value* n, auto&& self) -> bool {
                if (!n || !n->is_object()) return false;
                const auto* type = n->get("type");
                if (type && type->is_string() && type->as_string() == "Prepend") return true;
                if (const auto* arr = n->get("normalizers"); arr && arr->is_array()) {
                    for (const auto& item : arr->as_array()) if (self(&item, self)) return true;
                }
                return false;
            };
            metaspace_prefix = metaspace_prefix || has_prepend(norm, has_prepend);
        }
        if (byte_level_regex) patterns.push_back(unicode::PreTokenizer::patterns_for_pre("gpt-2")[0]);
        if (!is_sentencepiece_ && !patterns.empty()) {
            try {
                pretok_ = unicode::PreTokenizer(patterns);
            } catch (const std::exception&) {
                pretok_ = unicode::PreTokenizer(unicode::PreTokenizer::patterns_for_pre("gpt-2"));
            }
        } else if (!is_sentencepiece_) {
            pretok_ = unicode::PreTokenizer(unicode::PreTokenizer::patterns_for_pre("gpt-2"));
        }
        // No normalizer / pre_tokenizer section at all: fall back to SentencePiece's default add_dummy_prefix=true
        const bool no_pipeline_info = !parsed->get("normalizer") && !parsed->get("pre_tokenizer");
        add_space_prefix_ = is_sentencepiece_ && (metaspace_prefix || no_pipeline_info);
        return !id_to_token_.empty();
    }

    std::vector<std::size_t> encode(std::string_view text) const {
        std::vector<std::size_t> out;
        if (text.empty() || id_to_token_.empty()) return out;

        std::size_t pos = 0;
        bool sp_prepend = add_space_prefix_;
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
                sp_prepend = add_space_prefix_;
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
                encode_sentencepiece_chunk(text.substr(pos, next_sp - pos), sp_prepend, out);
                sp_prepend = false;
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
    bool        is_sentencepiece_ = false;
    bool        add_space_prefix_ = false;
    bool        ignore_merges_ = false;
    std::string pre_name_;
    std::vector<float> scores_;
    unicode::PreTokenizer pretok_;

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
        is_sentencepiece_ = false;
        add_space_prefix_ = false;
        ignore_merges_ = false;
        pre_name_.clear();
        scores_.clear();
        pretok_ = unicode::PreTokenizer();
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
        } else if (tok.size() >= 7 && tok.starts_with("<\xef\xbd\x9c") && tok.ends_with("\xef\xbd\x9c>")) {
            register_special(tok, id);  // DeepSeek full-width control tokens: <｜User｜>, <｜end▁of▁sentence｜> ...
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
                               "<|end_of_text|>", "<|endoftext|>", "<eos>", "</s>",
                               "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"}) {
            if (auto it = token_to_id_.find(st); it != token_to_id_.end()) {
                stop_ids_.insert(it->second);
            }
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

    // Model-specific regex pre-tokenization (see pretokenizer.hpp) followed by byte-level BPE per piece.
    void encode_plain_chunk(std::string_view s, std::vector<std::size_t>& out) const {
        if (pretok_.empty()) {
            bpe_encode_piece(s, out);
            return;
        }
        for (std::string_view piece : pretok_.split(s)) bpe_encode_piece(piece, out);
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

    void encode_sentencepiece_chunk(std::string_view chunk, bool prepend, std::vector<std::size_t>& out) const {
        if (chunk.empty()) return;
        std::string norm;
        norm.reserve(chunk.size() * 2 + 3);
        if (prepend) norm.append("\xe2\x96\x81");
        for (char c : chunk) {
            if (c == ' ') norm.append("\xe2\x96\x81");
            else norm.push_back(c);
        }
        if (!scores_.empty()) {
            spm_score_merge(norm, out);
            return;
        }
        std::vector<std::string> word;
        for (std::size_t i = 0; i < norm.size();) {
            const std::size_t len = std::min(utf8_len(static_cast<unsigned char>(norm[i])), norm.size() - i);
            word.emplace_back(norm.substr(i, len));
            i += len;
        }
        if (!merges_.empty()) {
            run_bpe_merges(word);
        } else {
            // no scores and no merges: greedy longest-prefix match
            word.clear();
            for (std::size_t i = 0; i < norm.size();) {
                std::size_t best = 0;
                for (std::size_t len = std::min(max_tok_bytes_, norm.size() - i); len >= 1; --len) {
                    if (token_to_id_.contains(norm.substr(i, len))) { best = len; break; }
                }
                if (best == 0) best = std::min(utf8_len(static_cast<unsigned char>(norm[i])), norm.size() - i);
                word.emplace_back(norm.substr(i, best));
                i += best;
            }
        }
        for (const auto& sym : word) {
            if (auto it = token_to_id_.find(sym); it != token_to_id_.end()) {
                out.push_back(it->second);
            } else {
                for (unsigned char b : sym) emit_sp_byte_fallback(b, out);
            }
        }
    }

    static std::size_t utf8_len(unsigned char c) noexcept {
        if (c < 0x80) return 1;
        if ((c >> 5) == 0x6) return 2;
        if ((c >> 4) == 0xE) return 3;
        if ((c >> 3) == 0x1E) return 4;
        return 1;
    }

    // llama.cpp llm_tokenizer_spm_session: repeatedly merge the adjacent pair whose merged string is a vocab token
    // with the highest score (ties -> leftmost), then re-segment unknown symbols into byte tokens.
    void spm_score_merge(const std::string& text, std::vector<std::size_t>& out) const {
        struct Sym { std::size_t off, n; int prev, next; };
        std::vector<Sym> syms;
        for (std::size_t off = 0; off < text.size();) {
            const std::size_t n = std::min(utf8_len(static_cast<unsigned char>(text[off])), text.size() - off);
            const int idx = static_cast<int>(syms.size());
            syms.push_back({off, n, idx - 1, off + n == text.size() ? -1 : idx + 1});
            off += n;
        }
        struct Bigram { int left, right; float score; std::size_t size; };
        auto cmp = [](const Bigram& l, const Bigram& r) {
            return (l.score < r.score) || (l.score == r.score && l.left > r.left);
        };
        std::priority_queue<Bigram, std::vector<Bigram>, decltype(cmp)> q(cmp);
        std::unordered_map<std::string, std::pair<int, int>> rev_merge;
        auto try_add = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            std::string merged = text.substr(syms[l].off, syms[l].n + syms[r].n);
            auto it = token_to_id_.find(merged);
            if (it == token_to_id_.end() || it->second >= scores_.size()) return;
            q.push({l, r, scores_[it->second], merged.size()});
            rev_merge[merged] = {l, r};
        };
        for (int i = 1; i < static_cast<int>(syms.size()); ++i) try_add(i - 1, i);
        while (!q.empty()) {
            const Bigram bg = q.top();
            q.pop();
            Sym& L = syms[bg.left];
            Sym& R = syms[bg.right];
            if (L.n == 0 || R.n == 0 || L.n + R.n != bg.size) continue;
            L.n += R.n;
            R.n = 0;
            L.next = R.next;
            if (R.next >= 0) syms[R.next].prev = bg.left;
            try_add(L.prev, bg.left);
            try_add(bg.left, L.next);
        }
        for (int i = syms.empty() ? -1 : 0; i != -1; i = syms[i].next) {
            std::vector<std::pair<std::size_t, std::size_t>> todo{{syms[i].off, syms[i].n}};
            while (!todo.empty()) {
                const auto [off, n] = todo.back();
                todo.pop_back();
                const std::string piece = text.substr(off, n);
                if (auto it = token_to_id_.find(piece); it != token_to_id_.end()) {
                    out.push_back(it->second);
                    continue;
                }
                auto rm = rev_merge.find(piece);
                if (rm == rev_merge.end()) {
                    for (unsigned char b : piece) emit_sp_byte_fallback(b, out);
                    continue;
                }
                todo.push_back({syms[rm->second.second].off, n - syms[rm->second.first].n});
                todo.push_back({syms[rm->second.first].off, syms[rm->second.first].n});
            }
        }
    }

    void bpe_encode_piece(std::string_view piece, std::vector<std::size_t>& out) const {
        if (piece.empty()) return;
        if (ignore_merges_) {
            std::string whole;
            for (unsigned char b : piece) whole += byte_to_gpt2_[b];
            if (auto it = token_to_id_.find(whole); it != token_to_id_.end()) {
                out.push_back(it->second);
                return;
            }
        }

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
