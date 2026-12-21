// Tokenizer tests: DREX BpeTokenizer vs llama.cpp's reference vocabularies + expected token ids.
//
// The vocab files (ggml-vocab-<name>.gguf + .inp + .out) come from llama.cpp's `models/` directory and are
// generated there with the HuggingFace tokenizers (add_special=false, parse_special=false). Fetch them with
// python/tests/fixtures/fetch_vocabs.sh (or point DREX_VOCAB_DIR at a llama.cpp checkout's models/ directory).
#include "framework/drex_test.hpp"

#include "drex/models/model_config.hpp"
#include "drex/loader/tokenizer/bpe_tokenizer.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/common/json_lite.hpp"
#include "drex/loader/tokenizer/pretokenizer.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

using namespace drex;
namespace fs = std::filesystem;

namespace {

fs::path vocab_dir() {
    if (const char* e = std::getenv("DREX_VOCAB_DIR")) return e;
    return fs::path(drex_test::fixture_dir("tokenizer")) / "vocab";
}

struct VocabCase {
    std::string name;
    std::vector<std::pair<std::string, std::vector<std::size_t>>> cases;
    std::unique_ptr<GgufArchive> g;
    BpeTokenizer tok;
};

std::unique_ptr<VocabCase> load_vocab(drex_test::Ctx& t, const std::string& name) {
    const fs::path base = vocab_dir() / ("ggml-vocab-" + name + ".gguf");
    if (!fs::exists(base)) t.skip(base.string() + " missing (run python/tests/fixtures/fetch_vocabs.sh)");
    auto vc = std::make_unique<VocabCase>();
    vc->name = name;
    auto g = GgufArchive::open(base);
    if (!g) throw std::runtime_error("cannot open " + base.string());
    vc->g = std::make_unique<GgufArchive>(std::move(*g));
    if (!vc->tok.load_from_gguf(*vc->g)) throw std::runtime_error("load_from_gguf failed for " + name);

    std::ifstream fi(base.string() + ".inp", std::ios::binary), fo(base.string() + ".out");
    if (!fi || !fo) return vc;
    std::stringstream ss;
    ss << fi.rdbuf();
    const std::string raw = ss.str(), sep = "\n__ggml_vocab_test__\n";
    std::vector<std::string> inputs;
    for (std::size_t pos = 0; pos < raw.size();) {
        const std::size_t next = raw.find(sep, pos);
        if (next == std::string::npos) { inputs.push_back(raw.substr(pos)); break; }
        inputs.push_back(raw.substr(pos, next - pos));
        pos = next + sep.size();
    }
    std::vector<std::vector<std::size_t>> outs;
    for (std::string line; std::getline(fo, line);) {
        std::vector<std::size_t> ids;
        std::stringstream ls(line);
        for (long long id; ls >> id;) ids.push_back(static_cast<std::size_t>(id));
        outs.push_back(std::move(ids));
    }
    for (std::size_t i = 0; i < inputs.size() && i < outs.size(); ++i) vc->cases.emplace_back(inputs[i], outs[i]);
    return vc;
}

std::string show(const std::vector<std::size_t>& v, std::size_t lim = 24) {
    std::string s;
    for (std::size_t i = 0; i < v.size() && i < lim; ++i) s += (i ? " " : "") + std::to_string(v[i]);
    if (v.size() > lim) s += " ...";
    return s;
}

std::string printable(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else o += static_cast<char>(c);
    }
    return o.size() > 60 ? o.substr(0, 60) + "..." : o;
}

void run_reference(drex_test::Ctx& t, const std::string& name) {
    auto vc = load_vocab(t, name);
    if (vc->cases.empty()) t.skip("no .inp/.out reference cases for " + name);
    int ok = 0;
    for (const auto& [text, want] : vc->cases) {
        const auto got = vc->tok.encode(text);
        if (got == want) { ++ok; continue; }
        t.expect(false, "'" + printable(text) + "'\n        want: " + show(want) + "\n        got:  " + show(got));
    }
    t.note(name + ": " + std::to_string(ok) + "/" + std::to_string(vc->cases.size()) + " reference strings tokenised exactly");
}

} // namespace

DREX_TEST(tokenizer_llama3_bpe_matches_reference, "core,tokenizer,llama3") { run_reference(t, "llama-bpe"); }
DREX_TEST(tokenizer_qwen2_bpe_matches_reference, "core,tokenizer,qwen") { run_reference(t, "qwen2"); }
DREX_TEST(tokenizer_qwen35_bpe_matches_reference, "core,tokenizer,qwen") { run_reference(t, "qwen35"); }
DREX_TEST(tokenizer_deepseek_llm_bpe_matches_reference, "core,tokenizer,deepseek") { run_reference(t, "deepseek-llm"); }
DREX_TEST(tokenizer_gpt2_bpe_matches_reference, "core,tokenizer") { run_reference(t, "gpt-2"); }
DREX_TEST(tokenizer_llama_spm_matches_reference, "core,tokenizer,sentencepiece,mistral") { run_reference(t, "llama-spm"); }
DREX_TEST(tokenizer_phi3_spm_matches_reference, "core,tokenizer,sentencepiece,phi") { run_reference(t, "phi-3"); }

DREX_TEST(tokenizer_decode_roundtrip, "core,tokenizer") {
    int checked = 0;
    for (const char* name : {"llama-bpe", "qwen2", "gpt-2", "llama-spm", "phi-3"}) {
        if (!fs::exists(vocab_dir() / (std::string("ggml-vocab-") + name + ".gguf"))) continue;
        auto vc = load_vocab(t, name);
        for (const auto& [text, want] : vc->cases) {
            std::string dec;
            BpeTokenizer::StreamDecoder sd;
            for (auto id : want) dec += sd.push(vc->tok, id);
            dec += sd.flush();
            // SentencePiece prepends a space (dummy prefix) that decoders strip at the start of the text
            if (vc->tok.is_sentencepiece() && !dec.empty() && dec[0] == ' ' && (text.empty() || text[0] != ' ')) dec.erase(0, 1);
            if (vc->tok.is_sentencepiece() && !dec.empty() && dec[0] == ' ' && !text.empty() && text[0] == ' ' &&
                dec.size() == text.size() + 1) dec.erase(0, 1);
            ++checked;
            t.expect(dec == text, std::string(name) + ": decode(reference ids) '" + printable(dec) + "' != '" + printable(text) + "'");
        }
    }
    if (checked == 0) t.skip("no reference vocabs present");
}

DREX_TEST(tokenizer_chat_template_and_stop_tokens, "core,tokenizer,chat") {
    struct Want { const char* vocab; const char* tmpl; std::vector<const char*> stops; };
    const Want wants[] = {
        {"llama-bpe", "llama3", {"<|eot_id|>", "<|end_of_text|>"}},
        {"qwen2", "chatml", {"<|im_end|>", "<|endoftext|>"}},
        {"phi-3", "phi", {"<|end|>", "<|endoftext|>"}},
    };
    int checked = 0;
    for (const auto& w : wants) {
        if (!fs::exists(vocab_dir() / (std::string("ggml-vocab-") + w.vocab + ".gguf"))) continue;
        auto vc = load_vocab(t, w.vocab);
        ++checked;
        t.expect(std::string(vc->tok.chat_template_name()) == w.tmpl,
                 std::string(w.vocab) + ": detected chat template '" + vc->tok.chat_template_name() + "', want '" + w.tmpl + "'");
        const auto& toks = vc->g->get_str_array("tokenizer.ggml.tokens");
        for (const char* st : w.stops) {
            auto it = std::find(toks.begin(), toks.end(), std::string(st));
            if (it == toks.end()) continue;
            t.expect(vc->tok.is_stop_token(static_cast<std::size_t>(it - toks.begin())),
                     std::string(w.vocab) + ": " + st + " must stop generation");
        }
        // Model-level EOS set (used by the runtime's is_eos) must include the chat end-of-turn token
        auto cfg = ModelConfig::from_gguf(*vc->g);
        if (cfg) {
            auto it = std::find(toks.begin(), toks.end(), std::string(w.stops[0]));
            if (it != toks.end())
                t.expect(cfg->eos_token_ids.contains(static_cast<std::size_t>(it - toks.begin())),
                         std::string(w.vocab) + ": ModelConfig::eos_token_ids lacks " + w.stops[0]);
        }
        // the formatted prompt must round-trip special tokens as single ids
        const std::string prompt = vc->tok.format_chat("Hello", "Be brief.");
        const auto ids = vc->tok.encode(prompt);
        std::size_t specials = 0;
        for (auto id : ids) specials += vc->tok.decode_token_raw(id).empty();
        t.expect(specials >= 2, std::string(w.vocab) + ": chat prompt encodes control tokens as single ids (" +
                                    std::to_string(specials) + " found)");
    }
    if (checked == 0) t.skip("no reference vocabs present");
}

// DeepSeek-R1 / R1-Distill vocabularies have no <|im_start|>; their control tokens use full-width bars.
// No llama.cpp reference vocab exists for them, so build a minimal tokenizer.json with those tokens.
DREX_TEST(tokenizer_deepseek_r1_template_and_reasoning_strip, "core,tokenizer,chat,deepseek") {
    const fs::path path = fs::temp_directory_path() / "drex_test_deepseek_tokenizer.json";
    {
        std::ofstream f(path, std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{)";
        const char* specials[] = {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>",
                                  "<think>", "</think>"};
        std::size_t id = 0;
        for (const char* sp : specials) f << (id ? "," : "") << "\"" << sp << "\":" << id++;
        for (char c = 'a'; c <= 'z'; ++c) f << ",\"" << c << "\":" << id++;
        for (char c = 'A'; c <= 'Z'; ++c) f << ",\"" << c << "\":" << id++;
        f << R"(,"Ġ":)" << id++ << R"(,"Ċ":)" << id++ << R"(,".":)" << id++;
        f << R"(},"merges":[]}})";
    }
    BpeTokenizer tok;
    if (!t.expect(tok.load_from_tokenizer_json(path), "load synthetic DeepSeek tokenizer.json")) return;
    t.expect(std::string(tok.chat_template_name()) == "deepseek",
             std::string("detected '") + tok.chat_template_name() + "', want 'deepseek'");
    std::vector<BpeTokenizer::ChatMessage> msgs = {
        {"user", "Hi"}, {"assistant", "<think>\nlong reasoning\n</think>\n\nHello."}, {"user", "Bye"}};
    const std::string got = tok.format_messages(msgs, "Be brief.");
    const std::string want = "<｜begin▁of▁sentence｜>Be brief.<｜User｜>Hi<｜Assistant｜>Hello.<｜end▁of▁sentence｜>"
                             "<｜User｜>Bye<｜Assistant｜>";
    t.expect(got == want, "DeepSeek-R1 prompt mismatch: " + printable(got));
    std::size_t specials = 0;
    for (auto id : tok.encode(got)) specials += tok.decode_token_raw(id).empty();
    t.expect(specials == 6, "full-width control tokens encode as single ids (" + std::to_string(specials) + ")");
    t.expect(tok.is_stop_token(1), "<｜end▁of▁sentence｜> stops generation");
    fs::remove(path);
}

DREX_TEST(tokenizer_chatml_drops_previous_reasoning, "core,tokenizer,chat") {
    auto vc = load_vocab(t, "qwen2");
    std::vector<BpeTokenizer::ChatMessage> msgs = {
        {"user", "Hi"}, {"assistant", "<think>\nplan\n</think>\n\nHello."}, {"user", "Bye"}};
    const std::string want = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello.<|im_end|>\n"
                             "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n";
    const std::string got = vc->tok.format_messages(msgs);
    t.expect(got == want, "Qwen3-style templates drop earlier turns' <think> reasoning; got: " + printable(got));
}

// Model metadata the app relies on, read the way real checkpoints store it.
DREX_TEST(model_config_llamacpp_gemma3_gguf_defaults_and_sampling, "core,config,gemma3") {
    const fs::path f = fs::path(drex_test::fixture_dir("models")) / "gemma3" / "model-q8_0_llamacpp.gguf";
    if (!fs::exists(f)) t.skip("gemma3 llama.cpp-style fixture missing (run python/models/build_reference_models.py)");
    auto g = GgufArchive::open(f, false);
    if (!t.expect(g.has_value(), "open fixture")) return;
    auto cfg = ModelConfig::from_gguf(*g);
    if (!t.expect(cfg.has_value(), "parse config")) return;
    t.expect(cfg->rope_local_base_freq == 10000.0f,
             "Gemma 3 GGUF without rope.freq_base_swa must use llama.cpp's 10000 for sliding layers, got " +
                 std::to_string(cfg->rope_local_base_freq));
    t.expect(cfg->generation.top_k == 64, "general.sampling.top_k read (" + std::to_string(cfg->generation.top_k) + ")");
    t.expect(std::abs(cfg->generation.top_p - 0.95f) < 1e-6f, "general.sampling.top_p read");
    t.expect(cfg->generation.temperature < 0.0f && cfg->generation.repeat_penalty < 0.0f, "absent keys stay unset");
}

DREX_TEST(model_config_reads_hf_generation_config, "core,config") {
    const fs::path src = fs::path(drex_test::fixture_dir("models")) / "qwen2" / "hf" / "config.json";
    if (!fs::exists(src)) t.skip("qwen2 HF fixture missing");
    const fs::path dir = fs::temp_directory_path() / "drex_test_genconfig";
    fs::create_directories(dir);
    fs::copy_file(src, dir / "config.json", fs::copy_options::overwrite_existing);
    std::ofstream(dir / "generation_config.json")
        << R"({"do_sample": true, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05})";
    auto cfg = ModelConfig::from_json_file(dir / "config.json");
    if (t.expect(cfg.has_value(), "parse config")) {
        const auto& gd = cfg->generation;
        t.expect(std::abs(gd.temperature - 0.7f) < 1e-6f && gd.top_k == 20 && std::abs(gd.top_p - 0.8f) < 1e-6f &&
                     std::abs(gd.repeat_penalty - 1.05f) < 1e-6f && gd.min_p < 0.0f,
                 "generation_config.json values read as stated");
    }
    std::ofstream(dir / "generation_config.json") << R"({"do_sample": false})";
    auto greedy = ModelConfig::from_json_file(dir / "config.json");
    if (t.expect(greedy.has_value(), "parse config (greedy)"))
        t.expect(greedy->generation.temperature == 0.0f, "do_sample=false means greedy (temperature 0)");
    fs::remove_all(dir);
}

DREX_TEST(tokenizer_llama3_chat_prompt_exact, "core,tokenizer,chat,llama3") {
    auto vc = load_vocab(t, "llama-bpe");
    const std::string want = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>"
                             "<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>"
                             "<|start_header_id|>assistant<|end_header_id|>\n\n";
    t.expect(vc->tok.format_chat("Hello", "Be brief.") == want,
             "Llama 3 chat template must match Meta's format; got: " + printable(vc->tok.format_chat("Hello", "Be brief.")));
}

DREX_TEST(tokenizer_stream_decoder_utf8_boundaries, "core,tokenizer") {
    auto vc = load_vocab(t, "llama-bpe");
    const std::string text = "Grüße 🦙 – 日本語テキスト ✓";
    const auto ids = vc->tok.encode(text);
    BpeTokenizer::StreamDecoder sd;
    std::string out;
    for (auto id : ids) {
        const std::string piece = sd.push(vc->tok, id);
        // every emitted chunk must be valid, complete UTF-8
        for (std::size_t i = 0; i < piece.size();) {
            const unsigned char c = static_cast<unsigned char>(piece[i]);
            const std::size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
            t.expect(i + n <= piece.size(), "stream decoder emitted a split UTF-8 sequence");
            i += n;
        }
        out += piece;
    }
    out += sd.flush();
    t.expect(out == text, "streamed decode '" + out + "' != input");
}

// Differential fuzz: DREX's regex engine vs Python `regex` for every supported pre-tokenizer family
// (covers GPT-4o / Phi-4, Tekken / Mistral-Nemo and DeepSeek-V3, which have no llama.cpp reference vocab).
DREX_TEST(pretokenizer_regex_matches_python_regex_oracle, "core,tokenizer,pretokenizer") {
    const fs::path path = fs::path(drex_test::fixture_dir("tokenizer")) / "pretokenizer_cases.json";
    std::ifstream f(path);
    if (!f) t.skip("tests/fixtures/tokenizer/pretokenizer_cases.json missing (run python/tests/fixtures/gen_pretokenizer_vectors.py)");
    std::stringstream ss;
    ss << f.rdbuf();
    auto root = json::parse(ss.str());
    if (!t.expect(root.has_value() && root->is_object(), "parse pretokenizer_cases.json")) return;
    for (const auto& [pre, cases] : root->as_object()) {
        unicode::PreTokenizer pt(unicode::PreTokenizer::patterns_for_pre(pre));
        int ok = 0, total = 0, shown = 0;
        for (const auto& c : cases.as_array()) {
            const std::string text = c.get("text")->as_string();
            std::vector<std::string> want;
            for (const auto& p : c.get("pieces")->as_array()) want.push_back(p.as_string());
            std::vector<std::string> got;
            for (auto sv : pt.split(text)) got.emplace_back(sv);
            ++total;
            if (got == want) { ++ok; continue; }
            if (shown++ < 3) {
                std::string g, w;
                for (auto& x : got) g += "[" + printable(x) + "]";
                for (auto& x : want) w += "[" + printable(x) + "]";
                t.expect(false, pre + ": '" + printable(text) + "'\n        want: " + w + "\n        got:  " + g);
            } else {
                t.expect(false, pre + " mismatch");
            }
        }
        t.note(pre + ": " + std::to_string(ok) + "/" + std::to_string(total));
    }
}
