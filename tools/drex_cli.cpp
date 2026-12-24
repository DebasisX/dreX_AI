#include <charconv>
#include <sstream>
#include "drex/loader/image_io.hpp"
#include "drex/hal/backend.hpp"
#include "drex/loader/tokenizer/bpe_tokenizer.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/models/qwen_image.hpp"
#include "drex/execution/runtime.hpp"
#include "drex/version.hpp"
#include "drex_report.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

std::string normalize_exe_path(std::string exe) {
#if defined(_WIN32)
    std::replace(exe.begin(), exe.end(), '/', '\\');
#endif
    return exe;
}

int run_shell_command(const std::string& inner_cmd) {
#if defined(_WIN32)
    // Wrap in outer quotes so cmd.exe /c preserves quoted executable + script paths with spaces
    std::string wrapped = "\"" + inner_cmd + "\"";
    return std::system(wrapped.c_str());
#else
    return std::system(inner_cmd.c_str());
#endif
}

std::string quote_exe(const std::string& exe) {
    if (exe.find(' ') != std::string::npos || exe.find('\\') != std::string::npos || exe.find('/') != std::string::npos) {
        return "\"" + exe + "\"";
    }
    return exe;
}

unsigned long long current_pid() noexcept {
#if defined(_WIN32)
    return static_cast<unsigned long long>(GetCurrentProcessId());
#else
    return static_cast<unsigned long long>(getpid());
#endif
}

std::string detect_python_exe() {
    for (const char* cand : {".\\env\\Scripts\\python.exe", "python", "python3", "C:\\Python310\\python.exe"}) {
        std::string qcand = quote_exe(cand);
#if defined(_WIN32)
        std::string cmd = qcand + " --version >nul 2>&1";
#else
        std::string cmd = qcand + " --version >/dev/null 2>&1";
#endif
        if (run_shell_command(cmd) == 0) return cand;
    }
    return "python3";
}

bool parse_u64_strict(const char* s, std::size_t& out) noexcept {
    if (!s || !*s) return false;
    try {
        std::size_t pos = 0;
        std::string str(s);
        unsigned long long v = std::stoull(str, &pos, 10);
        if (pos != str.size()) return false;
        out = static_cast<std::size_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_f32_strict(const char* s, float& out) noexcept {
    if (!s || !*s) return false;
    try {
        std::size_t pos = 0;
        std::string str(s);
        float v = std::stof(str, &pos);
        if (pos != str.size()) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

fs::path find_helper_script(const char* argv0) {
    fs::path exe_dir = fs::absolute(fs::path(argv0)).parent_path();
    for (const auto& cand : {
             exe_dir / "python" / "drex" / "io_helper.py",
             exe_dir.parent_path() / "python" / "drex" / "io_helper.py",
             fs::current_path() / "python" / "drex" / "io_helper.py"}) {
        if (fs::exists(cand)) return cand;
    }
    return fs::path("python/drex/io_helper.py");
}

std::vector<std::size_t> parse_tokens_csv(const std::string& csv) {
    std::vector<std::size_t> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoull(item));
    }
    return out;
}

drex::Result<std::vector<std::size_t>> tokenize_with_python(
    const std::string& python_exe,
    const fs::path& helper_script,
    const std::string& tokenizer_path,
    const std::string& prompt_text,
    bool chat_template,
    std::size_t num_vis_tokens = 0)
{
    const unsigned long long pid = current_pid();
    const long long ts = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path tmp_in  = fs::temp_directory_path() / ("drex_prompt_in_" + std::to_string(pid) + "_" + std::to_string(ts) + ".txt");
    fs::path tmp_out = fs::temp_directory_path() / ("drex_prompt_ids_" + std::to_string(pid) + "_" + std::to_string(ts) + ".txt");
    {
        std::ofstream pf(tmp_in, std::ios::binary);
        pf.write(prompt_text.data(), static_cast<std::streamsize>(prompt_text.size()));
    }
    std::ostringstream cmd;
    cmd << quote_exe(python_exe) << " \"" << helper_script.string() << "\" encode-prompt"
        << " --tokenizer \"" << tokenizer_path << "\""
        << " --prompt-file \"" << tmp_in.string() << "\""
        << " --output \"" << tmp_out.string() << "\""
        << " --num-vis-tokens " << num_vis_tokens;
    if (chat_template) cmd << " --chat";

    int rc = run_shell_command(cmd.str());
    fs::remove(tmp_in);
    if (rc != 0) {
        return drex::fail(drex::ErrorCode::IoError,
                         "Python tokenizer failed. Ensure `transformers` is installed or pass `--tokens id1,id2,...`");
    }
    std::ifstream f(tmp_out);
    std::string csv;
    std::getline(f, csv);
    f.close();
    fs::remove(tmp_out);
    return parse_tokens_csv(csv);
}

void decode_with_python(
    const std::string& python_exe,
    const fs::path& helper_script,
    const std::string& tokenizer_path,
    const std::vector<std::size_t>& ids)
{
    if (ids.empty()) return;
    std::ostringstream csv;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) csv << ",";
        csv << ids[i];
    }
    std::ostringstream cmd;
    cmd << quote_exe(python_exe) << " \"" << helper_script.string() << "\" decode-tokens"
        << " --tokenizer \"" << tokenizer_path << "\""
        << " --tokens \"" << csv.str() << "\"";
    std::cout << "\n[DREX] Response:\n";
    (void)run_shell_command(cmd.str());
}

void print_usage() {
    std::cerr <<
        "DREX v" DREX_VERSION_STRING " Unified CLI — Heterogeneous CPU + GPU + NPU Inference\n"
        "===============================================================\n"
        "Modes:\n"
        "  --mode chat  : Interactive Chat + Benchmark + Peak Mode TUI (zero Python!)\n"
        "  --mode bench : One-shot TTFT / ITL / Prefill / Decode Benchmark (pre-warmed)\n"
        "  --mode report: Measure this machine for some minutes, alone or against llama.cpp, and write report.json\n"
        "  --mode llm   : One-shot Text / VLM Generation (Qwen 2 / 2.5 / 3 / 3.5 / 3.6 / 3.8)\n"
        "  --mode t2i   : Text-to-Image        (Qwen-Image-2.1)\n"
        "  --mode i2i   : Image-to-Image       (Qwen-Image-2.1, uses --image & --strength)\n"
        "  --mode edit  : Image+Text-to-Image  (Qwen-Image-2.1 Omni Edit, 1..N --image refs)\n\n"
        "Common Options:\n"
        "  --model, -m <dir>        Model / pipeline directory\n"
        "  --profile <json>         Hardware profile path (default: drex_hw_profile.json)\n"
        "  --prompt, -p <text>      Text prompt (tokenized via Python HuggingFace tokenizer)\n"
        "  --neg-prompt <text>      Negative prompt for True CFG (default: \" \" when --cfg > 1)\n"
        "  --image, -i <img_path>   Input/reference image (.png, .jpg, .webp, .ppm, .pam); repeatable!\n"
        "  --out, -o <img_path>     Output image path (default: drex_output.png)\n"
        "  --tokenizer <dir_or_id>  Override tokenizer directory or HF repo ID\n"
        "  --python <exe>           Python interpreter with `transformers` & `Pillow`\n\n"
        "Qwen-Image-2.1 Options:\n"
        "  --dit <file_or_dir>      Explicit DiT weights (.gguf or .safetensors dir)\n"
        "  --dit-config <json>      Explicit DiT config.json (when loading standalone .gguf)\n"
        "  --vae <dir>              Explicit VAE directory\n"
        "  --text-encoder <dir>     Explicit Qwen3-VL / Qwen2.5-VL text encoder directory\n"
        "  --width <W>              Output width  (default: 512)\n"
        "  --height <H>             Output height (default: 512)\n"
        "  --steps <N>              Denoising steps (default: 20, or 8 for Turbo)\n"
        "  --cfg <scale>            True CFG scale (default: 4.0; set 1.0 to disable CFG)\n"
        "  --strength <0..1>        Denoising strength for --mode i2i (default: 0.75)\n"
        "  --seed <uint64>          Random seed (default: 42)\n\n"
        "LLM / VLM & Performance Options:\n"
        "  --model, -m <dir|gguf>   HF model directory OR standalone quantized .gguf file!\n"
        "  --dtype <fmt>            Target compute/storage precision (auto, bf16, f32, q8_0, q4_0)\n"
        "  --quant <bf16|q8_0|q4_0> Alias for --dtype\n"
        "  --pack-b / --no-pack-b   Enable/disable NR-interleaved Pack-B weights\n"
        "  --batch <N>              Batch size B >= 1 (LLM & Qwen-Image-2.1, default from profile)\n"
        "  --draft-model <dir|gguf> Optional draft model for Speculative Decoding (e.g. Q4_0 .gguf)\n"
        "  --speculative            Guess tokens (from --draft-model or earlier text) and check several at once; same output.\n"
        "                           Default: on where the CPU runs the model, off in --mode bench\n"
        "  --no-speculative         Never guess\n"
        "  --draft-k <K>            Most guesses per step (default: as many as pay off, measured while running)\n"
        "  --tokens <id1,id2,...>   Raw token IDs (bypasses Python tokenizer)\n"
        "  --max-tokens <N>         Max new tokens to generate (default: dynamic until EOS; bench: 64)\n"
        "  --max-seq <N>            KV cache capacity (default: 2048)\n"
        "  --kv-dtype <fmt>         KV cache precision (bf16, int8, fp8, q4_0; default: bf16)\n"
        "  --temp <T>               Sampling temperature (0.0 = greedy argmax)\n"
        "  --top-k <K>              Top-K sampling cutoff (default: 40)\n"
        "  --top-p <P>              Top-P nucleus sampling cutoff (default: 0.9)\n"
        "  --min-p <P>              Min-P probability cutoff (default: 0.0 = off)\n"
        "  --repeat-penalty <R>     Repetition penalty (default: 1.0 = off)\n"
        "  --repeat-last-n <N>      Repetition penalty lookback window (default: 64)\n"
        "  --presence-penalty <P>   Subtract P from tokens already generated (default: 0.0 = off)\n"
        "  --frequency-penalty <F>  Subtract F x times-generated from each token (default: 0.0 = off)\n"
        "  --hw-cpu / --hw-gpu / --hw-npu / --hw-all  Composable hardware mask flags\n"
        "  --hw <cpu|gpu|npu|cpu+gpu|all>             Explicit hardware combination\n"
        "  --no-hetero              Alias for --hw-cpu (CPU-only execution)\n\n"
        "Execution Strategy (measured on this machine, stored per user, reused on later starts):\n"
        "  --tune <mode>            auto: stored strategy, else up to 10 s of tuning at load (default)\n"
        "                           quick: tune again within 10 s; deep: full search, resumable\n"
        "                           verify: check the default, offline: prepared routes, off: no strategy\n"
        "  --prepare-only          Save verified offline choices, then exit (deep mode)\n"
        "  --prepare-lengths <csv> Prompt lengths for preparation, e.g. 1,128,1024\n"
        "  --tune-budget <s>        Startup time auto and quick tuning may use (default: 10)\n"
        "  --strategy-cache <dir>   Folder for stored strategies (default: per-user cache)\n"
        "  --show-strategy          Print the selected strategy after loading\n"
        "  --strategy-report <file> Write all candidates, measurements and rejections as JSON\n\n"
        "Report (--mode report --model <file>; close other programs and plug in laptops first):\n"
        "  --llama-bin <dir>        Folder with llama-bench and llama-batched-bench: measure llama.cpp in turns with dreX\n"
        "  --modes <csv>            Devices to measure (default: cpu,gpu,all)\n"
        "  --quick                  Two rounds of short prompts instead of three with long ones\n"
        "  --out <file>             Default: report.json. The file holds no user name, computer name or folder\n";
}

// ============================================================================
// Mobile-App-Parity Interactive Chat, Benchmark & Peak Mode Helpers (Win/Linux)
// ============================================================================
std::vector<fs::path> discover_local_models(const fs::path& root) {
    std::vector<fs::path> out;
    std::error_code ec;
    auto scan_dir = [&](const fs::path& dir, int depth) {
        if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return;
        for (auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
             it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (ec) { ec.clear(); continue; }
            if (it.depth() > depth) { it.disable_recursion_pending(); continue; }
            std::string name = it->path().filename().string();
            if (it->is_directory(ec) && ((!name.empty() && name[0] == '.') || name.rfind("build", 0) == 0 || name == "android" || name == "env" || name == "__pycache__")) {
                it.disable_recursion_pending();
                continue;
            }
            if (it->is_regular_file(ec) && it->path().extension() == ".gguf") {
                out.push_back(it->path());
            }
        }
    };
    scan_dir(root, 3);
    std::sort(out.begin(), out.end());
    return out;
}

bool load_native_tokenizer(drex::BpeTokenizer& tok, const std::string& model_path, const std::string& tok_hint) {
    std::error_code ec;
    fs::path mp(model_path);
    // 1. Try GGUF embedded tokenizer first (self-contained single-file models!)
    if (fs::is_regular_file(mp, ec) && mp.extension() == ".gguf") {
        auto arch = drex::GgufArchive::open(mp);
        if (arch && tok.load_from_gguf(*arch)) return true;
    }
    // 2. Try tokenizer.json in hint dir or model parent dir
    std::vector<fs::path> cands;
    if (!tok_hint.empty()) cands.push_back(fs::path(tok_hint) / "tokenizer.json");
    if (fs::is_directory(mp, ec)) cands.push_back(mp / "tokenizer.json");
    else if (!mp.parent_path().empty()) cands.push_back(mp.parent_path() / "tokenizer.json");
    for (const auto& c : cands) {
        if (fs::exists(c, ec) && tok.load_from_tokenizer_json(c)) return true;
    }
    return false;
}

void print_peak_telemetry(const drex::DrexRuntime& rt, const drex::RuntimeOptions& opts, const std::string& model_path) {
    const auto& hw = rt.hw_profile();
    std::cout << "\n==================== DREX v" DREX_VERSION_STRING " PEAK MODE & SILICON ====================\n";
    std::cout << std::left << std::setw(24) << "  CPU Silicon:"        << hw.cpu_model << "\n";
    std::cout << std::left << std::setw(24) << "  Active ISA:"         << drex::isa_name(hw.best_isa) << " (engine: " << drex::compiled_isa() << ")" << "\n";
    std::cout << std::left << std::setw(24) << "  Physical Cores:"     << hw.physical_cores
              << " (" << hw.p_core_count << "P / " << hw.e_core_count << "E)\n";
    std::cout << std::left << std::setw(24) << "  CPU Peak / BW:"      << std::fixed << std::setprecision(1)
              << hw.peak_gflops << " GF/s | " << hw.mem_bw_gbps << " GB/s\n";
    std::cout << std::left << std::setw(24) << "  Cache Tiles:"        << hw.tile_mc << "x" << hw.tile_nc << "x" << hw.tile_kc
              << " (MRxNR=" << hw.gemm_mr << "x" << hw.gemm_nr << ", GEMV NR=" << hw.gemv_nr << ")\n";
    std::cout << std::left << std::setw(24) << "  Pack-B / VNNI:"      << (opts.pack_b ? "ON" : "Per-Shard")
              << " / " << (hw.pack_vnni ? "ON" : "OFF") << "\n";
    std::cout << std::left << std::setw(24) << "  Active HW Mask:"     << drex::hal::hw_mask_name(opts.hw_mask)
              << " | " << rt.placement_summary() << "\n";
    std::cout << std::left << std::setw(24) << "  Loaded Model:"       << (model_path.empty() ? "(none)" : fs::path(model_path).filename().string()) << "\n";

    if (!hw.accelerators.empty()) {
        std::cout << "  --- Profiled Accelerators (" << hw.accelerators.size() << ") ---\n";
        for (const auto& ap : hw.accelerators) {
            if (!ap.caps.available) continue;
            std::cout << "    [" << drex::hal::device_class_name(ap.caps.device_class)
                      << " / " << drex::hal::backend_kind_name(ap.caps.backend) << "] "
                      << ap.caps.name << "\n"
                      << "      Peak: " << std::setprecision(1) << ap.peak_fp32_gflops << " GF/s"
                      << " | BW: " << ap.mem_bw_gbps << " GB/s"
                      << " | Launch: " << ap.launch_latency_us << " us"
                      << (ap.caps.is_uma ? " | UMA Zero-Copy" : " | PCIe Discrete")
                      << (ap.use_image2d ? " | image2d" : "") << "\n";
        }
    } else {
        auto& reg = drex::hal::BackendRegistry::instance();
        reg.discover_all();
        auto avail = reg.available_backends();
        std::cout << "  --- Live Discovered Accelerators (" << avail.size() << ", run /tune to profile) ---\n";
        for (auto* b : avail) {
            std::cout << "    [" << drex::hal::device_class_name(b->device_class())
                      << " / " << drex::hal::backend_kind_name(b->kind()) << "] "
                      << b->caps().name << "\n";
        }
        if (avail.empty()) std::cout << "    (None detected — running pure CPU Peak Mode)\n";
    }
    std::cout << "  --- Online Calibration (measured / predicted throughput) ---\n";
    {
        std::istringstream cal(rt.calibration_summary());
        for (std::string ln; std::getline(cal, ln);) std::cout << "    " << ln << "\n";
    }
    if (!rt.profile_stale_reason().empty()) {
        std::cout << "  [!] Profile is STALE: " << rt.profile_stale_reason() << " (re-run drex_probe)\n";
    }
    std::cout << "=======================================================================\n\n";
}

void run_benchmark_suite(drex::DrexRuntime& rt, const drex::BpeTokenizer& tok,
                         std::size_t gen_tokens, const drex::SamplingParams& sp_in, std::vector<std::size_t> prompt = {}) {
    if (prompt.empty() && tok.is_loaded()) {
        std::string p = tok.format_chat(
            "Explain the Roofline performance model and how CPU, GPU, and NPU work together to accelerate large language model inference.",
            "You are a helpful AI assistant.");
        prompt = tok.encode(p);
    }
    if (prompt.empty()) {
        prompt = parse_tokens_csv("151644,8948,198,2610,525,264,10950,17847,13,151645,198,151644,872,198,9707,151645,198,151644,77091,198");
    }

    drex::SamplingParams sp = sp_in;

    // The first request after loading, reported on its own. What follows is measured on a warm engine.
    std::cout << "[BENCH] First request...\n" << std::flush;
    rt.reset();
    const auto since = [](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); };
    const auto t_cold = std::chrono::steady_clock::now();
    double first_prompt_ms = 0.0, first_token_ms = 0.0;
    if (auto w = rt.prefill(prompt, sp)) {
        first_prompt_ms = since(t_cold);
        const auto t_tok = std::chrono::steady_clock::now();
        (void)rt.decode_next(*w, sp);
        first_token_ms = since(t_tok);
    }
    const drex::SetupWork late = rt.late_work();
    rt.reset();

    std::cout << "[BENCH] Running benchmark: " << prompt.size() << " prompt tokens -> "
              << gen_tokens << " generated tokens...\n" << std::flush;

    auto t0 = std::chrono::steady_clock::now();
    auto first = rt.prefill(prompt, sp);
    auto t_first = std::chrono::steady_clock::now();
    if (!first) {
        std::cerr << "[BENCH] Prefill failed: " << first.error().message << "\n";
        return;
    }

    const double ttft_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();
    std::vector<double> itls;
    itls.reserve(gen_tokens);
    std::size_t cur = *first;
    std::size_t generated = 1;
    auto t_prev = t_first;

    while (generated < gen_tokens) {
        auto nxt = rt.decode_next(cur, sp);
        auto t_now = std::chrono::steady_clock::now();
        if (!nxt) break;
        itls.push_back(std::chrono::duration<double, std::milli>(t_now - t_prev).count());
        t_prev = t_now;
        cur = *nxt;
        ++generated;
    }
    const double decode_total_ms = std::chrono::duration<double, std::milli>(t_prev - t_first).count();
    const double prefill_tps = (ttft_ms > 0.0) ? (static_cast<double>(prompt.size()) * 1000.0 / ttft_ms) : 0.0;
    const double decode_tps  = (decode_total_ms > 0.0 && generated > 1)
                             ? (static_cast<double>(generated - 1) * 1000.0 / decode_total_ms) : 0.0;

    double avg_itl = 0.0, p50_itl = 0.0, p95_itl = 0.0, min_itl = 0.0, max_itl = 0.0;
    if (!itls.empty()) {
        for (double v : itls) avg_itl += v;
        avg_itl /= static_cast<double>(itls.size());
        std::sort(itls.begin(), itls.end());
        min_itl = itls.front();
        max_itl = itls.back();
        p50_itl = itls[itls.size() / 2];
        p95_itl = itls[std::min(itls.size() - 1, (itls.size() * 95) / 100)];
    }

    std::cout << "\n==================== DREX v" DREX_VERSION_STRING " BENCHMARK RESULTS ======================\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Prompt Tokens  : " << prompt.size() << "   |   Generated Tokens : " << generated << "\n";
    std::cout << "  TTFT           : " << ttft_ms << " ms\n";
    std::cout << "  Prefill Speed  : " << prefill_tps << " tok/s\n";
    std::cout << "  Decode Speed   : " << decode_tps  << " tok/s\n";
    std::cout << "  ITL Avg / p50  : " << avg_itl << " ms / " << p50_itl << " ms\n";
    std::cout << "  First request  : TTFT " << first_prompt_ms << " ms, next token " << first_token_ms << " ms; "
              << late.packs << " weights packed and " << late.uploads << " uploaded while it ran\n";
    const auto& ready = rt.ready_report();
    const auto& weights = rt.weight_report();
    std::cout << "  Ready after    : " << ready.total_s() << " s (file " << ready.load_s << ", weights " << ready.prepare_s << " of which packing " << weights.pack_s
              << ", tuning " << ready.tune_s << ", warm-up " << ready.warm_up_s << ")\n";
    for (const auto& c : weights.choices)
        std::cout << "  Weights        : " << drex::weight_format_profile_key(c.format) << (c.layout == c.format ? " in the file layout" : " packed")
                  << " (" << c.why << (c.gain != 0.0 ? ", packed saves " + std::to_string(static_cast<int>(100.0 * c.gain)) + "% of a request" : std::string{}) << ")\n";
    if (const auto mem = drex::resident_memory(); mem.own > 0)
        std::cout << "  Memory         : " << static_cast<double>(mem.own) / 1048576.0 << " MB own + " << static_cast<double>(mem.files) / 1048576.0 << " MB of mapped files\n";
    std::cout << "  ITL p95        : " << p95_itl << " ms   (min " << min_itl << " ms | max " << max_itl << " ms)\n";
    if (const auto* hp = rt.hetero_planner(); hp && hp->total_ops() > 0) {
        std::cout << "  GPU Offload    : " << hp->gpu_row_pct() << "% rows ("
                  << hp->gpu_ops() << "/" << hp->total_ops() << " linear ops)\n";
    }
    if (rt.model()) {
        std::cout << "  HW Mask        : " << drex::hal::hw_mask_name(rt.hw_mask())
                  << "   |   Placement: " << rt.placement_summary() << "\n";
    }
    std::cout << "=======================================================================\n\n";
    rt.reset();
}

void print_chat_help() {
    std::cout <<
        "\n--- DREX v" DREX_VERSION_STRING " Interactive Commands (Mobile App Parity) ---\n"
        "  /bench [N]       Run pre-warmed TTFT + ITL benchmark (default N=64 tokens)\n"
        "  /peak            Show Peak Mode silicon, GPU/NPU accelerators & profile\n"
        "  /tune            Run drex_probe Auto-Tune and reload Peak Mode profile\n"
        "  /tune <mode>     Tune this model's execution strategy: auto, quick, deep, offline, verify, off\n"
        "  /models          List all local GGUF models in this workspace\n"
        "  /load <#|path>   Switch to another model by index (from /models) or path\n"
        "  /hw <spec>       Select hardware: cpu, gpu, npu, cpu+gpu, all\n"
        "  /hetero on|off   Toggle Heterogeneous CPU+GPU+NPU execution\n"
        "  /spec on|off     Guess tokens and check several at once (same output)\n"
        "  /temp <val>      Set sampling temperature (0.0 = greedy, 0.7 = creative)\n"
        "  /rep <val>       Set repeat penalty (1.0 = off, default chat: 1.1)\n"
        "  /max <N|auto>    Set max tokens per reply (default: dynamic until EOS)\n"
        "  /clear           Reset conversation history & KV cache\n"
        "  /help            Show this command menu\n"
        "  /exit            Quit DREX Chat\n"
        "----------------------------------------------------------\n\n";
}

bool run_auto_tune_probe(const char* argv0, const std::string& profile_path) {
    fs::path exe_dir = fs::absolute(fs::path(argv0)).parent_path();
#if defined(_WIN32)
    fs::path probe_exe = exe_dir / "drex_probe.exe";
#else
    fs::path probe_exe = exe_dir / "drex_probe";
#endif
    if (!fs::exists(probe_exe)) {
        std::cerr << "[TUNE] Could not find drex_probe at: " << probe_exe.string() << "\n";
        return false;
    }
    std::string cmd = "\"" + probe_exe.string() + "\" --output \"" + profile_path + "\"";
    std::cout << "[TUNE] Running hardware profiler: " << cmd << "\n" << std::flush;
    return run_shell_command(cmd) == 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode         = "auto";
    std::string model_dir;
    std::string draft_model_path;
    std::string dit_path, dit_cfg_path, vae_path, te_path, tokenizer_path;
    std::string profile_path = "drex_hw_profile.json";
    std::string prompt_text;
    std::string neg_prompt_text;
    bool neg_prompt_set      = false;
    std::string tokens_csv;
    std::string neg_tokens_csv;
    std::vector<std::string> image_paths;
    std::string out_image_path = "drex_output.png";
    drex_report::Options report;
    bool out_given = false;
    std::string python_exe;
    auto get_python_exe = [&]() -> const std::string& {
        if (python_exe.empty()) python_exe = detect_python_exe();
        return python_exe;
    };

    std::size_t width   = 512;
    std::size_t height  = 512;
    std::size_t steps   = 20;
    float cfg_scale     = 4.0f;
    float strength      = 0.75f;
    std::uint64_t seed  = 42;

    std::size_t max_new    = 0;     // 0 = dynamic (until EOS / remaining max_seq)
    bool max_new_explicit  = false; // true only when user passes --max-tokens <N> or /max <N>
    std::size_t max_seq    = 2048;
    std::size_t batch_size = drex::cfg::kDefaultBatchSize;
    if (const char* eb = std::getenv("DREX_BATCH_SIZE"); eb && eb[0]) {
        int bval = std::atoi(eb);
        if (bval > 0) batch_size = static_cast<std::size_t>(bval);
    }
    int pack_b_cli           = -1; // -1 = inherit from compiled config / env
    drex::SamplingParams sp_cli;
    sp_cli.seed              = seed;
    bool repeat_penalty_explicit = false;
    std::optional<bool> speculative; // empty: the runtime decides
    bool hw_flag_seen        = false;
    std::uint8_t hw_mask_cli = 0;
    std::size_t draft_k      = 0;
    std::string quant_str;
    std::string kv_dtype_str;
    std::optional<drex::strategy::TuneMode> tune_cli;
    drex::strategy::TuneOptions tuning;
    bool prepare_only = false;
    bool show_strategy       = false;
    std::string strategy_report_path;

#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
            print_usage();
            return 0;
        } else if (std::strcmp(a, "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if ((std::strcmp(a, "--model") == 0 || std::strcmp(a, "-m") == 0) && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (std::strcmp(a, "--dit") == 0 && i + 1 < argc) {
            dit_path = argv[++i];
        } else if (std::strcmp(a, "--dit-config") == 0 && i + 1 < argc) {
            dit_cfg_path = argv[++i];
        } else if (std::strcmp(a, "--vae") == 0 && i + 1 < argc) {
            vae_path = argv[++i];
        } else if (std::strcmp(a, "--text-encoder") == 0 && i + 1 < argc) {
            te_path = argv[++i];
        } else if (std::strcmp(a, "--tokenizer") == 0 && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (std::strcmp(a, "--profile") == 0 && i + 1 < argc) {
            profile_path = argv[++i];
        } else if ((std::strcmp(a, "--prompt") == 0 || std::strcmp(a, "-p") == 0) && i + 1 < argc) {
            prompt_text = argv[++i];
        } else if (std::strcmp(a, "--neg-prompt") == 0 && i + 1 < argc) {
            neg_prompt_text = argv[++i];
            neg_prompt_set = true;
        } else if (std::strcmp(a, "--tokens") == 0 && i + 1 < argc) {
            tokens_csv = argv[++i];
        } else if (std::strcmp(a, "--neg-tokens") == 0 && i + 1 < argc) {
            neg_tokens_csv = argv[++i];
        } else if ((std::strcmp(a, "--image") == 0 || std::strcmp(a, "-i") == 0) && i + 1 < argc) {
            image_paths.push_back(argv[++i]);
        } else if ((std::strcmp(a, "--out") == 0 || std::strcmp(a, "-o") == 0) && i + 1 < argc) {
            out_image_path = argv[++i];
            out_given = true;
        } else if (std::strcmp(a, "--llama-bin") == 0 && i + 1 < argc) {
            report.llama_dir = argv[++i];
        } else if (std::strcmp(a, "--modes") == 0 && i + 1 < argc) {
            report.modes = argv[++i];
        } else if (std::strcmp(a, "--quick") == 0) {
            report.quick = true;
        } else if (std::strcmp(a, "--python") == 0 && i + 1 < argc) {
            python_exe = normalize_exe_path(argv[++i]);
        } else if (std::strcmp(a, "--draft-model") == 0 && i + 1 < argc) {
            draft_model_path = argv[++i];
            speculative = true;
        } else if (std::strcmp(a, "--speculative") == 0) {
            speculative = true;
        } else if (std::strcmp(a, "--no-speculative") == 0) {
            speculative = false;
        } else if (std::strcmp(a, "--draft-k") == 0 && i + 1 < argc) {
            if (!parse_u64_strict(argv[++i], draft_k)) { std::cerr << "Invalid --draft-k\n"; return 1; }
        } else if ((std::strcmp(a, "--quant") == 0 || std::strcmp(a, "--dtype") == 0) && i + 1 < argc) {
            quant_str = argv[++i];
        } else if (std::strcmp(a, "--pack-b") == 0) {
            pack_b_cli = 1;
        } else if (std::strcmp(a, "--no-pack-b") == 0) {
            pack_b_cli = 0;
        } else if (std::strcmp(a, "--batch") == 0 && i + 1 < argc) {
            std::size_t v = 1;
            if (!parse_u64_strict(argv[++i], v)) { std::cerr << "Invalid --batch\n"; return 1; }
            batch_size = std::max<std::size_t>(1, v);
        } else if (std::strcmp(a, "--width") == 0 && i + 1 < argc) {
            if (!parse_u64_strict(argv[++i], width)) { std::cerr << "Invalid --width\n"; return 1; }
        } else if (std::strcmp(a, "--height") == 0 && i + 1 < argc) {
            if (!parse_u64_strict(argv[++i], height)) { std::cerr << "Invalid --height\n"; return 1; }
        } else if (std::strcmp(a, "--steps") == 0 && i + 1 < argc) {
            if (!parse_u64_strict(argv[++i], steps)) { std::cerr << "Invalid --steps\n"; return 1; }
        } else if (std::strcmp(a, "--cfg") == 0 && i + 1 < argc) {
            if (!parse_f32_strict(argv[++i], cfg_scale)) { std::cerr << "Invalid --cfg\n"; return 1; }
        } else if (std::strcmp(a, "--strength") == 0 && i + 1 < argc) {
            if (!parse_f32_strict(argv[++i], strength)) { std::cerr << "Invalid --strength\n"; return 1; }
        } else if (std::strcmp(a, "--seed") == 0 && i + 1 < argc) {
            std::size_t sv = 0;
            if (!parse_u64_strict(argv[++i], sv)) { std::cerr << "Invalid --seed\n"; return 1; }
            seed = static_cast<std::uint64_t>(sv);
            sp_cli.seed = seed;
        } else if (std::strcmp(a, "--max-tokens") == 0 && i + 1 < argc) {
            if (!parse_u64_strict(argv[++i], max_new)) { std::cerr << "Invalid --max-tokens\n"; return 1; }
            max_new_explicit = (max_new > 0);
        } else if (std::strcmp(a, "--max-seq") == 0 && i + 1 < argc) {
            if (!parse_u64_strict(argv[++i], max_seq)) { std::cerr << "Invalid --max-seq\n"; return 1; }
        } else if (std::strcmp(a, "--kv-dtype") == 0 && i + 1 < argc) {
            kv_dtype_str = argv[++i];
        } else if (std::strcmp(a, "--temp") == 0 && i + 1 < argc) {
            if (!parse_f32_strict(argv[++i], sp_cli.temperature)) { std::cerr << "Invalid --temp\n"; return 1; }
        } else if (std::strcmp(a, "--top-k") == 0 && i + 1 < argc) {
            if (!parse_u64_strict(argv[++i], sp_cli.top_k)) { std::cerr << "Invalid --top-k\n"; return 1; }
        } else if (std::strcmp(a, "--top-p") == 0 && i + 1 < argc) {
            if (!parse_f32_strict(argv[++i], sp_cli.top_p)) { std::cerr << "Invalid --top-p\n"; return 1; }
        } else if (std::strcmp(a, "--min-p") == 0 && i + 1 < argc) {
            if (!parse_f32_strict(argv[++i], sp_cli.min_p)) { std::cerr << "Invalid --min-p\n"; return 1; }
        } else if (std::strcmp(a, "--repeat-penalty") == 0 && i + 1 < argc) {
            if (!parse_f32_strict(argv[++i], sp_cli.repeat_penalty)) { std::cerr << "Invalid --repeat-penalty\n"; return 1; }
            repeat_penalty_explicit = true;
        } else if (std::strcmp(a, "--repeat-last-n") == 0 && i + 1 < argc) {
            if (!parse_u64_strict(argv[++i], sp_cli.repeat_last_n)) { std::cerr << "Invalid --repeat-last-n\n"; return 1; }
        } else if (std::strcmp(a, "--presence-penalty") == 0 && i + 1 < argc) {
            if (!parse_f32_strict(argv[++i], sp_cli.presence_penalty)) { std::cerr << "Invalid --presence-penalty\n"; return 1; }
        } else if (std::strcmp(a, "--frequency-penalty") == 0 && i + 1 < argc) {
            if (!parse_f32_strict(argv[++i], sp_cli.frequency_penalty)) { std::cerr << "Invalid --frequency-penalty\n"; return 1; }
        } else if (std::strcmp(a, "--hw-cpu") == 0) {
            hw_flag_seen = true;
            hw_mask_cli |= drex::hal::kMaskCPU;
        } else if (std::strcmp(a, "--hw-gpu") == 0) {
            hw_flag_seen = true;
            hw_mask_cli |= drex::hal::kMaskGPU;
        } else if (std::strcmp(a, "--hw-npu") == 0) {
            hw_flag_seen = true;
            hw_mask_cli |= drex::hal::kMaskNPU;
        } else if (std::strcmp(a, "--hw-all") == 0) {
            hw_flag_seen = true;
            hw_mask_cli = drex::hal::kMaskAll;
        } else if (std::strcmp(a, "--hw") == 0 && i + 1 < argc) {
            hw_flag_seen = true;
            hw_mask_cli |= drex::hal::parse_hw_mask(argv[++i]);
        } else if (std::strcmp(a, "--tune") == 0 && i + 1 < argc) {
            tune_cli = drex::strategy::parse_tune_mode(argv[++i]);
            if (!tune_cli) { std::cerr << "Invalid --tune (auto|quick|deep|verify|off|offline)\n"; return 1; }
        } else if (std::strcmp(a, "--prepare-only") == 0) {
            prepare_only = true;
        } else if (std::strcmp(a, "--prepare-lengths") == 0 && i + 1 < argc) {
            std::istringstream list(argv[++i]);
            std::string field;
            while (std::getline(list, field, ',')) {
                std::size_t n = 0;
                const auto parsed = std::from_chars(field.data(), field.data()+field.size(), n);
                if (parsed.ec != std::errc{} || parsed.ptr != field.data()+field.size() || !n) {
                    std::cerr << "Invalid preparation length\n"; return 1;
                }
                tuning.prepare_lengths.push_back(n);
            }
            prepare_only = true;
        } else if (std::strcmp(a, "--tune-budget") == 0 && i + 1 < argc) {
            tuning.startup_budget_s = std::atof(argv[++i]);
            if (!(tuning.startup_budget_s > 0.0)) { std::cerr << "Invalid --tune-budget (seconds > 0)\n"; return 1; }
        } else if (std::strcmp(a, "--strategy-cache") == 0 && i + 1 < argc) {
            tuning.cache_dir = argv[++i];
        } else if (std::strcmp(a, "--show-strategy") == 0) {
            show_strategy = true;
        } else if (std::strcmp(a, "--strategy-report") == 0 && i + 1 < argc) {
            strategy_report_path = argv[++i];
        } else if (std::strcmp(a, "--no-hetero") == 0) {
            hw_flag_seen = true;
            hw_mask_cli = drex::hal::kMaskCPU;
        } else {
            std::cerr << "Unknown or incomplete option: " << a << "\n";
            print_usage();
            return 1;
        }
    }

    if (mode == "report") {
        report.model = model_dir;
        report.profile = fs::exists(profile_path) ? fs::path(profile_path) : fs::path{};
        if (out_given) report.out = out_image_path;
        return drex_report::run(report);
    }

    if (model_dir.empty() && dit_path.empty() && mode != "chat" && mode != "bench") {
        print_usage();
        return 1;
    }

    auto resolve_max_new = [&](std::size_t prompt_len, std::size_t model_max_pos) -> std::size_t {
        const std::size_t cap = (model_max_pos > 0) ? std::min(max_seq, model_max_pos) : max_seq;
        const std::size_t avail = (cap > prompt_len) ? (cap - prompt_len) : 1;
        if (max_new_explicit && max_new > 0) return std::min(max_new, avail);
        return avail;
    };

    // Auto-pick first local GGUF model if launching --mode chat / --mode bench without --model
    if (model_dir.empty() && (mode == "chat" || mode == "bench")) {
        auto found = discover_local_models(fs::current_path());
        if (!found.empty()) {
            model_dir = found.front().string();
        }
    }

    // Auto-detect image generation vs LLM mode if --mode auto
    if (mode == "auto") {
        if (!dit_path.empty() || (!model_dir.empty() && fs::exists(fs::path(model_dir) / "transformer"))) {
            mode = image_paths.empty() ? "t2i" : "edit";
        } else {
            mode = "llm";
        }
    }

    const fs::path helper_script = find_helper_script(argv[0]);
    const std::uint8_t eff_hw_mask = hw_flag_seen ? (hw_mask_cli ? hw_mask_cli : drex::hal::kMaskCPU) : drex::hal::kMaskAll;
    drex::RuntimeOptions opts;
    opts.hw_profile_path = profile_path;
    opts.max_seq_len     = max_seq;
    opts.max_batch_size  = batch_size;
    opts.hw_mask         = eff_hw_mask;
    opts.enable_hetero   = (eff_hw_mask != drex::hal::kMaskCPU);
    if (prepare_only) {
        if (tune_cli && *tune_cli != drex::strategy::TuneMode::Deep) {
            std::cerr << "Preparation requires deep tuning\n"; return 1;
        }
        tune_cli = drex::strategy::TuneMode::Deep;
        if (tuning.prepare_lengths.empty()) tuning.prepare_lengths.push_back(tuning.prompt_tokens);
    }
    opts.tune            = tune_cli;
    opts.speculate       = speculative.value_or(mode != "bench"); // the benchmark measures the model, not how repetitive its text is
    opts.tuning          = tuning;
    // After a model is loaded: what was chosen, and optionally the full evidence as JSON
    const auto report_strategy = [&](const drex::DrexRuntime& rt) {
        if (show_strategy || tune_cli) std::cout << "[Strategy] " << rt.strategy_summary() << "\n";
        if (const auto* s = rt.strategy(); s && (show_strategy || tune_cli)) {
            std::cout << "[Strategy] " << s->report().note;
            if (s->report().measured) std::cout << " (" << std::fixed << std::setprecision(1) << s->report().seconds << " s)";
            std::cout << "\n";
        }
        if (strategy_report_path.empty()) return true;
        std::ofstream f(strategy_report_path, std::ios::binary);
        f << rt.strategy_report() << "\n";
        f.flush();
        if (!f) std::cerr << "Cannot write " << strategy_report_path << "\n";
        return static_cast<bool>(f);
    };
    if (!kv_dtype_str.empty()) opts.kv_dtype = drex::parse_kv_dtype(kv_dtype_str);
    if (pack_b_cli >= 0) opts.pack_b = (pack_b_cli != 0);
    if (!quant_str.empty()) {
        std::string ql = quant_str;
        for (char& c : ql) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        opts.runtime_quant = drex::parse_weight_format(ql);
    }

    // ========================================================================
    // IMAGE GENERATION MODES: Text-to-Image (t2i), Image-to-Image (i2i), OmniEdit (edit)
    // ========================================================================
    if (mode == "t2i" || mode == "i2i" || mode == "edit") {
        drex::QwenImagePipeline pipe(opts);
        const auto& hw = pipe.hw_profile();
        std::cout << "[DREX v3 Image] CPU: " << hw.cpu_model << " | ISA: " << drex::isa_name(hw.best_isa)
                  << " | Cores: " << hw.physical_cores << " (" << hw.p_core_count << "P/" << hw.e_core_count << "E)\n";

        drex::Status load_st;
        if (!dit_path.empty()) {
            fs::path dcfg_p = !dit_cfg_path.empty() ? fs::path(dit_cfg_path)
                                                    : (fs::path(dit_path).parent_path() / "config.json");
            auto dcfg = drex::QwenImageDiTConfig::from_json_file(dcfg_p);
            if (!dcfg) {
                std::cerr << "[DREX v3 Image] DiT config error: " << dcfg.error().message << "\n";
                return 1;
            }
            drex::VaeConfig vcfg;
            load_st = pipe.load_components(*dcfg, dit_path, vcfg, vae_path, te_path);
        } else {
            load_st = pipe.load_pipeline(model_dir);
        }
        if (!load_st) {
            std::cerr << "[DREX v3 Image] Pipeline load failed: " << load_st.error().message << "\n";
            return 1;
        }

        drex::ImageGenRequest req;
        if (mode == "t2i")       req.mode = drex::ImageMode::TextToImage;
        else if (mode == "i2i")  req.mode = drex::ImageMode::ImageToImage;
        else                     req.mode = drex::ImageMode::OmniEdit;

        req.width               = width;
        req.height              = height;
        req.num_inference_steps = steps;
        req.batch_size          = batch_size;
        req.true_cfg_scale      = cfg_scale;
        req.strength            = strength;
        req.seed                = seed;

        if (!pipe.vae() || !pipe.vae()->valid()) {
            std::cerr << "[DREX Image] Invalid or uninitialized VAE\n";
            return 1;
        }
        // Load input / reference image(s)
        const std::size_t want_ch = pipe.vae()->config().in_channels;
        for (const auto& ip : image_paths) {
            auto img = drex::ImageBuffer::load_any(ip, want_ch, get_python_exe());
            if (!img) {
                std::cerr << "[DREX v3 Image] Failed to load image " << ip << ": " << img.error().message << "\n";
                return 1;
            }
            req.images.push_back(std::move(*img));
        }

        // Resolve tokenizer path
        if (tokenizer_path.empty()) {
            if (!model_dir.empty() && fs::exists(fs::path(model_dir) / "tokenizer")) {
                tokenizer_path = (fs::path(model_dir) / "tokenizer").string();
            } else if (!te_path.empty()) {
                tokenizer_path = te_path;
            } else {
                tokenizer_path = model_dir;
            }
        }

        // Tokenize positive & negative prompts
        if (!tokens_csv.empty()) {
            req.prompt_tokens = parse_tokens_csv(tokens_csv);
        } else {
            if (prompt_text.empty()) prompt_text = " ";
            std::size_t vis_toks = 0;
            if (req.mode == drex::ImageMode::OmniEdit && !req.images.empty()) {
                // Estimate merged visual tokens for first reference image
                std::size_t gh = std::max<std::size_t>(2, (req.images[0].height / 14 / 2) * 2);
                std::size_t gw = std::max<std::size_t>(2, (req.images[0].width  / 14 / 2) * 2);
                vis_toks = (gh / 2) * (gw / 2);
            }
            auto ids = tokenize_with_python(get_python_exe(), helper_script, tokenizer_path, prompt_text, false, vis_toks);
            if (!ids) {
                std::cerr << "[DREX Image] " << ids.error().message << "\n";
                return 1;
            }
            req.prompt_tokens = std::move(*ids);
        }

        if (cfg_scale > 1.0001f) {
            if (!neg_tokens_csv.empty()) {
                req.negative_prompt_tokens = parse_tokens_csv(neg_tokens_csv);
            } else {
                // Note: Qwen-Image-2.1 requires non-empty negative prompt (e.g. " ") to keep True CFG active!
                std::string np = neg_prompt_set ? neg_prompt_text : std::string(" ");
                if (!np.empty()) {
                    auto nids = tokenize_with_python(get_python_exe(), helper_script, tokenizer_path, np, false, 0);
                    if (nids) req.negative_prompt_tokens = std::move(*nids);
                }
            }
        }

        req.on_step = [](std::size_t s, std::size_t total, double ms) {
            std::cout << "  [Step " << s << "/" << total << "] " << ms << " ms\n" << std::flush;
        };

        std::cout << "[DREX v3 Image] Running mode=" << mode << " (" << width << "x" << height
                  << ", batch=" << batch_size << ", steps=" << steps << ", cfg=" << cfg_scale << ")...\n";
        drex::ImageGenStats stats;
        auto out_imgs = pipe.generate_batch(req, &stats);
        if (!out_imgs) {
            std::cerr << "[DREX v3 Image] Generation error: " << out_imgs.error().message << "\n";
            return 1;
        }

        for (std::size_t b = 0; b < out_imgs->size(); ++b) {
            fs::path op(out_image_path);
            fs::path numbered = op.has_parent_path()
                ? (op.parent_path() / (op.stem().string() + "_" + std::to_string(b) + op.extension().string()))
                : fs::path(op.stem().string() + "_" + std::to_string(b) + op.extension().string());
            std::string save_p = (out_imgs->size() == 1) ? out_image_path : numbered.string();
            auto save_st = (*out_imgs)[b].save_any(save_p, get_python_exe());
            if (!save_st) {
                std::cerr << "[DREX Image] Save error: " << save_st.error().message << "\n";
                return 1;
            }
            std::cout << "[DREX Image] Saved -> " << save_p << "\n";
        }
        std::cout << "  Cond Encode : " << stats.cond_encode_ms << " ms\n"
                  << "  VAE Encode  : " << stats.vae_encode_ms << " ms\n"
                  << "  Prefix KV   : " << stats.prefix_kv_ms << " ms (cached once across all " << stats.steps_executed << " steps!)\n"
                  << "  DiT Denoise : " << stats.denoise_ms << " ms (" << stats.steps_executed << " steps)\n"
                  << "  VAE Decode  : " << stats.vae_decode_ms << " ms\n";
        return 0;
    }

    // ========================================================================
    // INTERACTIVE CHAT & BENCHMARK MODE (--mode chat / --mode bench)
    // ========================================================================
    if (mode == "chat" || mode == "bench") {
        auto local_models = discover_local_models(fs::current_path());
        if (model_dir.empty()) {
            std::cerr << "[DREX v" DREX_VERSION_STRING "] No local .gguf model found. Pass --model <path/to/model.gguf>\n";
            return 1;
        }

        auto rt = std::make_unique<drex::DrexRuntime>(opts);
        drex::BpeTokenizer tok;

        auto load_active_model = [&](const std::string& path) -> bool {
            std::cout << "[DREX v" DREX_VERSION_STRING "] Loading model: " << path << " ..." << std::flush;
            auto t0 = std::chrono::steady_clock::now();
            auto st = rt->load_model(path);
            auto t1 = std::chrono::steady_clock::now();
            if (!st) {
                std::cerr << "\n[DREX v" DREX_VERSION_STRING "] Load failed: " << st.error().message << "\n";
                return false;
            }
            double load_s = std::chrono::duration<double>(t1 - t0).count();
            std::cout << " done (" << std::fixed << std::setprecision(2) << load_s << " s)\n";
            if (load_native_tokenizer(tok, path, tokenizer_path)) {
                std::cout << "[DREX v" DREX_VERSION_STRING "] Native C++ BPE tokenizer loaded (" << tok.vocab_size() << " tokens, zero Python!)\n";
            } else {
                std::cout << "[DREX v" DREX_VERSION_STRING "] Warning: native tokenizer not found; will fall back to raw/Python mode.\n";
            }
            model_dir = path;
            (void)report_strategy(*rt);
            return true;
        };

        if (!load_active_model(model_dir)) return 1;
        if (!draft_model_path.empty()) (void)rt->load_draft_model(draft_model_path);

        print_peak_telemetry(*rt, opts, model_dir);

        if (mode == "bench") {
            const std::size_t bench_tok = (max_new_explicit && max_new > 0) ? max_new : 64;
            run_benchmark_suite(*rt, tok, bench_tok, sp_cli, parse_tokens_csv(tokens_csv)); // --tokens replaces the default prompt
            return 0;
        }

        print_chat_help();
        // Interactive chat defaults to mild repeat_penalty=1.1 (matching Qwen/llama.cpp chat defaults)
        // so small quantized models don't enter infinite greedy loops when max-tokens is dynamic.
        if (!repeat_penalty_explicit && sp_cli.repeat_penalty <= 1.0001f) {
            sp_cli.repeat_penalty = 1.1f;
        }
        std::vector<std::pair<std::string, std::string>> history; // (user, assistant)
        std::string line;

        while (true) {
            std::cout << "You > " << std::flush;
            if (!std::getline(std::cin, line)) break;
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
            if (line.empty()) continue;

            if (line == "/exit" || line == "/quit") break;
            if (line == "/help") { print_chat_help(); continue; }
            if (line == "/peak") { print_peak_telemetry(*rt, opts, model_dir); continue; }
            if (line == "/clear") { history.clear(); rt->reset(); std::cout << "[Chat history & KV cache cleared]\n"; continue; }
            if (line == "/models") {
                local_models = discover_local_models(fs::current_path());
                std::cout << "\n--- Local Models (" << local_models.size() << ") ---\n";
                for (std::size_t idx = 0; idx < local_models.size(); ++idx) {
                    std::error_code ec;
                    double mb = static_cast<double>(fs::file_size(local_models[idx], ec)) / (1024.0 * 1024.0);
                    std::cout << "  [" << idx << "] " << local_models[idx].string()
                              << " (" << std::fixed << std::setprecision(1) << mb << " MB)\n";
                }
                std::cout << "Use `/load <index>` or `/load <path>` to switch.\n\n";
                continue;
            }
            if (line.rfind("/load ", 0) == 0) {
                std::string arg = line.substr(6);
                while (!arg.empty() && arg.front() == ' ') arg.erase(arg.begin());
                std::string target = arg;
                bool is_num = !arg.empty() && std::all_of(arg.begin(), arg.end(), [](unsigned char c){ return std::isdigit(c) != 0; });
                if (is_num) {
                    std::size_t idx = std::stoull(arg);
                    if (idx < local_models.size()) target = local_models[idx].string();
                }
                history.clear();
                load_active_model(target);
                continue;
            }
            if (line == "/bench" || line.rfind("/bench ", 0) == 0) {
                std::size_t n_tok = (max_new_explicit && max_new > 0) ? max_new : 64;
                if (line.size() > 7) {
                    try { n_tok = std::max<std::size_t>(8, std::stoull(line.substr(7))); } catch (...) {}
                }
                run_benchmark_suite(*rt, tok, n_tok, sp_cli);
                continue;
            }
            if (line.rfind("/tune ", 0) == 0) {
                const auto m = drex::strategy::parse_tune_mode(line.substr(6));
                if (!m) { std::cout << "[Usage: /tune, or /tune auto|quick|deep|verify|off|offline]\n"; continue; }
                std::cout << "[Tuning the execution strategy of this model...]\n" << std::flush;
                history.clear(); // the KV cache is dropped
                if (auto st = rt->tune(*m); !st) std::cerr << "[TUNE] " << st.error().message << "\n";
                std::cout << "[Strategy] " << rt->strategy_summary() << "\n";
                if (const auto* s = rt->strategy()) std::cout << "[Strategy] " << s->report().note << "\n";
                continue;
            }
            if (line == "/tune") {
                if (run_auto_tune_probe(argv[0], profile_path)) {
                    rt = std::make_unique<drex::DrexRuntime>(opts);
                    history.clear();
                    load_active_model(model_dir);
                    if (!draft_model_path.empty()) (void)rt->load_draft_model(draft_model_path);
                    print_peak_telemetry(*rt, opts, model_dir);
                }
                continue;
            }
            if (line.rfind("/hw ", 0) == 0) {
                std::uint8_t m = drex::hal::parse_hw_mask(line.substr(4));
                opts.hw_mask = m;
                opts.enable_hetero = (m != drex::hal::kMaskCPU);
                rt->set_hw_mask(m);
                print_peak_telemetry(*rt, opts, model_dir);
                continue;
            }
            if (line == "/hetero on" || line == "/hetero off") {
                std::uint8_t m = (line == "/hetero on") ? drex::hal::kMaskAll : drex::hal::kMaskCPU;
                opts.hw_mask = m;
                opts.enable_hetero = (m != drex::hal::kMaskCPU);
                rt->set_hw_mask(m);
                print_peak_telemetry(*rt, opts, model_dir);
                continue;
            }
            if (line == "/spec on" || line == "/spec off") {
                speculative = (line == "/spec on");
                std::cout << "[Speculative Decoding: " << (*speculative ? "ON" : "OFF") << "]\n";
                continue;
            }
            if (line.rfind("/temp ", 0) == 0) {
                try { sp_cli.temperature = std::stof(line.substr(6)); } catch (...) {}
                std::cout << "[Temperature = " << sp_cli.temperature << "]\n";
                continue;
            }
            if (line.rfind("/rep ", 0) == 0) {
                try { sp_cli.repeat_penalty = std::stof(line.substr(5)); } catch (...) {}
                std::cout << "[Repeat penalty = " << sp_cli.repeat_penalty << "]\n";
                continue;
            }
            if (line == "/max" || line.rfind("/max ", 0) == 0) {
                if (line.size() > 5) {
                    std::string arg = line.substr(5);
                    while (!arg.empty() && arg.front() == ' ') arg.erase(arg.begin());
                    if (arg == "auto" || arg == "dynamic" || arg == "none" || arg == "0") {
                        max_new_explicit = false;
                        max_new = 0;
                    } else {
                        std::size_t v = 0;
                        if (parse_u64_strict(arg.c_str(), v) && v > 0) {
                            max_new = v;
                            max_new_explicit = true;
                        } else {
                            std::cout << "[Usage: /max <N> or /max auto]\n";
                            continue;
                        }
                    }
                }
                if (max_new_explicit && max_new > 0) {
                    std::cout << "[Max tokens = " << max_new << "]\n";
                } else {
                    std::cout << "[Max tokens = dynamic (until EOS / max-seq=" << max_seq << ")]\n";
                }
                continue;
            }

            // Build multi-turn prompt using the loaded model's native chat template
            std::vector<drex::BpeTokenizer::ChatMessage> msgs;
            msgs.reserve(history.size() * 2 + 1);
            for (const auto& [u, a] : history) {
                msgs.push_back({"user", u});
                msgs.push_back({"assistant", a});
            }
            msgs.push_back({"user", line});
            std::string chat = tok.is_loaded()
                ? tok.format_messages(msgs, "You are dreX_AI, a fast local AI assistant.")
                : line;

            std::vector<std::size_t> prompt_ids;
            if (tok.is_loaded()) {
                prompt_ids = tok.encode(chat);
            } else {
                auto py_ids = tokenize_with_python(get_python_exe(), helper_script, tokenizer_path, line, true, 0);
                if (!py_ids) { std::cerr << "[Error] " << py_ids.error().message << "\n"; continue; }
                prompt_ids = std::move(*py_ids);
            }

            drex::SamplingParams sp = sp_cli;
            sp.seed = seed++;

            std::cout << "\ndreX_AI > " << std::flush;
            drex::BpeTokenizer::StreamDecoder sdec;
            std::string assistant_reply;
            drex::GenerationStats stats;

            auto on_tok = [&](std::size_t id) {
                if (tok.is_loaded()) {
                    if (tok.is_stop_token(id)) return;
                    std::string piece = sdec.push(tok, id);
                    if (!piece.empty()) {
                        std::cout << piece << std::flush;
                        assistant_reply += piece;
                    }
                } else {
                    std::cout << id << " " << std::flush;
                }
            };

            const std::size_t model_max_pos = rt->model() ? rt->model()->config().max_position_embeddings : max_seq;
            const std::size_t eff_max_new = resolve_max_new(prompt_ids.size(), model_max_pos);

            auto gen = speculative
                ? rt->generate_speculative(prompt_ids, eff_max_new, sp, drex::SpeculativeParams{*speculative, draft_k}, on_tok, &stats)
                : rt->generate(prompt_ids, eff_max_new, sp, on_tok, &stats);

            std::string tail = sdec.flush();
            if (!tail.empty()) {
                std::cout << tail << std::flush;
                assistant_reply += tail;
            }
            std::cout << "\n";

            if (!gen) {
                std::cerr << "[Error] " << gen.error().message << "\n";
                continue;
            }
            if (!assistant_reply.empty()) {
                history.emplace_back(line, assistant_reply);
                if (history.size() > 8) history.erase(history.begin());
            }

            std::cout << std::fixed << std::setprecision(1)
                      << "  [TTFT: " << stats.prefill_ms << " ms (" << stats.prefill_tok_per_sec() << " tok/s)"
                      << " | Decode: " << stats.decode_tok_per_sec() << " tok/s"
                      << " (" << stats.generated_tokens << " tok in " << stats.decode_ms << " ms)]\n\n";
        }
        return 0;
    }

    // ========================================================================
    // LLM / VLM CHAT MODE
    // ========================================================================
    drex::DrexRuntime rt(opts);
    const auto& hw = rt.hw_profile();
    std::cout << "[DREX v3] CPU: " << hw.cpu_model << " | ISA: " << drex::isa_name(hw.best_isa) << " (engine: " << drex::compiled_isa() << ")"
              << " | Cores: " << hw.physical_cores << " (" << hw.p_core_count << "P/" << hw.e_core_count << "E)"
              << " | Tiles: " << hw.tile_mc << "x" << hw.tile_nc << "x" << hw.tile_kc << "\n";

    auto st = rt.load_model(model_dir);
    if (!st) {
        std::cerr << "[DREX v3] Load failed: " << st.error().message << "\n";
        return 1;
    }
    if (!report_strategy(rt)) return 1;
    if (prepare_only) return 0;

    if (!draft_model_path.empty()) {
        auto dst = rt.load_draft_model(draft_model_path);
        if (!dst) {
            std::cerr << "[DREX v3] Draft model load failed: " << dst.error().message << "\n";
            return 1;
        }
    }

    if (tokenizer_path.empty()) {
        fs::path mp(model_dir);
        if (fs::is_regular_file(mp)) {
            tokenizer_path = mp.parent_path().empty() ? "." : mp.parent_path().string();
        } else {
            tokenizer_path = model_dir;
        }
    }

    // Optional VLM image patch extraction if --image was provided in LLM mode
    drex::aligned_vector<drex::bf16> vlm_patches;
    std::array<std::size_t, 3> vlm_grid{0, 0, 0};
    std::size_t vlm_vis_tokens = 0;

    if (!image_paths.empty() && rt.model()->config().vision.enabled) {
        const auto& vc = rt.model()->config().vision;
        auto img = drex::ImageBuffer::load_any(image_paths[0], vc.in_channels, get_python_exe());
        if (!img) {
            std::cerr << "[DREX v3] Image load failed: " << img.error().message << "\n";
            return 1;
        }
        std::size_t gh = std::max<std::size_t>(vc.spatial_merge_size, (img->height / vc.patch_size / vc.spatial_merge_size) * vc.spatial_merge_size);
        std::size_t gw = std::max<std::size_t>(vc.spatial_merge_size, (img->width  / vc.patch_size / vc.spatial_merge_size) * vc.spatial_merge_size);
        drex::ImageBuffer resized = img->resize(gh * vc.patch_size, gw * vc.patch_size);
        std::size_t pvol = vc.patch_volume();
        vlm_patches.resize(gh * gw * pvol);
        for (std::size_t py = 0; py < gh; ++py) {
            for (std::size_t px = 0; px < gw; ++px) {
                drex::bf16* dst = vlm_patches.data() + (py * gw + px) * pvol;
                std::size_t idx = 0;
                for (std::size_t c = 0; c < vc.in_channels; ++c) {
                    const float* ch_p = resized.data.data() + c * resized.height * resized.width;
                    for (std::size_t t = 0; t < vc.temporal_patch_size; ++t)
                        for (std::size_t y = 0; y < vc.patch_size; ++y)
                            for (std::size_t x = 0; x < vc.patch_size; ++x)
                                dst[idx++] = drex::bf16::from_float(ch_p[(py * vc.patch_size + y) * resized.width + (px * vc.patch_size + x)]);
                }
            }
        }
        vlm_grid = {1, gh, gw};
        vlm_vis_tokens = (gh / vc.spatial_merge_size) * (gw / vc.spatial_merge_size);
    }

    drex::BpeTokenizer native_tok;
    const bool has_native_tok = load_native_tokenizer(native_tok, model_dir, tokenizer_path);

    std::vector<std::size_t> prompt;
    if (!tokens_csv.empty()) {
        prompt = parse_tokens_csv(tokens_csv);
    } else if (!prompt_text.empty()) {
        if (has_native_tok && vlm_vis_tokens == 0) {
            prompt = native_tok.encode(native_tok.format_chat(prompt_text));
        } else {
            auto ids = tokenize_with_python(get_python_exe(), helper_script, tokenizer_path, prompt_text, true, vlm_vis_tokens);
            if (!ids) {
                std::cerr << "[DREX] " << ids.error().message << "\n";
                return 1;
            }
            prompt = std::move(*ids);
        }
    } else {
        prompt = parse_tokens_csv("151644,8948,198,2610,525,264,10950,17847,13,151645,198,151644,872,198,9707,151645,198,151644,77091,198");
    }

    auto print_decoded = [&](const std::vector<std::size_t>& ids) {
        if (has_native_tok) {
            drex::BpeTokenizer::StreamDecoder dec;
            std::string out;
            for (std::size_t id : ids) {
                if (native_tok.is_stop_token(id)) break;
                out += dec.push(native_tok, id);
            }
            out += dec.flush();
            std::cout << "\n[DREX] Response:\n" << out << "\n";
        } else {
            decode_with_python(get_python_exe(), helper_script, tokenizer_path, ids);
        }
    };

    drex::SamplingParams sp = sp_cli;
    sp.seed = seed;

    const std::size_t model_max_pos = rt.model() ? rt.model()->config().max_position_embeddings : max_seq;
    const std::size_t eff_max_new = resolve_max_new(prompt.size(), model_max_pos);

    if (!vlm_patches.empty()) {
        auto first = rt.prefill_multimodal(
            prompt,
            drex::mdspan2d<const drex::bf16>(vlm_patches.data(), vlm_grid[1] * vlm_grid[2], rt.model()->config().vision.patch_volume()),
            vlm_grid, sp);
        if (!first) {
            std::cerr << "[DREX] Multimodal prefill error: " << first.error().message << "\n";
            return 1;
        }
        std::vector<std::size_t> gen_ids = {*first};
        std::size_t tok = *first;
        while (gen_ids.size() < eff_max_new && !rt.model()->is_eos(tok)) {
            auto nxt = rt.decode_next(tok, sp);
            if (!nxt) break;
            tok = *nxt;
            gen_ids.push_back(tok);
        }
        if (!prompt_text.empty()) print_decoded(gen_ids);
        return 0;
    }

    drex::GenerationStats stats;
    if (batch_size > 1) {
        std::vector<std::span<const std::size_t>> batch_prompts(batch_size, prompt);
        auto bgen = rt.generate_batch(batch_prompts, eff_max_new, sp, &stats);
        if (!bgen) {
            std::cerr << "[DREX] Batched generation error: " << bgen.error().message << "\n";
            return 1;
        }
        std::cout << "[DREX] Batch (" << batch_size << ") Sample[0] tokens: ";
        for (std::size_t id : (*bgen)[0]) std::cout << id << " ";
        std::cout << "\n";
        if (!prompt_text.empty()) {
            print_decoded((*bgen)[0]);
        }
    } else {
        std::cout << "[DREX] Generated token IDs: ";
        auto on_tok = [](std::size_t id) { std::cout << id << " " << std::flush; };
        drex::Result<std::vector<std::size_t>> gen = speculative
            ? rt.generate_speculative(prompt, eff_max_new, sp, drex::SpeculativeParams{*speculative, draft_k}, on_tok, &stats)
            : rt.generate(prompt, eff_max_new, sp, on_tok, &stats);
        std::cout << "\n";

        if (!gen) {
            std::cerr << "[DREX] Generation error: " << gen.error().message << "\n";
            return 1;
        }
        if (!prompt_text.empty()) {
            print_decoded(*gen);
        }
    }

    std::cout << "[DREX] Prefill: " << stats.prompt_tokens << " tok in " << stats.prefill_ms
              << " ms (" << stats.prefill_tok_per_sec() << " tok/s)\n";
    std::cout << "[DREX] Decode : " << stats.generated_tokens << " tok in " << stats.decode_ms
              << " ms (" << stats.decode_tok_per_sec() << " tok/s)";
    if (stats.draft_proposed > 0) {
        std::cout << " | Speculative accepted: " << stats.draft_accepted << "/" << stats.draft_proposed
                  << " (" << (stats.acceptance_rate() * 100.0) << "% across " << stats.verify_steps << " batch steps)";
    }
    std::cout << "\n";
    return 0;
}
