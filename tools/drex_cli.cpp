#include "drex/components/image_io.hpp"
#include "drex/models/qwen_image.hpp"
#include "drex/runtime/runtime.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string normalize_exe_path(std::string exe) {
#if defined(_WIN32)
    std::replace(exe.begin(), exe.end(), '/', '\\');
#endif
    return exe;
}

std::string detect_python_exe() {
    for (const char* cand : {".\\env\\Scripts\\python.exe", "python", "python3", "C:\\Python310\\python.exe"}) {
        std::string cmd = std::string(cand) + " --version >nul 2>&1";
#if !defined(_WIN32)
        cmd = std::string(cand) + " --version >/dev/null 2>&1";
#endif
        if (std::system(cmd.c_str()) == 0) return cand;
    }
    return "python3";
}

fs::path find_helper_script(const char* argv0) {
    fs::path exe_dir = fs::absolute(fs::path(argv0)).parent_path();
    for (const auto& cand : {
             exe_dir / "scripts" / "drex_io_helper.py",
             exe_dir.parent_path() / "scripts" / "drex_io_helper.py",
             fs::current_path() / "scripts" / "drex_io_helper.py",
             fs::current_path() / "drex_v3" / "scripts" / "drex_io_helper.py"}) {
        if (fs::exists(cand)) return cand;
    }
    return fs::path("scripts/drex_io_helper.py");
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
    fs::path tmp_in  = fs::temp_directory_path() / "drex_v3_prompt_in.txt";
    fs::path tmp_out = fs::temp_directory_path() / "drex_v3_prompt_ids.txt";
    {
        std::ofstream pf(tmp_in, std::ios::binary);
        pf.write(prompt_text.data(), static_cast<std::streamsize>(prompt_text.size()));
    }
    std::ostringstream cmd;
    cmd << python_exe << " \"" << helper_script.string() << "\" encode-prompt"
        << " --tokenizer \"" << tokenizer_path << "\""
        << " --prompt-file \"" << tmp_in.string() << "\""
        << " --output \"" << tmp_out.string() << "\""
        << " --num-vis-tokens " << num_vis_tokens;
    if (chat_template) cmd << " --chat";

    int rc = std::system(cmd.str().c_str());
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
    cmd << python_exe << " \"" << helper_script.string() << "\" decode-tokens"
        << " --tokenizer \"" << tokenizer_path << "\""
        << " --tokens \"" << csv.str() << "\"";
    std::cout << "\n[DREX v3] Response:\n";
    (void)std::system(cmd.str().c_str());
}

void print_usage() {
    std::cerr <<
        "DREX v3 Unified CLI — Ultra-Fast CPU Inference (LLM / VLM / Qwen-Image-2.1)\n"
        "==========================================================================\n"
        "Modes:\n"
        "  --mode t2i   : Text-to-Image        (Qwen-Image-2.1)\n"
        "  --mode i2i   : Image-to-Image       (Qwen-Image-2.1, uses --image & --strength)\n"
        "  --mode edit  : Image+Text-to-Image  (Qwen-Image-2.1 Omni Edit, 1..N --image refs)\n"
        "  --mode llm   : Text / VLM Generation (Qwen 2 / 2.5 / 2-VL / 3 / 3.5 / 3.6 / 3.8)\n\n"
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
        "  --speculative            Enable Speculative Decoding (uses --draft-model or N-gram lookup)\n"
        "  --draft-k <K>            Draft tokens per speculative step (default: 4)\n"
        "  --tokens <id1,id2,...>   Raw token IDs (bypasses Python tokenizer)\n"
        "  --max-tokens <N>         Max new tokens to generate (default: 64)\n"
        "  --max-seq <N>            KV cache capacity (default: 2048)\n"
        "  --temp <T>               Sampling temperature (0.0 = greedy argmax)\n";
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
    std::string python_exe   = detect_python_exe();

    std::size_t width   = 512;
    std::size_t height  = 512;
    std::size_t steps   = 20;
    float cfg_scale     = 4.0f;
    float strength      = 0.75f;
    std::uint64_t seed  = 42;

    std::size_t max_new    = 64;
    std::size_t max_seq    = 2048;
    std::size_t batch_size = drex::cfg::kDefaultBatchSize;
    if (const char* eb = std::getenv("DREX_BATCH_SIZE"); eb && eb[0]) {
        int bval = std::atoi(eb);
        if (bval > 0) batch_size = static_cast<std::size_t>(bval);
    }
    int pack_b_cli         = -1; // -1 = inherit from compiled config / env
    float temperature      = 0.0f;
    bool speculative       = false;
    std::size_t draft_k    = 4;
    std::string quant_str;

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
        } else if (std::strcmp(a, "--python") == 0 && i + 1 < argc) {
            python_exe = normalize_exe_path(argv[++i]);
        } else if (std::strcmp(a, "--draft-model") == 0 && i + 1 < argc) {
            draft_model_path = argv[++i];
            speculative = true;
        } else if (std::strcmp(a, "--speculative") == 0) {
            speculative = true;
        } else if (std::strcmp(a, "--draft-k") == 0 && i + 1 < argc) {
            draft_k = std::stoull(argv[++i]);
        } else if ((std::strcmp(a, "--quant") == 0 || std::strcmp(a, "--dtype") == 0) && i + 1 < argc) {
            quant_str = argv[++i];
        } else if (std::strcmp(a, "--pack-b") == 0) {
            pack_b_cli = 1;
        } else if (std::strcmp(a, "--no-pack-b") == 0) {
            pack_b_cli = 0;
        } else if (std::strcmp(a, "--batch") == 0 && i + 1 < argc) {
            batch_size = std::max<std::size_t>(1, std::stoull(argv[++i]));
        } else if (std::strcmp(a, "--width") == 0 && i + 1 < argc) {
            width = std::stoull(argv[++i]);
        } else if (std::strcmp(a, "--height") == 0 && i + 1 < argc) {
            height = std::stoull(argv[++i]);
        } else if (std::strcmp(a, "--steps") == 0 && i + 1 < argc) {
            steps = std::stoull(argv[++i]);
        } else if (std::strcmp(a, "--cfg") == 0 && i + 1 < argc) {
            cfg_scale = std::stof(argv[++i]);
        } else if (std::strcmp(a, "--strength") == 0 && i + 1 < argc) {
            strength = std::stof(argv[++i]);
        } else if (std::strcmp(a, "--seed") == 0 && i + 1 < argc) {
            seed = std::stoull(argv[++i]);
        } else if (std::strcmp(a, "--max-tokens") == 0 && i + 1 < argc) {
            max_new = std::stoull(argv[++i]);
        } else if (std::strcmp(a, "--max-seq") == 0 && i + 1 < argc) {
            max_seq = std::stoull(argv[++i]);
        } else if (std::strcmp(a, "--temp") == 0 && i + 1 < argc) {
            temperature = std::stof(argv[++i]);
        }
    }

    if (model_dir.empty() && dit_path.empty()) {
        print_usage();
        return 1;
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
    drex::RuntimeOptions opts;
    opts.hw_profile_path = profile_path;
    opts.max_seq_len     = max_seq;
    opts.max_batch_size  = batch_size;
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

        // Load input / reference image(s)
        const std::size_t want_ch = pipe.vae()->config().in_channels;
        for (const auto& ip : image_paths) {
            auto img = drex::ImageBuffer::load_any(ip, want_ch, python_exe);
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
            auto ids = tokenize_with_python(python_exe, helper_script, tokenizer_path, prompt_text, false, vis_toks);
            if (!ids) {
                std::cerr << "[DREX v3 Image] " << ids.error().message << "\n";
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
                    auto nids = tokenize_with_python(python_exe, helper_script, tokenizer_path, np, false, 0);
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
            std::string save_p = (out_imgs->size() == 1)
                ? out_image_path
                : (op.stem().string() + "_" + std::to_string(b) + op.extension().string());
            auto save_st = (*out_imgs)[b].save_any(save_p, python_exe);
            if (!save_st) {
                std::cerr << "[DREX v3 Image] Save error: " << save_st.error().message << "\n";
                return 1;
            }
            std::cout << "[DREX v3 Image] Saved -> " << save_p << "\n";
        }
        std::cout << "  Cond Encode : " << stats.cond_encode_ms << " ms\n"
                  << "  VAE Encode  : " << stats.vae_encode_ms << " ms\n"
                  << "  Prefix KV   : " << stats.prefix_kv_ms << " ms (cached once across all " << stats.steps_executed << " steps!)\n"
                  << "  DiT Denoise : " << stats.denoise_ms << " ms (" << stats.steps_executed << " steps)\n"
                  << "  VAE Decode  : " << stats.vae_decode_ms << " ms\n";
        return 0;
    }

    // ========================================================================
    // LLM / VLM CHAT MODE
    // ========================================================================
    drex::DrexRuntime rt(opts);
    const auto& hw = rt.hw_profile();
    std::cout << "[DREX v3] CPU: " << hw.cpu_model << " | ISA: " << drex::isa_name(hw.best_isa)
              << " | Cores: " << hw.physical_cores << " (" << hw.p_core_count << "P/" << hw.e_core_count << "E)"
              << " | Tiles: " << hw.tile_mc << "x" << hw.tile_nc << "x" << hw.tile_kc << "\n";

    auto st = rt.load_model(model_dir);
    if (!st) {
        std::cerr << "[DREX v3] Load failed: " << st.error().message << "\n";
        return 1;
    }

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
        auto img = drex::ImageBuffer::load_any(image_paths[0], vc.in_channels, python_exe);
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

    std::vector<std::size_t> prompt;
    if (!tokens_csv.empty()) {
        prompt = parse_tokens_csv(tokens_csv);
    } else if (!prompt_text.empty()) {
        auto ids = tokenize_with_python(python_exe, helper_script, tokenizer_path, prompt_text, true, vlm_vis_tokens);
        if (!ids) {
            std::cerr << "[DREX v3] " << ids.error().message << "\n";
            return 1;
        }
        prompt = std::move(*ids);
    } else {
        prompt = parse_tokens_csv("151644,8948,198,2610,525,264,10950,17847,13,151645,198,151644,872,198,9707,151645,198,151644,77091,198");
    }

    drex::SamplingParams sp;
    sp.temperature = temperature;
    sp.seed        = seed;

    if (!vlm_patches.empty()) {
        auto first = rt.prefill_multimodal(
            prompt,
            drex::mdspan2d<const drex::bf16>(vlm_patches.data(), vlm_grid[1] * vlm_grid[2], rt.model()->config().vision.patch_volume()),
            vlm_grid, sp);
        if (!first) {
            std::cerr << "[DREX v3] Multimodal prefill error: " << first.error().message << "\n";
            return 1;
        }
        std::vector<std::size_t> gen_ids = {*first};
        std::size_t tok = *first;
        while (gen_ids.size() < max_new && !rt.model()->is_eos(tok)) {
            auto nxt = rt.decode_next(tok, sp);
            if (!nxt) break;
            tok = *nxt;
            gen_ids.push_back(tok);
        }
        if (!prompt_text.empty()) decode_with_python(python_exe, helper_script, tokenizer_path, gen_ids);
        return 0;
    }

    drex::GenerationStats stats;
    if (batch_size > 1) {
        std::vector<std::span<const std::size_t>> batch_prompts(batch_size, prompt);
        auto bgen = rt.generate_batch(batch_prompts, max_new, sp, &stats);
        if (!bgen) {
            std::cerr << "[DREX v3] Batched generation error: " << bgen.error().message << "\n";
            return 1;
        }
        std::cout << "[DREX v3] Batch (" << batch_size << ") Sample[0] tokens: ";
        for (std::size_t id : (*bgen)[0]) std::cout << id << " ";
        std::cout << "\n";
        if (!prompt_text.empty()) {
            decode_with_python(python_exe, helper_script, tokenizer_path, (*bgen)[0]);
        }
    } else {
        std::cout << "[DREX v3] Generated token IDs: ";
        auto on_tok = [](std::size_t id) { std::cout << id << " " << std::flush; };
        drex::Result<std::vector<std::size_t>> gen = speculative
            ? rt.generate_speculative(prompt, max_new, sp, drex::SpeculativeParams{true, draft_k}, on_tok, &stats)
            : rt.generate(prompt, max_new, sp, on_tok, &stats);
        std::cout << "\n";

        if (!gen) {
            std::cerr << "[DREX v3] Generation error: " << gen.error().message << "\n";
            return 1;
        }
        if (!prompt_text.empty()) {
            decode_with_python(python_exe, helper_script, tokenizer_path, *gen);
        }
    }

    std::cout << "[DREX v3] Prefill: " << stats.prompt_tokens << " tok in " << stats.prefill_ms
              << " ms (" << stats.prefill_tok_per_sec() << " tok/s)\n";
    std::cout << "[DREX v3] Decode : " << stats.generated_tokens << " tok in " << stats.decode_ms
              << " ms (" << stats.decode_tok_per_sec() << " tok/s)";
    if (stats.draft_proposed > 0) {
        std::cout << " | Speculative accepted: " << stats.draft_accepted << "/" << stats.draft_proposed
                  << " (" << (stats.acceptance_rate() * 100.0) << "% across " << stats.verify_steps << " batch steps)";
    }
    std::cout << "\n";
    return 0;
}
