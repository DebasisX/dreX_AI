#include "drex/loader/tokenizer/bpe_tokenizer.hpp"
#include "hw_profiler_bridge.hpp"
#include "drex/hal/backend.hpp"
#include "drex/execution/runtime.hpp"

#include <android/log.h>
#include <jni.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#define LOG_TAG "dreX_AI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

namespace fs = std::filesystem;

struct EngineState {
    std::mutex mu;
    std::unique_ptr<drex::DrexRuntime> runtime;
    drex::BpeTokenizer tokenizer;
    std::string loaded_model_path;
    bool peak_mode = false;
    std::size_t max_seq_len = 2048;
    std::atomic<bool> stop_requested{false};
    std::atomic<float> thermal_headroom{1.0f};
};

EngineState& engine() {
    static EngineState s;
    return s;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Convert standard UTF-8 to UTF-16 jstring so emojis / 4-byte UTF-8 never trigger JNI Modified-UTF-8 aborts.
jstring to_jstring(JNIEnv* env, std::string_view utf8) {
    std::vector<jchar> utf16;
    utf16.reserve(utf8.size());
    std::size_t i = 0;
    while (i < utf8.size()) {
        unsigned char c = static_cast<unsigned char>(utf8[i]);
        std::uint32_t cp = 0xFFFD;
        std::size_t adv = 1;
        if (c < 0x80) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < utf8.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(utf8[i + 1]) & 0x3F);
            adv = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < utf8.size()) {
            cp = ((c & 0x0F) << 12) |
                 ((static_cast<unsigned char>(utf8[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(utf8[i + 2]) & 0x3F);
            adv = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < utf8.size()) {
            cp = ((c & 0x07) << 18) |
                 ((static_cast<unsigned char>(utf8[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(utf8[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(utf8[i + 3]) & 0x3F);
            adv = 4;
        }
        i += adv;
        if (cp <= 0xFFFF) {
            if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;
            utf16.push_back(static_cast<jchar>(cp));
        } else if (cp <= 0x10FFFF) {
            cp -= 0x10000;
            utf16.push_back(static_cast<jchar>(0xD800 + (cp >> 10)));
            utf16.push_back(static_cast<jchar>(0xDC00 + (cp & 0x3FF)));
        } else {
            utf16.push_back(static_cast<jchar>(0xFFFD));
        }
    }
    return env->NewString(utf16.data(), static_cast<jsize>(utf16.size()));
}

std::string from_jstring(JNIEnv* env, jstring js) {
    if (!js) return "";
    const jchar* chars = env->GetStringChars(js, nullptr);
    if (!chars) return "";
    const jsize len = env->GetStringLength(js);
    std::string out;
    out.reserve(static_cast<std::size_t>(len));
    for (jsize i = 0; i < len; ++i) {
        std::uint32_t cp = chars[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < len) {
            std::uint32_t lo = chars[i + 1];
            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                ++i;
            } else {
                cp = 0xFFFD;
            }
        } else if (cp >= 0xD800 && cp <= 0xDFFF) {
            cp = 0xFFFD;
        }
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    env->ReleaseStringChars(js, chars);
    return out;
}

std::string build_device_info_json(const drex::HardwareProfile& hw) {
    auto& reg = drex::hal::BackendRegistry::instance();
    reg.discover_all();
    std::string gpu_name = "None detected";
    std::string gpu_backend = "none";
    bool gpu_available = false;
    std::uint32_t gpu_cu = 0;
    std::size_t gpu_mem_mb = 0;
    std::string npu_name = "None detected";
    std::string npu_status = "not_detected";
    bool npu_available = false;
    std::size_t npu_vtcm_kb = 0;

    for (const auto& c : reg.all_caps()) {
        if (c.device_class == drex::hal::DeviceClass::GPU &&
            (c.available || (!gpu_available && c.name.find("not detected") == std::string::npos))) {
            gpu_name      = c.name;
            gpu_backend   = drex::hal::backend_kind_name(c.backend);
            gpu_available = c.available;
            gpu_cu        = c.compute_units;
            gpu_mem_mb    = c.global_mem_mb;
        } else if (c.device_class == drex::hal::DeviceClass::NPU &&
                   (c.available || (!npu_available && c.name.find("not detected") == std::string::npos))) {
            npu_name      = c.name;
            npu_available = c.available;
            npu_vtcm_kb   = c.local_sram_kb;
            npu_status    = c.available ? "active" : (c.driver_ver.empty() ? "detected" : c.driver_ver);
        }
    }

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(2);
    ss << "{"
       << "\"cpuVendor\":\"" << json_escape(hw.cpu_vendor) << "\","
       << "\"cpuModel\":\"" << json_escape(hw.cpu_model) << "\","
       << "\"bestIsa\":\"" << drex::isa_name(hw.best_isa) << "\","
       << "\"physicalCores\":" << hw.physical_cores << ","
       << "\"logicalCores\":" << hw.logical_cores << ","
       << "\"pCores\":" << hw.p_core_count << ","
       << "\"eCores\":" << hw.e_core_count << ","
       << "\"ramMb\":" << hw.ram_mb << ","
       << "\"l1dKb\":" << (hw.l1d_bytes / 1024) << ","
       << "\"l2Kb\":" << (hw.l2_bytes / 1024) << ","
       << "\"l3Kb\":" << (hw.l3_bytes / 1024) << ","
       << "\"hasNeon\":" << (hw.has_neon ? "true" : "false") << ","
       << "\"hasDotProd\":" << (hw.has_neon_dotprod ? "true" : "false") << ","
       << "\"hasI8mm\":" << (hw.has_neon_i8mm ? "true" : "false") << ","
       << "\"hasBf16\":" << (hw.has_neon_bf16 ? "true" : "false") << ","
       << "\"hasSve\":" << (hw.has_sve ? "true" : "false") << ","
       << "\"hasSve2\":" << (hw.has_sve2 ? "true" : "false") << ","
       << "\"gpuName\":\"" << json_escape(gpu_name) << "\","
       << "\"gpuBackend\":\"" << json_escape(gpu_backend) << "\","
       << "\"gpuAvailable\":" << (gpu_available ? "true" : "false") << ","
       << "\"gpuComputeUnits\":" << gpu_cu << ","
       << "\"gpuMemMb\":" << gpu_mem_mb << ","
       << "\"npuName\":\"" << json_escape(npu_name) << "\","
       << "\"npuStatus\":\"" << json_escape(npu_status) << "\","
       << "\"npuAvailable\":" << (npu_available ? "true" : "false") << ","
       << "\"npuVtcmKb\":" << npu_vtcm_kb << ","
       << "\"peakGflops\":" << hw.peak_gflops << ","
       << "\"vnniPeakGflops\":" << hw.vnni_peak_gflops << ","
       << "\"memBwGbps\":" << hw.mem_bw_gbps << ","
       << "\"optimalGemvThreads\":" << hw.optimal_gemv_threads << ","
       << "\"optimalGemmThreads\":" << hw.optimal_gemm_threads << ","
       << "\"gemmMr\":" << hw.gemm_mr << ","
       << "\"gemmNr\":" << hw.gemm_nr << ","
       << "\"gemvNr\":" << hw.gemv_nr << ","
       << "\"kUnroll\":" << hw.k_unroll << ","
       << "\"packB\":" << (hw.pack_b ? "true" : "false") << ","
       << "\"noSleep\":" << (hw.no_sleep ? "true" : "false") << ","
       << "\"machineTier\":\"" << drex::machine_tier_name(hw.machine_tier) << "\""
       << "}";
    return ss.str();
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_drex_ai_engine_DrexNativeEngine_nativeGetDeviceInfo(JNIEnv* env, jobject /*thiz*/) {
    drex::HardwareProfile hw = drex::HardwareProfile::probe_live();
    hw.compute_roofline_metrics();
    return to_jstring(env, build_device_info_json(hw));
}

JNIEXPORT jstring JNICALL
Java_com_drex_ai_engine_DrexNativeEngine_nativeReadProfile(JNIEnv* env, jobject /*thiz*/, jstring jProfilePath) {
    fs::path p(from_jstring(env, jProfilePath));
    if (!fs::exists(p)) return to_jstring(env, "");
    std::ifstream ifs(p);
    if (!ifs) return to_jstring(env, "");
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return to_jstring(env, ss.str());
}

JNIEXPORT jstring JNICALL
Java_com_drex_ai_engine_DrexNativeEngine_nativeRunProfiler(
    JNIEnv* env, jobject /*thiz*/, jstring jProfilePath, jobject callback)
{
    std::string profile_path = from_jstring(env, jProfilePath);
    jmethodID on_progress = nullptr;
    if (callback) {
        jclass cls = env->GetObjectClass(callback);
        if (cls) {
            on_progress = env->GetMethodID(cls, "onProgress", "(ILjava/lang/String;)V");
            env->DeleteLocalRef(cls);
        }
    }

    auto cb = [&](int pct, const std::string& stage) {
        if (callback && on_progress) {
            jstring jstage = to_jstring(env, stage);
            env->CallVoidMethod(callback, on_progress, static_cast<jint>(pct), jstage);
            env->DeleteLocalRef(jstage);
            if (env->ExceptionCheck()) env->ExceptionClear();
        }
    };

    std::string json = drex::run_device_profiler(profile_path, cb);
    return to_jstring(env, json);
}

// Context length when the app passes 0 ("auto"): as long as the model supports, within a KV-cache budget of
// ~12% of physical RAM (capped at 1.5 GiB), between 2048 and 16384 tokens. The KV cache is BF16:
// layers x 2 (K,V) x kv_heads x head_dim x 2 bytes per token.
static std::size_t auto_context_len(const drex::ModelConfig& cfg) {
    const std::size_t kv_per_tok = std::max<std::size_t>(1,
        cfg.num_hidden_layers * 2 * std::max<std::size_t>(1, cfg.num_key_value_heads) * std::max<std::size_t>(1, cfg.head_dim) * 2);
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page  = sysconf(_SC_PAGE_SIZE);
    const std::uint64_t ram = (pages > 0 && page > 0) ? static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(page)
                                                      : (4ull << 30);
    const std::uint64_t budget = std::min<std::uint64_t>(ram / 8, 1536ull << 20);
    std::size_t ctx = static_cast<std::size_t>(budget / kv_per_tok);
    const std::size_t model_max = cfg.max_position_embeddings > 0 ? cfg.max_position_embeddings : 4096;
    ctx = std::min<std::size_t>({ctx, model_max, 16384});
    ctx = std::max<std::size_t>(ctx, std::min<std::size_t>(2048, model_max));
    return ctx / 256 * 256 == 0 ? ctx : ctx / 256 * 256;
}

JNIEXPORT jstring JNICALL
Java_com_drex_ai_engine_DrexNativeEngine_nativeLoadModel(
    JNIEnv* env, jobject /*thiz*/, jstring jModelPath, jstring jProfilePath, jboolean jPeakMode, jint jMaxSeqLen)
{
    std::lock_guard<std::mutex> lock(engine().mu);
    std::string model_path_str   = from_jstring(env, jModelPath);
    std::string profile_path_str = from_jstring(env, jProfilePath);
    bool peak_mode = (jPeakMode == JNI_TRUE);
    std::size_t max_seq = jMaxSeqLen > 128 ? static_cast<std::size_t>(jMaxSeqLen) : 0;  // 0 = auto (below)

    engine().runtime.reset();
    engine().loaded_model_path.clear();

    fs::path model_path(model_path_str);
    if (!fs::exists(model_path)) {
        return to_jstring(env, "{\"ok\":false,\"error\":\"Model file not found on device.\"}");
    }

    // Load tokenizer first from GGUF or tokenizer.json
    bool tok_ok = false;
    if (fs::is_regular_file(model_path) && model_path.extension() == ".gguf") {
        auto garch = drex::GgufArchive::open(model_path, false);
        if (!garch) {
            return to_jstring(env, "{\"ok\":false,\"error\":\"" + json_escape(garch.error().message) + "\"}");
        }
        tok_ok = engine().tokenizer.load_from_gguf(*garch);
        if (max_seq == 0) {
            if (auto c = drex::ModelConfig::from_gguf(*garch)) max_seq = auto_context_len(*c);
        }
        if (!tok_ok && model_path.has_parent_path() && fs::exists(model_path.parent_path() / "tokenizer.json")) {
            tok_ok = engine().tokenizer.load_from_tokenizer_json(model_path.parent_path() / "tokenizer.json");
        }
    } else if (fs::is_directory(model_path)) {
        if (fs::exists(model_path / "tokenizer.json")) {
            tok_ok = engine().tokenizer.load_from_tokenizer_json(model_path / "tokenizer.json");
        }
    }
    if (!tok_ok) {
        return to_jstring(env, "{\"ok\":false,\"error\":\"Failed to load tokenizer from model file.\"}");
    }

    if (max_seq == 0) {
        if (auto c = drex::ModelConfig::from_json_file(model_path / "config.json")) max_seq = auto_context_len(*c);
        else max_seq = 4096;
    }

    drex::RuntimeOptions opts;
    opts.max_seq_len    = max_seq;
    opts.prefetch_mmap  = true;
    opts.max_batch_size = 1;
    opts.enable_hetero  = true;
    opts.hw_mask        = drex::hal::kMaskAll;
    if (peak_mode && !profile_path_str.empty() && fs::exists(profile_path_str)) {
        opts.hw_profile_path = profile_path_str;
    }
    // App-private storage: there is no per-user cache directory on Android
    if (const fs::path dir = fs::path(profile_path_str).parent_path(); !dir.empty()) opts.tuning.cache_dir = dir / "drex_strategies";

    LOGI("Loading model: %s (peak=%d, max_seq=%zu)", model_path_str.c_str(), peak_mode ? 1 : 0, max_seq);
    auto rt = std::make_unique<drex::DrexRuntime>(opts);
    rt->set_thermal_headroom(engine().thermal_headroom.load(std::memory_order_relaxed));
    auto st = rt->load_model(model_path);
    if (!st) {
        LOGE("Load failed: %s", st.error().message.c_str());
        return to_jstring(env, "{\"ok\":false,\"error\":\"" + json_escape(st.error().message) + "\"}");
    }

    const auto& hw = rt->hw_profile();
    const auto& cfg = rt->model()->config();
    const bool eff_pack_b = rt->options().pack_b;
    const std::string placement = rt->placement_summary();
    const std::string strategy = rt->strategy_summary();
    LOGI("Strategy: %s", strategy.c_str());
    engine().runtime = std::move(rt);
    engine().loaded_model_path = model_path_str;
    engine().peak_mode = peak_mode;
    engine().max_seq_len = max_seq;

    std::ostringstream ss;
    ss << "{"
       << "\"ok\":true,"
       << "\"modelName\":\"" << json_escape(model_path.filename().string()) << "\","
       << "\"arch\":\"" << json_escape(cfg.model_type) << "\","
       << "\"vocabSize\":" << engine().tokenizer.vocab_size() << ","
       << "\"isa\":\"" << drex::isa_name(hw.best_isa) << "\","
       << "\"threads\":" << hw.optimal_gemm_threads << ","
       << "\"gemvThreads\":" << hw.optimal_gemv_threads << ","
       << "\"packB\":" << (eff_pack_b ? "true" : "false") << ","
       << "\"peakMode\":" << (peak_mode ? "true" : "false") << ","
       << "\"placement\":\"" << json_escape(placement) << "\","
       << "\"strategy\":\"" << json_escape(strategy) << "\","
       << "\"chatTemplate\":\"" << engine().tokenizer.chat_template_name() << "\","
       << "\"maxSeqLen\":" << max_seq << ",";
    // The checkpoint's own recommended sampling (generation_config.json / GGUF general.sampling.*), if any.
    const auto& gd = cfg.generation;
    ss << "\"generation\":{";
    bool first_g = true;
    auto put = [&](const char* k, double v) { ss << (first_g ? "" : ",") << "\"" << k << "\":" << v; first_g = false; };
    if (gd.temperature >= 0.0f)    put("temperature", gd.temperature);
    if (gd.top_k >= 0)             put("topK", static_cast<double>(gd.top_k));
    if (gd.top_p >= 0.0f)          put("topP", gd.top_p);
    if (gd.min_p >= 0.0f)          put("minP", gd.min_p);
    if (gd.repeat_penalty >= 0.0f) put("repeatPenalty", gd.repeat_penalty);
    if (gd.repeat_last_n >= 0)     put("repeatLastN", static_cast<double>(gd.repeat_last_n));
    ss << "}}";
    return to_jstring(env, ss.str());
}

JNIEXPORT void JNICALL
Java_com_drex_ai_engine_DrexNativeEngine_nativeUnloadModel(JNIEnv* /*env*/, jobject /*thiz*/) {
    std::lock_guard<std::mutex> lock(engine().mu);
    engine().runtime.reset();
    engine().loaded_model_path.clear();
}

JNIEXPORT void JNICALL
Java_com_drex_ai_engine_DrexNativeEngine_nativeStopGeneration(JNIEnv* /*env*/, jobject /*thiz*/) {
    engine().stop_requested.store(true, std::memory_order_relaxed);
}

JNIEXPORT void JNICALL
Java_com_drex_ai_engine_DrexNativeEngine_nativeSetThermalHeadroom(JNIEnv* /*env*/, jobject /*thiz*/, jfloat jHeadroom) {
    const float val = static_cast<float>(jHeadroom);
    engine().thermal_headroom.store(val, std::memory_order_relaxed);
    std::unique_lock<std::mutex> lock(engine().mu, std::try_to_lock);
    if (lock.owns_lock() && engine().runtime) {
        engine().runtime->set_thermal_headroom(val);
    }
}

// Formats a conversation with the loaded model's own chat template (same code the server and tests use),
// so every model family gets its exact prompt format. roles[i] is "user" or "assistant".
JNIEXPORT jstring JNICALL
Java_com_drex_ai_engine_DrexNativeEngine_nativeFormatChat(
    JNIEnv* env, jobject /*thiz*/, jstring jSystem, jobjectArray jRoles, jobjectArray jContents)
{
    std::lock_guard<std::mutex> lock(engine().mu);
    if (!engine().tokenizer.is_loaded()) return to_jstring(env, "");
    std::vector<drex::BpeTokenizer::ChatMessage> msgs;
    const jsize n = (jRoles && jContents) ? std::min(env->GetArrayLength(jRoles), env->GetArrayLength(jContents)) : 0;
    msgs.reserve(static_cast<std::size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        auto jr = static_cast<jstring>(env->GetObjectArrayElement(jRoles, i));
        auto jc = static_cast<jstring>(env->GetObjectArrayElement(jContents, i));
        msgs.push_back({from_jstring(env, jr), from_jstring(env, jc)});
        if (jr) env->DeleteLocalRef(jr);
        if (jc) env->DeleteLocalRef(jc);
    }
    return to_jstring(env, engine().tokenizer.format_messages(msgs, from_jstring(env, jSystem)));
}

JNIEXPORT jstring JNICALL
Java_com_drex_ai_engine_DrexNativeEngine_nativeGenerateChat(
    JNIEnv* env, jobject /*thiz*/, jstring jPrompt, jint jMaxNewTokens, jfloat jTemperature,
    jint jTopK, jfloat jTopP, jfloat jMinP, jfloat jRepeatPenalty, jint jRepeatLastN,
    jfloat jPresencePenalty, jfloat jFrequencyPenalty, jobject callback)
{
    std::lock_guard<std::mutex> lock(engine().mu);
    if (!engine().runtime || !engine().runtime->model() || !engine().tokenizer.is_loaded()) {
        return to_jstring(env, "{\"ok\":false,\"error\":\"No model is currently loaded.\"}");
    }

    std::string prompt = from_jstring(env, jPrompt);
    // jMaxNewTokens <= 0: no reply-length cap; generate until EOS, the user stops, or the context is full.
    std::size_t max_new = jMaxNewTokens > 0 ? static_cast<std::size_t>(jMaxNewTokens) : SIZE_MAX;
    engine().stop_requested.store(false, std::memory_order_relaxed);

    jmethodID on_token = nullptr;
    if (callback) {
        jclass cls = env->GetObjectClass(callback);
        if (cls) {
            on_token = env->GetMethodID(cls, "onToken", "(Ljava/lang/String;)V");
            env->DeleteLocalRef(cls);
        }
    }

    auto tokens = engine().tokenizer.encode(prompt);
    if (tokens.empty()) {
        return to_jstring(env, "{\"ok\":false,\"error\":\"Prompt encoded to 0 tokens.\"}");
    }

    const std::size_t max_seq = engine().max_seq_len;
    if (tokens.size() + 8 >= max_seq) {
        const std::size_t keep = max_seq > 128 ? (max_seq - 128) : (max_seq / 2);
        tokens.erase(tokens.begin(), tokens.end() - static_cast<std::ptrdiff_t>(keep));
    }
    const std::size_t avail = (max_seq > tokens.size() + 1) ? (max_seq - tokens.size() - 1) : 0;
    max_new = std::min(max_new, avail);
    if (max_new == 0) {
        return to_jstring(env, "{\"ok\":false,\"error\":\"Context limit reached.\"}");
    }

    drex::SamplingParams sp;
    sp.temperature       = static_cast<float>(jTemperature);
    if (jTopK > 0) sp.top_k = static_cast<std::size_t>(jTopK);
    if (jTopP > 0.0f && jTopP <= 1.0f) sp.top_p = static_cast<float>(jTopP);
    sp.min_p             = std::clamp(static_cast<float>(jMinP), 0.0f, 1.0f);
    sp.repeat_penalty    = jRepeatPenalty > 0.0f ? static_cast<float>(jRepeatPenalty) : 1.0f;
    if (jRepeatLastN > 0) sp.repeat_last_n = static_cast<std::size_t>(jRepeatLastN);
    sp.presence_penalty  = static_cast<float>(jPresencePenalty);
    sp.frequency_penalty = static_cast<float>(jFrequencyPenalty);
    // Fresh seed per reply, so regenerating the same prompt does not give the same sample every time.
    sp.seed = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());

    auto* rt = engine().runtime.get();
    rt->set_thermal_headroom(engine().thermal_headroom.load(std::memory_order_relaxed));
    rt->reset();

    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    auto first = rt->prefill(tokens, sp);
    auto t1 = clock::now();
    if (!first) {
        return to_jstring(env, "{\"ok\":false,\"error\":\"" + json_escape(first.error().message) + "\"}");
    }

    const double ttft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::size_t tok = *first;
    std::size_t generated_count = 0;
    std::size_t decode_steps = 0;
    double decode_ms_total = 0.0;

    // <think> / </think> are control tokens and decode to nothing. Emit them as text so the app can tell a
    // reasoning model's thinking from its answer (and drop the thinking from later prompts).
    auto single_special = [&](const char* text) -> std::size_t {
        auto ids = engine().tokenizer.encode(text);
        return (ids.size() == 1 && engine().tokenizer.decode_token_raw(ids[0]).empty()) ? ids[0] : SIZE_MAX;
    };
    const std::size_t think_open  = single_special("<think>");
    const std::size_t think_close = single_special("</think>");

    drex::BpeTokenizer::StreamDecoder decoder;
    auto decode_tok = [&](std::size_t id) -> std::string {
        if (id == think_open)  return decoder.flush() + "<think>";
        if (id == think_close) return decoder.flush() + "</think>";
        return decoder.push(engine().tokenizer, id);
    };
    auto emit_piece = [&](const std::string& piece) {
        if (!piece.empty() && callback && on_token) {
            jstring jp = to_jstring(env, piece);
            env->CallVoidMethod(callback, on_token, jp);
            env->DeleteLocalRef(jp);
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
                engine().stop_requested.store(true, std::memory_order_relaxed);
            }
        }
    };

    const char* stop_reason = "eos";
    if (!engine().tokenizer.is_stop_token(tok) && !rt->model()->is_eos(tok)) {
        stop_reason = nullptr;
        ++generated_count;
        emit_piece(decode_tok(tok));

        while (generated_count < max_new && !engine().stop_requested.load(std::memory_order_relaxed)) {
            auto d0 = clock::now();
            auto nxt = rt->decode_next(tok, sp);
            auto d1 = clock::now();
            if (!nxt) {
                return to_jstring(env, "{\"ok\":false,\"error\":\"" + json_escape(nxt.error().message) + "\"}");
            }
            decode_ms_total += std::chrono::duration<double, std::milli>(d1 - d0).count();
            ++decode_steps;
            tok = *nxt;
            if (engine().tokenizer.is_stop_token(tok) || rt->model()->is_eos(tok)) { stop_reason = "eos"; break; }
            ++generated_count;
            emit_piece(decode_tok(tok));
        }
        if (!stop_reason) {
            if (engine().stop_requested.load(std::memory_order_relaxed)) stop_reason = "user";
            else if (generated_count >= avail) stop_reason = "context_full";
            else stop_reason = "max_tokens";
        }
    }
    emit_piece(decoder.flush());

    const double itl_ms = decode_steps > 0 ? (decode_ms_total / static_cast<double>(decode_steps)) : 0.0;
    const double prefill_tps = ttft_ms > 0.0 ? (static_cast<double>(tokens.size()) * 1000.0 / ttft_ms) : 0.0;
    const double decode_tps = decode_ms_total > 0.0 ? (static_cast<double>(decode_steps) * 1000.0 / decode_ms_total) : 0.0;

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(2);
    ss << "{"
       << "\"ok\":true,"
       << "\"ttftMs\":" << ttft_ms << ","
       << "\"itlMs\":" << itl_ms << ","
       << "\"prefillTokSec\":" << prefill_tps << ","
       << "\"decodeTokSec\":" << decode_tps << ","
       << "\"promptTokens\":" << tokens.size() << ","
       << "\"generatedTokens\":" << generated_count << ","
       << "\"maxSeqLen\":" << max_seq << ","
       << "\"stopReason\":\"" << stop_reason << "\""
       << "}";
    return to_jstring(env, ss.str());
}

JNIEXPORT jstring JNICALL
Java_com_drex_ai_engine_DrexNativeEngine_nativeRunBenchmark(
    JNIEnv* env, jobject /*thiz*/, jint jInputTokens, jint jOutputTokens, jobject callback)
{
    std::lock_guard<std::mutex> lock(engine().mu);
    if (!engine().runtime || !engine().runtime->model() || !engine().tokenizer.is_loaded()) {
        return to_jstring(env, "{\"ok\":false,\"error\":\"Load a model first before running benchmark.\"}");
    }

    const std::size_t max_seq = engine().max_seq_len;
    std::size_t out_n = std::clamp<std::size_t>(static_cast<std::size_t>(std::max(2, jOutputTokens)), 2, 256);
    const std::size_t max_in = (max_seq > out_n + 4) ? (max_seq - out_n - 4) : 1;
    std::size_t in_n  = std::clamp<std::size_t>(static_cast<std::size_t>(std::max(1, jInputTokens)), 1, max_in);

    engine().stop_requested.store(false, std::memory_order_relaxed);

    jmethodID on_progress = nullptr;
    if (callback) {
        jclass cls = env->GetObjectClass(callback);
        if (cls) {
            on_progress = env->GetMethodID(cls, "onProgress", "(IIDD)V");
            env->DeleteLocalRef(cls);
        }
    }

    auto base_tokens = engine().tokenizer.encode(engine().tokenizer.format_chat(
        "Explain how quantized matrix multiplication and KV caching optimize LLM inference on ARMv9 mobile processors."));
    if (base_tokens.empty()) base_tokens = {1, 2, 3, 4};

    std::vector<std::size_t> prompt_tokens;
    prompt_tokens.reserve(in_n);
    for (std::size_t i = 0; i < in_n; ++i) {
        prompt_tokens.push_back(base_tokens[i % base_tokens.size()]);
    }

    drex::SamplingParams sp;
    sp.temperature = 0.0f; // deterministic greedy for reproducible benchmark

    auto* rt = engine().runtime.get();
    rt->set_thermal_headroom(engine().thermal_headroom.load(std::memory_order_relaxed));

    // Pre-warm GPU/NPU weight shard cache & pipelines BEFORE starting the benchmark timer
    // so load/conversion/upload time is NEVER counted in TTFT or ITL!
    {
        std::vector<std::size_t> warm_toks(std::min<std::size_t>(in_n, 4), base_tokens[0]);
        rt->reset();
        auto w0 = rt->prefill(warm_toks, sp);
        if (w0) (void)rt->decode_next(*w0, sp);
    }
    rt->reset();

    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    auto first = rt->prefill(prompt_tokens, sp);
    auto t1 = clock::now();
    if (!first) {
        return to_jstring(env, "{\"ok\":false,\"error\":\"" + json_escape(first.error().message) + "\"}");
    }

    const double ttft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (callback && on_progress) {
        env->CallVoidMethod(callback, on_progress, 1, static_cast<jint>(out_n), ttft_ms, 0.0);
        if (env->ExceptionCheck()) env->ExceptionClear();
    }

    std::vector<double> itls;
    itls.reserve(out_n - 1);
    std::size_t tok = *first;
    double sum_itl = 0.0;

    for (std::size_t step = 1; step < out_n; ++step) {
        if (engine().stop_requested.load(std::memory_order_relaxed)) break;
        auto d0 = clock::now();
        auto nxt = rt->decode_next(tok, sp);
        auto d1 = clock::now();
        if (!nxt) {
            return to_jstring(env, "{\"ok\":false,\"error\":\"" + json_escape(nxt.error().message) + "\"}");
        }
        tok = *nxt;
        if (engine().tokenizer.is_stop_token(tok) || rt->model()->is_eos(tok)) {
            // Keep decode loop running cleanly for exact requested output count
            tok = base_tokens[step % base_tokens.size()];
        }
        double dt = std::chrono::duration<double, std::milli>(d1 - d0).count();
        itls.push_back(dt);
        sum_itl += dt;
        if (callback && on_progress) {
            double avg_so_far = sum_itl / static_cast<double>(itls.size());
            env->CallVoidMethod(callback, on_progress, static_cast<jint>(step + 1), static_cast<jint>(out_n), ttft_ms, avg_so_far);
            if (env->ExceptionCheck()) env->ExceptionClear();
        }
    }

    double avg_itl = 0.0, p50_itl = 0.0, p95_itl = 0.0, min_itl = 0.0, max_itl = 0.0;
    if (!itls.empty()) {
        std::sort(itls.begin(), itls.end());
        avg_itl = sum_itl / static_cast<double>(itls.size());
        min_itl = itls.front();
        max_itl = itls.back();
        p50_itl = itls[itls.size() / 2];
        const std::size_t c95 = static_cast<std::size_t>(std::ceil(static_cast<double>(itls.size()) * 0.95));
        std::size_t p95_idx = std::min(itls.size() - 1, c95 > 0 ? c95 - 1 : 0);
        p95_itl = itls[p95_idx];
    }

    const double prefill_tps = ttft_ms > 0.0 ? (static_cast<double>(in_n) * 1000.0 / ttft_ms) : 0.0;
    const double decode_tps  = sum_itl > 0.0 ? (static_cast<double>(itls.size()) * 1000.0 / sum_itl) : 0.0;
    const auto& hw = rt->hw_profile();

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(2);
    ss << "{"
       << "\"ok\":true,"
       << "\"inputTokens\":" << in_n << ","
       << "\"outputTokens\":" << (1 + itls.size()) << ","
       << "\"ttftMs\":" << ttft_ms << ","
       << "\"avgItlMs\":" << avg_itl << ","
       << "\"p50ItlMs\":" << p50_itl << ","
       << "\"p95ItlMs\":" << p95_itl << ","
       << "\"minItlMs\":" << min_itl << ","
       << "\"maxItlMs\":" << max_itl << ","
       << "\"prefillTokSec\":" << prefill_tps << ","
       << "\"decodeTokSec\":" << decode_tps << ","
       << "\"totalMs\":" << (ttft_ms + sum_itl) << ","
       << "\"peakMode\":" << (engine().peak_mode ? "true" : "false") << ","
       << "\"isa\":\"" << drex::isa_name(hw.best_isa) << "\","
       << "\"threads\":" << hw.optimal_gemm_threads
       << "}";
    return to_jstring(env, ss.str());
}

} // extern "C"
