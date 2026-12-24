#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <poll.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

#include "drex/loader/tokenizer/bpe_tokenizer.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/common/json_lite.hpp"
#include "drex/execution/continuous_scheduler.hpp"
#include "drex/execution/runtime.hpp"

#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

#if defined(_WIN32)
using sock_t = SOCKET;
inline constexpr sock_t kInvalidSock = INVALID_SOCKET;
void close_sock(sock_t s) { if (s != kInvalidSock) closesocket(s); }
#else
using sock_t = int;
inline constexpr sock_t kInvalidSock = -1;
void close_sock(sock_t s) { if (s >= 0) close(s); }
#endif

std::atomic<bool> g_stop_server{false};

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

bool send_all(sock_t s, std::string_view data) {
    std::size_t sent = 0;
    while (sent < data.size()) {
        int chunk = static_cast<int>(std::min<std::size_t>(data.size() - sent, 65536));
        int n = ::send(s, data.data() + sent, chunk, 0);
        if (n <= 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

void send_http_json(sock_t s, int code, std::string_view status, std::string_view body) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    std::string h = hdr.str();
    (void)send_all(s, h);
    (void)send_all(s, body);
}

void send_http_text(sock_t s, int code, std::string_view status, std::string_view content_type, std::string_view body) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    std::string h = hdr.str();
    (void)send_all(s, h);
    (void)send_all(s, body);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(sock_t s, HttpRequest& out) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    std::size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        int n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<std::size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 262144 && hdr_end == std::string::npos) return false;
    }

    const std::string hdrs = raw.substr(0, hdr_end);
    std::istringstream hss(hdrs);
    hss >> out.method >> out.path;
    if (out.method.empty() || out.path.empty()) return false;
    if (auto q = out.path.find('?'); q != std::string::npos) {
        out.path.resize(q);
    }

    static constexpr std::size_t kMaxHttpBodyBytes = 16ULL * 1024ULL * 1024ULL;
    std::size_t content_len = 0;
    std::string line;
    std::getline(hss, line);
    while (std::getline(hss, line)) {
        std::string low = line;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (low.rfind("content-length:", 0) == 0) {
            const char* p = low.c_str() + 15;
            while (*p == ' ' || *p == '\t') ++p;
            char* endp = nullptr;
            unsigned long long parsed_len = std::strtoull(p, &endp, 10);
            if (endp == p || parsed_len > kMaxHttpBodyBytes) return false;
            content_len = static_cast<std::size_t>(parsed_len);
        }
    }

    const std::size_t body_start = hdr_end + 4;
    while (raw.size() - body_start < content_len) {
        int n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
    if (raw.size() - body_start < content_len) return false;
    out.body = raw.substr(body_start, content_len);
    return true;
}

std::string build_chat_from_messages(const drex::BpeTokenizer& tok, const drex::json::Array& msgs) {
    std::vector<drex::BpeTokenizer::ChatMessage> list;
    list.reserve(msgs.size());
    for (const auto& m : msgs) {
        if (!m.is_object()) continue;
        std::string role = m.get("role") ? m.get("role")->as_string_or("user") : "user";
        std::string content;
        if (const auto* cv = m.get("content")) {
            if (cv->is_string()) {
                content = cv->as_string();
            } else if (cv->is_array()) {
                for (const auto& part : cv->as_array()) {
                    if (part.is_object() && part.get("text")) {
                        content += part.get("text")->as_string_or("");
                    }
                }
            }
        }
        list.push_back({std::move(role), std::move(content)});
    }
    return tok.format_messages(list);
}

void print_help() {
    std::cout << "dreX_serve — Profile-Driven Heterogeneous OpenAI-Compatible Inference Server\n\n"
              << "Usage: drex_serve --model <path.gguf|hf_dir> [options]\n"
              << "  --model <path>       GGUF checkpoint or HuggingFace directory (required)\n"
              << "  --profile <json>     Hardware profile JSON (default: drex_hw_profile.json)\n"
              << "  --host <ip>          Bind IP address (default: 0.0.0.0)\n"
              << "  --port <num>         HTTP port (default: 8000)\n"
              << "  --prompt-step-ms <N> About how long running requests wait for a piece of another prompt (default: 200)\n"
              << "  --no-prefix-cache    Compute every prompt from the start, also when an earlier one began the same way\n"
              << "  --no-speculative     Do not guess tokens from earlier text (guesses never change an answer, only its speed)\n"
              << "  --max-batch <N>      Max concurrent sequences in continuous batch (default: 8)\n"
              << "  --max-seq <N>        Max context length per slot (default: 4096)\n"
              << "  --kv-blocks <N>      Physical PagedKVCache blocks (default: 1024)\n"
              << "  --kv-dtype <fmt>     KV cache precision: bf16|int8|fp8|q4_0 (default: bf16)\n"
              << "  --hw <mask>          Device mask: all|cpu|gpu|npu|cpu+gpu|cuda|rocm (default: all)\n"
              << "  --no-hetero          Disable GPU/NPU offload (CPU-only)\n"
              << "  --tune <mode>        Execution strategy: auto|quick|deep|verify|off|offline (default: auto)\n"
              << "  --tune-budget <s>    Startup time auto and quick tuning may use (default: 10)\n"
              << "  --strategy-cache <d> Folder for stored strategies (default: per-user cache)\n"
              << "  --help               Show this help\n\n"
              << "Endpoints:\n"
              << "  GET  /health               Server & hardware readiness\n"
              << "  GET  /v1/models            OpenAI model list\n"
              << "  POST /v1/chat/completions  OpenAI Chat Completions (SSE stream & JSON)\n"
              << "  POST /v1/completions       OpenAI Text Completions (SSE stream & JSON)\n"
              << "  GET  /metrics              Prometheus telemetry (tok/s, KV blocks, GPU/NPU split)\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string profile_path = "drex_hw_profile.json";
    std::string host = "0.0.0.0";
    int port = 8000;
    std::size_t max_batch = 8;
    std::size_t max_seq = 4096;
    std::size_t kv_blocks = 1024;
    double max_wait_ms = 200.0;
    bool prefix_cache = true;
    bool speculate = true;
    std::string kv_dtype_str;
    std::string hw_spec = "all";
    bool no_hetero = false;
    std::optional<drex::strategy::TuneMode> tune;
    drex::strategy::TuneOptions tuning;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const char* opt) -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << opt << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_help(); return 0; }
        else if (a == "--model" || a == "-m") model_path = next_val("--model");
        else if (a == "--profile" || a == "-p") profile_path = next_val("--profile");
        else if (a == "--host") host = next_val("--host");
        else if (a == "--port") port = std::atoi(next_val("--port").c_str());
        else if (a == "--max-batch") max_batch = static_cast<std::size_t>(std::strtoull(next_val("--max-batch").c_str(), nullptr, 10));
        else if (a == "--max-seq") max_seq = static_cast<std::size_t>(std::strtoull(next_val("--max-seq").c_str(), nullptr, 10));
        else if (a == "--kv-blocks") kv_blocks = static_cast<std::size_t>(std::strtoull(next_val("--kv-blocks").c_str(), nullptr, 10));
        else if (a == "--prompt-step-ms") max_wait_ms = std::atof(next_val("--prompt-step-ms").c_str());
        else if (a == "--no-prefix-cache") prefix_cache = false;
        else if (a == "--no-speculative") speculate = false;
        else if (a == "--kv-dtype") kv_dtype_str = next_val("--kv-dtype");
        else if (a == "--hw") hw_spec = next_val("--hw");
        else if (a == "--no-hetero") no_hetero = true;
        else if (a == "--tune") {
            tune = drex::strategy::parse_tune_mode(next_val("--tune"));
            if (!tune) { std::cerr << "Invalid --tune (auto|quick|deep|verify|off|offline)\n"; return 1; }
        }
        else if (a == "--tune-budget") {
            tuning.startup_budget_s = std::atof(next_val("--tune-budget").c_str());
            if (!(tuning.startup_budget_s > 0.0)) { std::cerr << "Invalid --tune-budget (seconds > 0)\n"; return 1; }
        }
        else if (a == "--strategy-cache") tuning.cache_dir = next_val("--strategy-cache");
        else {
            std::cerr << "Unknown option: " << a << "\n";
            return 1;
        }
    }

    if (port <= 0 || port > 65535) {
        std::cerr << "Invalid --port: " << port << "\n";
        return 1;
    }

    if (model_path.empty()) {
        print_help();
        return 1;
    }

#if !defined(_WIN32)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::signal(SIGINT,  [](int) { g_stop_server.store(true); });
    std::signal(SIGTERM, [](int) { g_stop_server.store(true); });

    drex::BpeTokenizer tokenizer;
    std::filesystem::path mp(model_path);
    bool tok_ok = false;
    if (std::filesystem::is_regular_file(mp) && mp.extension() == ".gguf") {
        auto ga = drex::GgufArchive::open(mp, false);
        if (!ga) { std::cerr << "GGUF open error: " << ga.error().message << "\n"; return 1; }
        tok_ok = tokenizer.load_from_gguf(*ga);
        if (!tok_ok && mp.has_parent_path() && std::filesystem::exists(mp.parent_path() / "tokenizer.json")) {
            tok_ok = tokenizer.load_from_tokenizer_json(mp.parent_path() / "tokenizer.json");
        }
    } else if (std::filesystem::exists(mp / "tokenizer.json")) {
        tok_ok = tokenizer.load_from_tokenizer_json(mp / "tokenizer.json");
    }
    if (!tok_ok) {
        std::cerr << "Failed to load tokenizer from " << model_path << "\n";
        return 1;
    }

    drex::RuntimeOptions opts;
    if (std::filesystem::exists(profile_path)) opts.hw_profile_path = profile_path;
    opts.max_seq_len    = max_seq;
    opts.max_batch_size = max_batch;
    opts.enable_hetero  = !no_hetero;
    if (!kv_dtype_str.empty()) opts.kv_dtype = drex::parse_kv_dtype(kv_dtype_str);
    opts.hw_mask        = no_hetero ? drex::hal::kMaskCPU : drex::hal::parse_hw_mask(hw_spec);

    opts.tune           = tune;
    opts.tuning         = tuning;
    opts.tuning.server_batch = max_batch;

    drex::DrexRuntime runtime(opts);
    auto st = runtime.load_model(mp);
    if (!st) {
        std::cerr << "Model load failed: " << st.error().message << "\n";
        return 1;
    }

    const std::string model_id = mp.filename().string();
    // Fixed after loading, so the request threads read a finished text instead of live tuning state
    const std::string strategy_metrics = [&] {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(3);
        const auto* s = runtime.strategy();
        const auto* a = s ? s->active() : nullptr;
        ss << "# TYPE drex_strategy_info gauge\ndrex_strategy_info{strategy=\"" << json_escape(runtime.strategy_summary()) << "\"} 1\n"
           << "# TYPE drex_strategy_validated gauge\ndrex_strategy_validated "
           << (a && a->status == drex::strategy::Validation::Validated ? 1 : 0) << "\n";
        if (s) ss << "# TYPE drex_strategy_tuning_seconds gauge\ndrex_strategy_tuning_seconds " << s->report().seconds << "\n";
        if (a) ss << "# TYPE drex_strategy_first_token_ms gauge\ndrex_strategy_first_token_ms " << a->measured.first_ms << "\n"
                  << "# TYPE drex_strategy_inter_token_ms gauge\ndrex_strategy_inter_token_ms " << a->measured.step_ms << "\n"
                  << "# TYPE drex_strategy_inter_token_p95_ms gauge\ndrex_strategy_inter_token_p95_ms " << a->measured.step_p95_ms << "\n";
        if (const auto* b = s ? s->server_active() : nullptr)
            ss << "# TYPE drex_server_strategy_validated gauge\ndrex_server_strategy_validated "
               << (b->status == drex::strategy::Validation::Validated ? 1 : 0) << "\n"
               << "# TYPE drex_server_strategy_first_token_ms gauge\ndrex_server_strategy_first_token_ms " << b->measured.first_ms << "\n"
               << "# TYPE drex_server_strategy_inter_token_ms gauge\ndrex_server_strategy_inter_token_ms " << b->measured.step_ms << "\n";
        return ss.str();
    }();
    drex::ContinuousBatchScheduler scheduler(&runtime, &tokenizer, max_batch, max_seq, kv_blocks, 16, {max_wait_ms, prefix_cache, speculate});
    scheduler.start();
    drex::ThreadPool::unpin_current_thread(); // connection threads start from here and must not share worker 0's core

#if defined(_WIN32)
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cerr << "WSAStartup failed\n";
        return 1;
    }
#endif

    sock_t srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kInvalidSock) {
        std::cerr << "socket() failed\n";
        return 1;
    }
    int optval = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&optval), sizeof(optval));

    const std::string bind_ip = (host == "localhost") ? std::string("127.0.0.1") : host;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
        std::cerr << "Invalid bind --host IP address: " << host << "\n";
        close_sock(srv);
#if defined(_WIN32)
        WSACleanup();
#endif
        return 1;
    }

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv, 64) != 0) {
        std::cerr << "Failed to bind/listen on " << bind_ip << ":" << port << "\n";
        close_sock(srv);
#if defined(_WIN32)
        WSACleanup();
#endif
        return 1;
    }

    std::cout << "[dreX_serve] Model     : " << model_id << "\n"
              << "[dreX_serve] Placement : " << runtime.placement_summary() << "\n"
              << "[dreX_serve] Strategy  : " << runtime.strategy_summary() << "\n"
              << "[dreX_serve] Listening : http://" << bind_ip << ":" << port << "\n"
              << "[dreX_serve] Endpoints : /health, /v1/models, /v1/chat/completions, /v1/completions, /metrics\n";

    struct ClientWorker {
        std::thread thr;
        std::shared_ptr<std::atomic<bool>> done;
    };
    std::vector<ClientWorker> workers;
    auto reap_finished_workers = [&]() {
        for (auto it = workers.begin(); it != workers.end(); ) {
            if (it->done && it->done->load(std::memory_order_acquire)) {
                if (it->thr.joinable()) it->thr.join();
                it = workers.erase(it);
            } else {
                ++it;
            }
        }
    };

    std::atomic<std::uint64_t> cmpl_seq{1};

    while (!g_stop_server.load()) {
        reap_finished_workers();
#if defined(_WIN32)
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        timeval tv{0, 250000};
        int ready = ::select(0, &rfds, nullptr, nullptr, &tv);
#else
        pollfd pfd{srv, POLLIN, 0};
        int ready = ::poll(&pfd, 1, 250);
#endif
        if (ready <= 0) continue;

        sock_t cli = ::accept(srv, nullptr, nullptr);
        if (cli == kInvalidSock) continue;

        auto done_flag = std::make_shared<std::atomic<bool>>(false);
        std::thread thr([&, cli, done_flag]() {
            struct Guard {
                std::shared_ptr<std::atomic<bool>> d;
                ~Guard() { if (d) d->store(true, std::memory_order_release); }
            } g{done_flag};
            HttpRequest req;
            if (!read_http_request(cli, req)) { close_sock(cli); return; }

            if (req.method == "OPTIONS") {
                send_http_text(cli, 204, "No Content", "text/plain", "");
                close_sock(cli);
                return;
            }
            if (req.method == "GET" && req.path == "/health") {
                std::ostringstream ss;
                ss << "{\"status\":\"ok\",\"model\":\"" << json_escape(model_id) << "\","
                   << "\"placement\":\"" << json_escape(runtime.placement_summary()) << "\"}";
                send_http_json(cli, 200, "OK", ss.str());
                close_sock(cli);
                return;
            }
            if (req.method == "GET" && req.path == "/v1/models") {
                std::ostringstream ss;
                ss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(model_id)
                   << "\",\"object\":\"model\",\"owned_by\":\"drex_ai\"}]}";
                send_http_json(cli, 200, "OK", ss.str());
                close_sock(cli);
                return;
            }
            if (req.method == "GET" && req.path == "/metrics") {
                auto m = scheduler.metrics();
                const auto& hw = runtime.hw_profile();
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(2)
                   << "# TYPE drex_requests_active gauge\ndrex_requests_active " << m.active_requests << "\n"
                   << "# TYPE drex_requests_queued gauge\ndrex_requests_queued " << m.queued_requests << "\n"
                   << "# TYPE drex_requests_completed_total counter\ndrex_requests_completed_total " << m.completed_requests << "\n"
                   << "# TYPE drex_kv_blocks_used gauge\ndrex_kv_blocks_used " << m.kv_blocks_used << "\n"
                   << "# TYPE drex_kv_blocks_total gauge\ndrex_kv_blocks_total " << m.kv_blocks_total << "\n"
                   << "# TYPE drex_prompt_tokens_reused_total counter\ndrex_prompt_tokens_reused_total " << m.reused_prompt_tokens << "\n"
                   << "# TYPE drex_requests_paused_total counter\ndrex_requests_paused_total " << m.paused_requests << "\n"
                   << "# TYPE drex_guessed_tokens_total counter\ndrex_guessed_tokens_total " << m.guessed_tokens << "\n"
                   << "# TYPE drex_right_guesses_total counter\ndrex_right_guesses_total " << m.right_guesses << "\n"
                   << "# TYPE drex_prefill_tokens_per_second gauge\ndrex_prefill_tokens_per_second " << m.last_prefill_tps << "\n"
                   << "# TYPE drex_decode_tokens_per_second gauge\ndrex_decode_tokens_per_second " << m.last_decode_tps << "\n"
                   << "# TYPE drex_hetero_gpu_row_pct gauge\ndrex_hetero_gpu_row_pct " << m.last_gpu_row_pct << "\n"
                   << "# TYPE drex_hetero_gpu_ops_total counter\ndrex_hetero_gpu_ops_total " << m.last_gpu_ops << "\n"
                   << "# TYPE drex_hetero_total_ops_total counter\ndrex_hetero_total_ops_total " << m.last_total_ops << "\n"
                   << "# TYPE drex_hw_cpu_peak_gflops gauge\ndrex_hw_cpu_peak_gflops " << std::max(hw.peak_gflops, hw.vnni_peak_gflops) << "\n"
                   << "# TYPE drex_hw_cpu_bw_gbps gauge\ndrex_hw_cpu_bw_gbps " << hw.mem_bw_gbps << "\n"
                   << "# TYPE drex_hw_accel_count gauge\ndrex_hw_accel_count " << hw.accelerators.size() << "\n" << strategy_metrics;
                send_http_text(cli, 200, "OK", "text/plain; version=0.0.4", ss.str());
                close_sock(cli);
                return;
            }

            if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/v1/completions")) {
                auto parsed = drex::json::Parser(req.body).parse();
                if (!parsed || !parsed->is_object()) {
                    send_http_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
                    close_sock(cli);
                    return;
                }

                std::string prompt_text;
                if (req.path == "/v1/chat/completions") {
                    const auto* msgs = parsed->get("messages");
                    if (!msgs || !msgs->is_array()) {
                        send_http_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\"}}");
                        close_sock(cli);
                        return;
                    }
                    prompt_text = build_chat_from_messages(tokenizer, msgs->as_array());
                } else {
                    const auto* pv = parsed->get("prompt");
                    prompt_text = (pv && pv->is_string()) ? pv->as_string() : "";
                }

                bool stream = parsed->get("stream") ? parsed->get("stream")->as_bool(false) : false;
                std::size_t max_tok = parsed->get("max_tokens")
                    ? parsed->get("max_tokens")->as_size(256)
                    : (parsed->get("max_completion_tokens") ? parsed->get("max_completion_tokens")->as_size(256) : 256);
                drex::SamplingParams sp;
                sp.temperature    = parsed->get("temperature") ? static_cast<float>(parsed->get("temperature")->as_double(0.7)) : 0.7f;
                sp.top_p          = parsed->get("top_p") ? static_cast<float>(parsed->get("top_p")->as_double(0.95)) : 0.95f;
                if (parsed->get("top_k"))          sp.top_k          = parsed->get("top_k")->as_size(sp.top_k);
                if (parsed->get("min_p"))          sp.min_p          = static_cast<float>(parsed->get("min_p")->as_double(sp.min_p));
                if (parsed->get("repeat_penalty")) sp.repeat_penalty = static_cast<float>(parsed->get("repeat_penalty")->as_double(sp.repeat_penalty));
                if (parsed->get("repetition_penalty")) sp.repeat_penalty = static_cast<float>(parsed->get("repetition_penalty")->as_double(sp.repeat_penalty));
                if (parsed->get("presence_penalty"))  sp.presence_penalty  = static_cast<float>(parsed->get("presence_penalty")->as_double(0.0));
                if (parsed->get("frequency_penalty")) sp.frequency_penalty = static_cast<float>(parsed->get("frequency_penalty")->as_double(0.0));
                if (parsed->get("seed"))           sp.seed           = parsed->get("seed")->as_size(sp.seed);
                const bool ignore_eos = parsed->get("ignore_eos") && parsed->get("ignore_eos")->as_bool(false); // as in vLLM, for benchmarks

                auto tok_ids = tokenizer.encode(prompt_text);
                const std::uint64_t cid_num = cmpl_seq.fetch_add(1, std::memory_order_relaxed);
                const std::string cid = "chatcmpl-drex-" + std::to_string(cid_num);
                const std::time_t now_ts = std::time(nullptr);
                const bool is_chat = (req.path == "/v1/chat/completions");

                if (stream) {
                    const char* sse_hdr =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n";
                    (void)send_all(cli, sse_hdr);

                    std::mutex done_mu;
                    std::condition_variable done_cv;
                    bool finished_flag = false;

                    drex::ContinuousBatchScheduler::GenerationRequest greq;
                    greq.prompt_tokens  = std::move(tok_ids);
                    greq.max_new_tokens = max_tok;
                    greq.sampling       = sp;
                    greq.ignore_eos     = ignore_eos;
                    greq.on_delta = [&](std::string_view piece, bool finished, std::string_view reason,
                                        std::size_t, std::size_t) {
                        if (!piece.empty()) {
                            std::ostringstream chunk;
                            if (is_chat) {
                                chunk << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                      << now_ts << ",\"model\":\"" << json_escape(model_id)
                                      << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" << json_escape(piece)
                                      << "\"},\"finish_reason\":null}]}\n\n";
                            } else {
                                chunk << "data: {\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"created\":"
                                      << now_ts << ",\"model\":\"" << json_escape(model_id)
                                      << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(piece)
                                      << "\",\"finish_reason\":null}]}\n\n";
                            }
                            (void)send_all(cli, chunk.str());
                        }
                        if (finished) {
                            std::ostringstream end_ch;
                            if (is_chat) {
                                end_ch << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                       << now_ts << ",\"model\":\"" << json_escape(model_id)
                                       << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                                       << json_escape(reason) << "\"}]}\n\ndata: [DONE]\n\n";
                            } else {
                                end_ch << "data: {\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"created\":"
                                       << now_ts << ",\"model\":\"" << json_escape(model_id)
                                       << "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\""
                                       << json_escape(reason) << "\"}]}\n\ndata: [DONE]\n\n";
                            }
                            (void)send_all(cli, end_ch.str());
                            std::lock_guard<std::mutex> lk(done_mu);
                            finished_flag = true;
                            done_cv.notify_one();
                        }
                    };
                    (void)scheduler.submit(std::move(greq));
                    std::unique_lock<std::mutex> lk(done_mu);
                    done_cv.wait(lk, [&]() { return finished_flag; });
                } else {
                    auto sr = scheduler.submit_and_wait(std::move(tok_ids), max_tok, sp, ignore_eos);
                    std::ostringstream ss;
                    if (is_chat) {
                        ss << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"created\":" << now_ts
                           << ",\"model\":\"" << json_escape(model_id)
                           << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                           << json_escape(sr.text) << "\"},\"finish_reason\":\"" << json_escape(sr.finish_reason)
                           << "\"}],\"usage\":{\"prompt_tokens\":" << sr.prompt_tokens
                           << ",\"completion_tokens\":" << sr.completion_tokens
                           << ",\"total_tokens\":" << (sr.prompt_tokens + sr.completion_tokens) << "}}";
                    } else {
                        ss << "{\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"created\":" << now_ts
                           << ",\"model\":\"" << json_escape(model_id)
                           << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(sr.text)
                           << "\",\"finish_reason\":\"" << json_escape(sr.finish_reason)
                           << "\"}],\"usage\":{\"prompt_tokens\":" << sr.prompt_tokens
                           << ",\"completion_tokens\":" << sr.completion_tokens
                           << ",\"total_tokens\":" << (sr.prompt_tokens + sr.completion_tokens) << "}}";
                    }
                    send_http_json(cli, 200, "OK", ss.str());
                }
                close_sock(cli);
                return;
            }

            send_http_json(cli, 404, "Not Found", "{\"error\":{\"message\":\"Endpoint not found\"}}");
            close_sock(cli);
        });
        workers.push_back(ClientWorker{std::move(thr), done_flag});
    }

    scheduler.stop();
    close_sock(srv);
    for (auto& w : workers) {
        if (w.thr.joinable()) w.thr.join();
    }
#if defined(_WIN32)
    WSACleanup();
#endif
    return 0;
}
