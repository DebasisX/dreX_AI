#include "drex/runtime/strategy_store.hpp"
#include "drex/loader/json_write.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <thread>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace drex::strategy {
namespace {

namespace fs = std::filesystem;

constexpr std::int64_t kStoreSchema = 1;
constexpr auto kLockTimeout = std::chrono::seconds(5);

// Advisory inter-process lock on a side file. The OS releases it if the holder crashes, and
// separate handles also exclude each other between threads of one process.
class FileLock {
public:
    explicit FileLock(const fs::path& path) {
        const auto deadline = std::chrono::steady_clock::now() + kLockTimeout;
#if defined(_WIN32)
        h_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                         OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) return;
        for (;;) {
            OVERLAPPED ov{};
            if (LockFileEx(h_, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) { held_ = true; return; }
            if (GetLastError() != ERROR_LOCK_VIOLATION || std::chrono::steady_clock::now() >= deadline) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
#else
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd_ < 0) return;
        for (;;) {
            if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) { held_ = true; return; }
            if ((errno != EWOULDBLOCK && errno != EINTR) || std::chrono::steady_clock::now() >= deadline) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
#endif
    }
    ~FileLock() {
#if defined(_WIN32)
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
#else
        if (fd_ >= 0) ::close(fd_);
#endif
    }
    FileLock(const FileLock&) = delete;
    FileLock& operator=(const FileLock&) = delete;
    bool held() const noexcept { return held_; }

private:
#if defined(_WIN32)
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    bool held_ = false;
};

unsigned long process_id() noexcept {
#if defined(_WIN32)
    return GetCurrentProcessId();
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

// Write everything to a sibling file, flush it to disk, then rename it over the target
Status write_atomic(const fs::path& path, const std::string& text) {
    static std::atomic<unsigned> counter{0};
    fs::path tmp = path;
    tmp += ".tmp." + std::to_string(process_id()) + "." + std::to_string(counter.fetch_add(1));
    bool ok = false;
#if defined(_WIN32)
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        DWORD n = 0;
        ok = WriteFile(h, text.data(), static_cast<DWORD>(text.size()), &n, nullptr) && n == text.size() && FlushFileBuffers(h);
        CloseHandle(h);
    }
    if (ok) {
        // A reader that has the old file open can block the replace for a moment
        ok = false;
        for (int attempt = 0; attempt < 200 && !ok; ++attempt) {
            ok = MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
            if (ok) break;
            const DWORD e = GetLastError();
            if (e != ERROR_ACCESS_DENIED && e != ERROR_SHARING_VIOLATION) break;
            Sleep(2);
        }
    }
#else
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd >= 0) {
        std::size_t done = 0;
        while (done < text.size()) {
            const ssize_t n = ::write(fd, text.data() + done, text.size() - done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            done += static_cast<std::size_t>(n);
        }
        ok = done == text.size() && ::fsync(fd) == 0;
        ok = (::close(fd) == 0) && ok;
        ok = ok && ::rename(tmp.c_str(), path.c_str()) == 0;
    }
#endif
    if (!ok) {
        std::error_code ec;
        fs::remove(tmp, ec);
        return fail(ErrorCode::IoError, "Cannot write " + path.string());
    }
    return {};
}

enum class ReadState { Missing, Unreadable, Ok };

ReadState read_file(const fs::path& path, std::string& out) {
#if defined(_WIN32)
    // FILE_SHARE_DELETE lets a writer replace the file while it is being read
    HANDLE h = INVALID_HANDLE_VALUE;
    for (int attempt = 0; attempt < 200; ++attempt) {
        h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) break;
        const DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return ReadState::Missing;
        if (e != ERROR_ACCESS_DENIED && e != ERROR_SHARING_VIOLATION) return ReadState::Unreadable;
        Sleep(2);
    }
    if (h == INVALID_HANDLE_VALUE) return ReadState::Unreadable;
    char buf[16384];
    DWORD n = 0;
    BOOL ok = FALSE;
    while ((ok = ReadFile(h, buf, sizeof(buf), &n, nullptr)) && n > 0) out.append(buf, n);
    CloseHandle(h);
    return ok ? ReadState::Ok : ReadState::Unreadable;
#else
    std::error_code ec;
    if (!fs::exists(path, ec)) return ec ? ReadState::Unreadable : ReadState::Missing;
    std::ifstream f(path, std::ios::binary);
    if (!f) return ReadState::Unreadable;
    out.assign(std::istreambuf_iterator<char>(f), {});
    return f.bad() ? ReadState::Unreadable : ReadState::Ok;
#endif
}

StoredStrategy read_record(const fs::path& path) {
    StoredStrategy r;
    std::string text;
    const ReadState state = read_file(path, text);
    if (state == ReadState::Missing) return r;
    const auto ignored = [&](const char* why) {
        StoredStrategy bad;
        bad.warning = "ignored " + path.string() + ": " + why;
        return bad;
    };
    if (state == ReadState::Unreadable) return ignored("cannot be read");
    const auto v = json::parse(text);
    if (!v || !v->is_object()) return ignored("not valid JSON");
    const auto* schema = v->get("schema");
    if (!schema || schema->as_int() != kStoreSchema) return ignored("unsupported schema");
    const auto* active = v->get("active");
    const auto* revision = v->get("revision");
    if (!active || !active->is_object() || !revision || revision->as_int() < 1) return ignored("incomplete record");
    r.active = *active;
    r.revision = static_cast<std::uint64_t>(revision->as_int());
    if (const auto* p = v->get("previous"); p && p->is_object()) r.previous = *p;
    return r;
}

Status write_record(const fs::path& path, const StoredStrategy& r) {
    json::Object o;
    o["schema"]   = json::Value(kStoreSchema);
    o["revision"] = json::Value(static_cast<std::int64_t>(r.revision));
    o["active"]   = *r.active;
    if (r.previous) o["previous"] = *r.previous;
    return write_atomic(path, json::dump(json::Value(std::move(o))) + "\n");
}

Status prepare(const fs::path& root, const char* sub, std::string_view key) {
    if (root.empty()) return fail(ErrorCode::IoError, "No strategy cache directory");
    if (!StrategyStore::valid_key(key)) return fail(ErrorCode::InvalidArgument, "Invalid strategy cache key");
    std::error_code ec;
    fs::create_directories(root / sub, ec);
    if (ec) return fail(ErrorCode::IoError, "Cannot create " + (root / sub).string() + ": " + ec.message());
    return {};
}

fs::path file_for(const fs::path& root, std::string_view sub, std::string_view key, const char* ext) {
    return root / fs::path(std::string(sub)) / (std::string(key) + ext);
}

Status lock_failed(std::string_view key) {
    return fail(ErrorCode::IoError, "Strategy cache entry is locked by another process: " + std::string(key));
}

} // namespace

bool StrategyStore::valid_key(std::string_view key) noexcept {
    if (key.empty() || key.size() > 128 || key.front() == '.') return false;
    for (const char c : key) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                        c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

fs::path StrategyStore::default_root() {
#if defined(_WIN32)
    const auto env = [](const wchar_t* name) -> fs::path {
        const wchar_t* v = _wgetenv(name);
        return v && v[0] ? fs::path(v) : fs::path();
    };
    if (auto p = env(L"DREX_CACHE_DIR"); !p.empty()) return p;
    if (auto p = env(L"LOCALAPPDATA"); !p.empty()) return p / "drex";
#else
    const auto env = [](const char* name) -> fs::path {
        const char* v = std::getenv(name);
        return v && v[0] ? fs::path(v) : fs::path();
    };
    if (auto p = env("DREX_CACHE_DIR"); !p.empty()) return p;
    if (auto p = env("XDG_CACHE_HOME"); !p.empty()) return p / "drex";
    if (auto p = env("HOME"); !p.empty()) return p / ".cache" / "drex";
#endif
    return {};
}

StoredStrategy StrategyStore::load(std::string_view key) const {
    if (root_.empty() || !valid_key(key)) return {};
    return read_record(file_for(root_, "strategies", key, ".json"));
}

Status StrategyStore::promote(std::string_view key, const json::Value& winner, std::uint64_t expected_revision) const {
    return write_active(key, winner, expected_revision, true);
}

Status StrategyStore::update(std::string_view key, const json::Value& active, std::uint64_t expected_revision) const {
    return write_active(key, active, expected_revision, false);
}

Status StrategyStore::write_active(std::string_view key, const json::Value& winner, std::uint64_t expected_revision,
                                   bool keep_current) const {
    if (!winner.is_object()) return fail(ErrorCode::InvalidArgument, "A strategy must be a JSON object");
    if (auto s = prepare(root_, "strategies", key); !s) return s;
    const FileLock lock(file_for(root_, "strategies", key, ".lock"));
    if (!lock.held()) return lock_failed(key);
    const fs::path path = file_for(root_, "strategies", key, ".json");
    StoredStrategy cur = read_record(path);
    if (cur.revision != expected_revision)
        return fail(ErrorCode::InvalidArgument, "The stored strategy changed while this one was being validated");
    if (keep_current && cur.active) cur.previous = std::move(cur.active);
    cur.active = winner;
    ++cur.revision;
    return write_record(path, cur);
}

Status StrategyStore::rollback(std::string_view key) const {
    if (auto s = prepare(root_, "strategies", key); !s) return s;
    const FileLock lock(file_for(root_, "strategies", key, ".lock"));
    if (!lock.held()) return lock_failed(key);
    const fs::path path = file_for(root_, "strategies", key, ".json");
    StoredStrategy cur = read_record(path);
    if (!cur.active || !cur.previous) return fail(ErrorCode::InvalidArgument, "No previous strategy to roll back to");
    std::swap(cur.active, cur.previous);
    ++cur.revision;
    return write_record(path, cur);
}

Status StrategyStore::append_history(std::string_view key, const json::Value& record) const {
    if (auto s = prepare(root_, "history", key); !s) return s;
    const FileLock lock(file_for(root_, "history", key, ".lock"));
    if (!lock.held()) return lock_failed(key);
    const fs::path path = file_for(root_, "history", key, ".jsonl");
    std::ofstream f(path, std::ios::binary | std::ios::app);
    f << json::dump(record, -1) << '\n';
    f.flush();
    if (!f) return fail(ErrorCode::IoError, "Cannot append to " + path.string());
    return {};
}

Status StrategyStore::save_document(std::string_view kind, std::string_view key, const json::Value& doc) const {
    if (kind != "hardware" && kind != "models") return fail(ErrorCode::InvalidArgument, "Unknown document kind");
    const std::string sub(kind);
    if (auto s = prepare(root_, sub.c_str(), key); !s) return s;
    const FileLock lock(file_for(root_, kind, key, ".lock"));
    if (!lock.held()) return lock_failed(key);
    return write_atomic(file_for(root_, kind, key, ".json"), json::dump(doc) + "\n");
}

std::optional<json::Value> StrategyStore::load_document(std::string_view kind, std::string_view key) const {
    if (root_.empty() || (kind != "hardware" && kind != "models") || !valid_key(key)) return std::nullopt;
    std::string text;
    if (read_file(file_for(root_, kind, key, ".json"), text) != ReadState::Ok) return std::nullopt;
    auto v = json::parse(text);
    if (!v || !v->is_object()) return std::nullopt;
    return std::move(*v);
}

void StrategyStore::remove_document(std::string_view kind, std::string_view key) const noexcept {
    if (root_.empty() || (kind != "hardware" && kind != "models") || !valid_key(key)) return;
    try {
        std::error_code ec;
        fs::remove(file_for(root_, kind, key, ".json"), ec);
    } catch (...) {} // out of memory while building the path: the document simply stays
}

} // namespace drex::strategy
