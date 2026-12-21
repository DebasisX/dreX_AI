#pragma once

#include "drex/common/status.hpp"
#include "drex/common/json_lite.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace drex::strategy {

// One workload's persisted winner. `revision` counts writes and guards against lost updates.
struct StoredStrategy {
    std::optional<json::Value> active;
    std::optional<json::Value> previous;
    std::uint64_t revision = 0;
    std::string   warning;   // why an existing file was ignored (empty = fine or not present)
};

// ============================================================================
// Per-user strategy cache:
//   hardware/<key>.json   models/<key>.json   strategies/<key>.json   history/<key>.jsonl
// Files are replaced atomically while an inter-process lock is held. Unreadable files are
// reported as a miss, so a damaged cache can never stop the engine from starting.
// ============================================================================
class StrategyStore {
public:
    explicit StrategyStore(std::filesystem::path root) : root_(std::move(root)) {}

    // DREX_CACHE_DIR, else %LOCALAPPDATA%/drex, $XDG_CACHE_HOME/drex or ~/.cache/drex.
    // Empty when no per-user location is known (the caller then runs without persistence).
    static std::filesystem::path default_root();

    const std::filesystem::path& root() const noexcept { return root_; }

    StoredStrategy load(std::string_view key) const;

    // Make `winner` active and keep the current one as `previous`. Fails without writing when the
    // stored revision is no longer `expected_revision` (another process decided in the meantime).
    Status promote(std::string_view key, const json::Value& winner, std::uint64_t expected_revision) const;

    // Rewrite the evidence of the active strategy without touching `previous` (same revision check)
    Status update(std::string_view key, const json::Value& active, std::uint64_t expected_revision) const;

    // Swap active and previous
    Status rollback(std::string_view key) const;

    // Append one evidence record as a single JSON line
    Status append_history(std::string_view key, const json::Value& record) const;

    // Fingerprint-keyed documents; `kind` is "hardware" or "models"
    Status save_document(std::string_view kind, std::string_view key, const json::Value& doc) const;
    std::optional<json::Value> load_document(std::string_view kind, std::string_view key) const;
    void remove_document(std::string_view kind, std::string_view key) const noexcept;

    // Keys become file names: [A-Za-z0-9._-], not starting with '.', at most 128 characters
    static bool valid_key(std::string_view key) noexcept;

private:
    Status write_active(std::string_view key, const json::Value& value, std::uint64_t expected_revision, bool keep_current) const;

    std::filesystem::path root_;
};

} // namespace drex::strategy
