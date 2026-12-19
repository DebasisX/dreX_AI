#pragma once

#include "drex/loader/json_lite.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>

namespace drex::json {

// Serializer counterpart of json_lite's Parser. Output is deterministic (object keys are
// ordered by std::map) and locale independent, and doubles round-trip exactly.

inline void write_string(std::string& out, std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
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
                    out += "\\u00";
                    out.push_back(kHex[c >> 4]);
                    out.push_back(kHex[c & 0xF]);
                } else {
                    out.push_back(ch);
                }
        }
    }
    out.push_back('"');
}

inline void write_double(std::string& out, double d) {
    if (!std::isfinite(d)) { out += "null"; return; } // JSON has no NaN / Inf: null = unknown
    char buf[40];
    const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), d);
    if (ec != std::errc{}) { out += "null"; return; }
    const std::string_view tok(buf, static_cast<std::size_t>(end - buf));
    out += tok;
    // Keep the value a double when it is parsed back (the parser types bare digits as int)
    if (tok.find_first_of(".eE") == std::string_view::npos) out += ".0";
}

// indent < 0 writes one compact line (used by the .jsonl history)
inline void write_value(std::string& out, const Value& v, int indent = 2, int depth = 0) {
    const auto newline = [&](int d) {
        if (indent < 0) return;
        out.push_back('\n');
        out.append(static_cast<std::size_t>(indent) * static_cast<std::size_t>(d), ' ');
    };
    if (v.is_null())        { out += "null"; }
    else if (v.is_bool())   { out += v.as_bool() ? "true" : "false"; }
    else if (v.is_int())    { out += std::to_string(v.as_int()); }
    else if (v.is_double()) { write_double(out, v.as_double()); }
    else if (v.is_string()) { write_string(out, v.as_string()); }
    else if (v.is_array()) {
        const Array& a = v.as_array();
        out.push_back('[');
        bool first = true;
        for (const Value& e : a) {
            if (!first) out.push_back(',');
            first = false;
            newline(depth + 1);
            write_value(out, e, indent, depth + 1);
        }
        if (!a.empty()) newline(depth);
        out.push_back(']');
    } else {
        const Object& o = v.as_object();
        out.push_back('{');
        bool first = true;
        for (const auto& [key, e] : o) {
            if (!first) out.push_back(',');
            first = false;
            newline(depth + 1);
            write_string(out, key);
            out += indent < 0 ? ":" : ": ";
            write_value(out, e, indent, depth + 1);
        }
        if (!o.empty()) newline(depth);
        out.push_back('}');
    }
}

inline std::string dump(const Value& v, int indent = 2) {
    std::string out;
    write_value(out, v, indent);
    return out;
}

} // namespace drex::json
