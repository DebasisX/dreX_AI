#pragma once

#include "drex/common/status.hpp"

#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace drex::json {

struct Value;
using Object = std::map<std::string, Value, std::less<>>;
using Array  = std::vector<Value>;

struct Value {
    using Storage = std::variant<std::nullptr_t, bool, std::int64_t, double, std::string, Array, Object>;
    Storage data = nullptr;

    Value() = default;
    Value(std::nullptr_t) : data(nullptr) {}
    Value(bool b) : data(b) {}
    Value(std::int64_t i) : data(i) {}
    Value(int i) : data(static_cast<std::int64_t>(i)) {}
    Value(double d) : data(d) {}
    Value(std::string s) : data(std::move(s)) {}
    Value(Array a) : data(std::move(a)) {}
    Value(Object o) : data(std::move(o)) {}

    bool is_null() const noexcept   { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const noexcept   { return std::holds_alternative<bool>(data); }
    bool is_int() const noexcept    { return std::holds_alternative<std::int64_t>(data); }
    bool is_double() const noexcept { return std::holds_alternative<double>(data); }
    bool is_number() const noexcept { return is_int() || is_double(); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(data); }
    bool is_array() const noexcept  { return std::holds_alternative<Array>(data); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(data); }

    bool as_bool(bool def = false) const noexcept {
        return is_bool() ? std::get<bool>(data) : def;
    }
    std::int64_t as_int(std::int64_t def = 0) const noexcept {
        if (is_int()) return std::get<std::int64_t>(data);
        if (is_double()) return static_cast<std::int64_t>(std::get<double>(data));
        return def;
    }
    std::size_t as_size(std::size_t def = 0) const noexcept {
        auto v = as_int(-1);
        return v >= 0 ? static_cast<std::size_t>(v) : def;
    }
    double as_double(double def = 0.0) const noexcept {
        if (is_double()) return std::get<double>(data);
        if (is_int()) return static_cast<double>(std::get<std::int64_t>(data));
        return def;
    }
    const std::string& as_string() const { return std::get<std::string>(data); }
    std::string as_string_or(std::string_view def) const {
        return is_string() ? std::get<std::string>(data) : std::string(def);
    }
    const Array& as_array() const   { return std::get<Array>(data); }
    const Object& as_object() const { return std::get<Object>(data); }

    const Value* get(std::string_view key) const noexcept {
        if (!is_object()) return nullptr;
        const auto& obj = std::get<Object>(data);
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class Parser {
public:
    explicit Parser(std::string_view src) : src_(src) {}

    Result<Value> parse() {
        skip_ws();
        auto val = parse_value(0);
        if (!val) return val;
        skip_ws();
        return val;
    }

private:
    std::string_view src_;
    std::size_t pos_ = 0;

    static void append_utf8(std::string& out, unsigned cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    Result<unsigned> parse_hex4() {
        if (pos_ + 4 > src_.size()) return fail(ErrorCode::ParseError, "Bad \\u escape");
        unsigned cp = 0;
        for (int i = 0; i < 4; ++i) {
            char h = src_[pos_++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
            else return fail(ErrorCode::ParseError, "Invalid hex in \\u");
        }
        return cp;
    }

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    bool eof() const noexcept { return pos_ >= src_.size(); }
    char peek() const noexcept { return eof() ? '\0' : src_[pos_]; }

    Result<Value> parse_value(int depth) {
        if (depth > 256) return fail(ErrorCode::ParseError, "JSON nesting too deep");
        skip_ws();
        if (eof()) return fail(ErrorCode::ParseError, "Unexpected end of JSON");
        char c = peek();
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') {
            auto s = parse_string();
            if (!s) return std::unexpected(s.error());
            return Value{std::move(*s)};
        }
        if (c == 't') return parse_literal("true", Value{true});
        if (c == 'f') return parse_literal("false", Value{false});
        if (c == 'n') return parse_literal("null", Value{nullptr});
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        return fail(ErrorCode::ParseError, std::string("Unexpected JSON char: ") + c);
    }

    Result<Value> parse_literal(std::string_view lit, Value val) {
        if (src_.substr(pos_, lit.size()) == lit) {
            pos_ += lit.size();
            return val;
        }
        return fail(ErrorCode::ParseError, "Invalid JSON literal");
    }

    Result<std::string> parse_string() {
        if (peek() != '"') return fail(ErrorCode::ParseError, "Expected '\"'");
        ++pos_;
        std::string out;
        while (!eof()) {
            char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (eof()) return fail(ErrorCode::ParseError, "Unterminated escape");
                char e = src_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        auto cp_res = parse_hex4();
                        if (!cp_res) return std::unexpected(cp_res.error());
                        unsigned cp = *cp_res;
                        // Handle UTF-16 surrogate pairs (\uD800..\uDBFF followed by \uDC00..\uDFFF)
                        if (cp >= 0xD800u && cp <= 0xDBFFu &&
                            pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            std::size_t saved = pos_;
                            pos_ += 2;
                            auto low_res = parse_hex4();
                            if (low_res && *low_res >= 0xDC00u && *low_res <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (*low_res - 0xDC00u));
                            } else {
                                pos_ = saved;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return fail(ErrorCode::ParseError, "Unterminated JSON string");
    }

    Result<Value> parse_number() {
        std::size_t start = pos_;
        if (peek() == '-') ++pos_;
        bool is_float = false;
        while (!eof() && std::isdigit(static_cast<unsigned char>(peek()))) ++pos_;
        if (!eof() && peek() == '.') {
            is_float = true;
            ++pos_;
            while (!eof() && std::isdigit(static_cast<unsigned char>(peek()))) ++pos_;
        }
        if (!eof() && (peek() == 'e' || peek() == 'E')) {
            is_float = true;
            ++pos_;
            if (!eof() && (peek() == '+' || peek() == '-')) ++pos_;
            while (!eof() && std::isdigit(static_cast<unsigned char>(peek()))) ++pos_;
        }
        std::string_view tok = src_.substr(start, pos_ - start);
        if (!is_float) {
            std::int64_t v = 0;
            auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), v);
            if (ec == std::errc{}) return Value{v};
        }
        std::string tmp(tok);
        char* end = nullptr;
        double d = std::strtod(tmp.c_str(), &end);
        if (end == tmp.c_str() || end != tmp.c_str() + tmp.size()) {
            return fail(ErrorCode::ParseError, "Invalid JSON number");
        }
        return Value{d};
    }

    Result<Value> parse_array(int depth) {
        ++pos_; // '['
        Array arr;
        skip_ws();
        if (peek() == ']') { ++pos_; return Value{std::move(arr)}; }
        while (true) {
            auto v = parse_value(depth);
            if (!v) return v;
            arr.push_back(std::move(*v));
            skip_ws();
            if (peek() == ',') { ++pos_; continue; }
            if (peek() == ']') { ++pos_; break; }
            return fail(ErrorCode::ParseError, "Expected ',' or ']' in JSON array");
        }
        return Value{std::move(arr)};
    }

    Result<Value> parse_object(int depth) {
        ++pos_; // '{'
        Object obj;
        skip_ws();
        if (peek() == '}') { ++pos_; return Value{std::move(obj)}; }
        while (true) {
            skip_ws();
            auto key = parse_string();
            if (!key) return std::unexpected(key.error());
            skip_ws();
            if (peek() != ':') return fail(ErrorCode::ParseError, "Expected ':' in JSON object");
            ++pos_;
            auto val = parse_value(depth);
            if (!val) return val;
            obj.emplace(std::move(*key), std::move(*val));
            skip_ws();
            if (peek() == ',') { ++pos_; continue; }
            if (peek() == '}') { ++pos_; break; }
            return fail(ErrorCode::ParseError, "Expected ',' or '}' in JSON object");
        }
        return Value{std::move(obj)};
    }
};

inline Result<Value> parse(std::string_view src) {
    return Parser(src).parse();
}

} // namespace drex::json
