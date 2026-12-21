#pragma once
// ============================================================================
// Unicode-aware BPE pre-tokenizer (regex splitter) for DREX tokenizers.
//
// HuggingFace / tiktoken / llama.cpp split text into "pieces" with model-specific regexes before running
// byte-level BPE. This header implements a compact backtracking regex engine with exactly the features those
// patterns use (leftmost-first alternation, greedy/lazy quantifiers incl. {m,n}, (?:...) / (?i:...) groups,
// (?=...) / (?!...) lookahead, `$`, character classes with ranges, \p{..} / \P{..} general categories, \s \S \d
// \w and escapes) over Unicode code points, plus llama.cpp's multi-pattern splitting semantics (each pattern
// splits the pieces produced by the previous one; unmatched gaps are kept as pieces).
//
// The pattern set for a model is chosen from the GGUF `tokenizer.ggml.pre` name (same table as llama.cpp)
// or read verbatim from a HF tokenizer.json `pre_tokenizer`.
// ============================================================================

#include "drex/loader/tokenizer/unicode_tables.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace drex::unicode {

inline Cat category(std::uint32_t cp) noexcept {
    if (cp >= 0x110000) return Cat::Cn;
    // binary search the last run start <= cp
    std::uint32_t lo = 0, hi = kCatRunCount;
    while (hi - lo > 1) {
        const std::uint32_t mid = (lo + hi) / 2;
        if (kCatRunStart[mid] <= cp) lo = mid; else hi = mid;
    }
    return static_cast<Cat>(kCatRunCat[lo]);
}

inline bool is_white_space(std::uint32_t cp) noexcept { // Unicode White_Space property (== \s in Rust/Oniguruma/PCRE2-UCP)
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
           cp == 0x3000;
}

// Decode UTF-8 into code points; `offs[i]` is the byte offset of cp i (offs.back() == bytes). Invalid bytes are
// mapped to private code points 0xDC00 + byte so they never match letter/number classes yet stay addressable.
inline void decode_utf8(std::string_view s, std::vector<std::uint32_t>& cps, std::vector<std::size_t>& offs) {
    cps.clear();
    offs.clear();
    std::size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        std::uint32_t cp = 0;
        std::size_t n = 0;
        if (c < 0x80) { cp = c; n = 1; }
        else if ((c >> 5) == 0x6) { cp = c & 0x1F; n = 2; }
        else if ((c >> 4) == 0xE) { cp = c & 0x0F; n = 3; }
        else if ((c >> 3) == 0x1E) { cp = c & 0x07; n = 4; }
        bool ok = n > 0 && i + n <= s.size();
        for (std::size_t k = 1; ok && k < n; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc >> 6) != 0x2) ok = false;
            else cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) { cp = 0xDC00 + c; n = 1; }
        offs.push_back(i);
        cps.push_back(cp);
        i += n;
    }
    offs.push_back(s.size());
}

class Regex {
public:
    explicit Regex(std::string_view pattern) {
        std::vector<std::size_t> offs;
        decode_utf8(pattern, pat_, offs);
        pos_ = 0;
        root_ = parse_alt(false);
        if (pos_ != pat_.size()) throw std::runtime_error("pretokenizer regex: unexpected ')' in pattern");
    }

    // Length (in code points) of the match starting exactly at `start`, or -1.
    long match_at(const std::vector<std::uint32_t>& s, std::size_t start, std::size_t end) const {
        const Ctx ctx{&s, end};
        long out = -1;
        const Cont done{Cont::Done, -1, 0, 0, nullptr};
        if (match(ctx, root_, start, &done, out)) return out - static_cast<long>(start);
        return -1;
    }

private:
    enum class K : std::uint8_t { Alt, Seq, Rep, Cls, Lit, Look, End, Empty };
    struct ClassItem {
        enum T : std::uint8_t { Range, Prop, NotProp, Space, NotSpace } t;
        std::uint32_t a = 0, b = 0;   // Range bounds
        std::uint32_t mask = 0;       // Prop: bitmask over Cat
    };
    struct Node {
        K k = K::Empty;
        std::vector<int> kids;
        int min = 0, max = 0;  // Rep (max < 0 == unbounded)
        bool greedy = true;
        bool neg = false;      // Cls negated / Look negative
        bool icase = false;    // Lit case-insensitive (ASCII)
        std::uint32_t cp = 0;  // Lit
        std::vector<ClassItem> items;
    };
    struct Ctx { const std::vector<std::uint32_t>* s; std::size_t end; };
    // Continuation chain: what to match after the current node succeeds.
    struct Cont {
        enum T : std::uint8_t { Done, SeqRest, RepMore } t;
        int node;            // Seq node / Rep node
        std::size_t idx;     // next index in Seq / repetitions done in Rep
        std::size_t start;   // Rep: position where this iteration started (empty-loop guard)
        const Cont* up;
    };

    std::vector<std::uint32_t> pat_;
    std::size_t pos_ = 0;
    std::vector<Node> nodes_;
    int root_ = -1;
    bool icase_ = false;

    int add(Node n) { nodes_.push_back(std::move(n)); return static_cast<int>(nodes_.size()) - 1; }
    bool at_end() const { return pos_ >= pat_.size(); }
    std::uint32_t peek() const { return pat_[pos_]; }

    static std::uint32_t cat_mask(std::string_view name) {
        auto bit = [](Cat c) { return 1u << static_cast<unsigned>(c); };
        if (name == "L" || name == "Letter") return bit(Cat::Lu) | bit(Cat::Ll) | bit(Cat::Lt) | bit(Cat::Lm) | bit(Cat::Lo);
        if (name == "Lu") return bit(Cat::Lu);
        if (name == "Ll") return bit(Cat::Ll);
        if (name == "Lt") return bit(Cat::Lt);
        if (name == "Lm") return bit(Cat::Lm);
        if (name == "Lo") return bit(Cat::Lo);
        if (name == "M" || name == "Mark") return bit(Cat::Mn) | bit(Cat::Mc) | bit(Cat::Me);
        if (name == "Mn") return bit(Cat::Mn);
        if (name == "Mc") return bit(Cat::Mc);
        if (name == "Me") return bit(Cat::Me);
        if (name == "N" || name == "Number") return bit(Cat::Nd) | bit(Cat::Nl) | bit(Cat::No);
        if (name == "Nd") return bit(Cat::Nd);
        if (name == "Nl") return bit(Cat::Nl);
        if (name == "No") return bit(Cat::No);
        if (name == "P" || name == "Punctuation")
            return bit(Cat::Pc) | bit(Cat::Pd) | bit(Cat::Ps) | bit(Cat::Pe) | bit(Cat::Pi) | bit(Cat::Pf) | bit(Cat::Po);
        if (name == "S" || name == "Symbol") return bit(Cat::Sm) | bit(Cat::Sc) | bit(Cat::Sk) | bit(Cat::So);
        if (name == "Z") return bit(Cat::Zs) | bit(Cat::Zl) | bit(Cat::Zp);
        if (name == "C") return bit(Cat::Cc) | bit(Cat::Cf) | bit(Cat::Co) | bit(Cat::Cs) | bit(Cat::Cn);
        throw std::runtime_error("pretokenizer regex: unsupported property \\p{" + std::string(name) + "}");
    }

    std::string read_prop_name() {
        std::string name;
        if (!at_end() && peek() == '{') {
            ++pos_;
            while (!at_end() && peek() != '}') name.push_back(static_cast<char>(pat_[pos_++]));
            ++pos_;
        } else if (!at_end()) {
            name.push_back(static_cast<char>(pat_[pos_++]));
        }
        return name;
    }

    static std::uint32_t simple_escape(std::uint32_t c) {
        switch (c) {
            case 'n': return '\n'; case 'r': return '\r'; case 't': return '\t';
            case 'f': return '\f'; case 'v': return '\v'; case '0': return 0;
            default: return c;
        }
    }

    // Parses an escape inside or outside a class. Returns true and fills `item` for class-like escapes.
    bool parse_escape(ClassItem& item, std::uint32_t& lit) {
        const std::uint32_t c = pat_[pos_++];
        switch (c) {
            case 'p': item = {ClassItem::Prop, 0, 0, cat_mask(read_prop_name())}; return true;
            case 'P': item = {ClassItem::NotProp, 0, 0, cat_mask(read_prop_name())}; return true;
            case 's': item = {ClassItem::Space}; return true;
            case 'S': item = {ClassItem::NotSpace}; return true;
            case 'd': item = {ClassItem::Prop, 0, 0, cat_mask("Nd")}; return true;
            case 'D': item = {ClassItem::NotProp, 0, 0, cat_mask("Nd")}; return true;
            case 'x': {
                std::uint32_t v = 0;
                auto hexv = [](std::uint32_t h) -> int {
                    if (h >= '0' && h <= '9') return static_cast<int>(h - '0');
                    if (h >= 'a' && h <= 'f') return static_cast<int>(h - 'a' + 10);
                    if (h >= 'A' && h <= 'F') return static_cast<int>(h - 'A' + 10);
                    return -1;
                };
                if (!at_end() && peek() == '{') {
                    ++pos_;
                    while (!at_end() && peek() != '}') v = v * 16 + static_cast<std::uint32_t>(hexv(pat_[pos_++]));
                    ++pos_;
                } else {
                    for (int k = 0; k < 2 && !at_end() && hexv(peek()) >= 0; ++k) v = v * 16 + static_cast<std::uint32_t>(hexv(pat_[pos_++]));
                }
                lit = v;
                return false;
            }
            case 'u': {
                std::uint32_t v = 0;
                for (int k = 0; k < 4 && !at_end(); ++k) {
                    const std::uint32_t h = pat_[pos_++];
                    v = v * 16 + (h <= '9' ? h - '0' : (h | 0x20) - 'a' + 10);
                }
                lit = v;
                return false;
            }
            default: lit = simple_escape(c); return false;
        }
    }

    int parse_class() { // after '['
        Node n;
        n.k = K::Cls;
        if (!at_end() && peek() == '^') { n.neg = true; ++pos_; }
        bool first = true;
        while (!at_end() && (peek() != ']' || first)) {
            first = false;
            std::uint32_t lo = pat_[pos_++];
            ClassItem item{};
            if (lo == '\\') {
                if (parse_escape(item, lo)) { n.items.push_back(item); continue; }
            }
            std::uint32_t hi = lo;
            if (pos_ + 1 < pat_.size() && peek() == '-' && pat_[pos_ + 1] != ']') {
                ++pos_;
                hi = pat_[pos_++];
                if (hi == '\\') {
                    ClassItem dummy{};
                    parse_escape(dummy, hi);
                }
            }
            n.items.push_back({ClassItem::Range, lo, hi, 0});
            if (icase_) { // ASCII case folding inside (?i:...)
                for (std::uint32_t c = lo; c <= hi && c < 128; ++c) {
                    if (c >= 'a' && c <= 'z') n.items.push_back({ClassItem::Range, c - 32, c - 32, 0});
                    else if (c >= 'A' && c <= 'Z') n.items.push_back({ClassItem::Range, c + 32, c + 32, 0});
                }
            }
        }
        if (at_end()) throw std::runtime_error("pretokenizer regex: unterminated character class");
        ++pos_; // ']'
        return add(std::move(n));
    }

    int parse_atom() {
        const std::uint32_t c = pat_[pos_++];
        if (c == '(') {
            bool look = false, neg = false, set_icase = false;
            if (!at_end() && peek() == '?') {
                ++pos_;
                const std::uint32_t t = pat_[pos_++];
                if (t == ':') {}
                else if (t == '=' || t == '!') { look = true; neg = (t == '!'); }
                else if (t == 'i' && !at_end() && peek() == ':') { ++pos_; set_icase = true; }
                else throw std::runtime_error("pretokenizer regex: unsupported group syntax");
            }
            const bool saved = icase_;
            if (set_icase) icase_ = true;
            const int inner = parse_alt(true);
            icase_ = saved;
            if (at_end() || peek() != ')') throw std::runtime_error("pretokenizer regex: missing ')'");
            ++pos_;
            if (!look) return inner;
            Node n;
            n.k = K::Look;
            n.neg = neg;
            n.kids = {inner};
            return add(std::move(n));
        }
        if (c == '[') return parse_class();
        if (c == '$') { Node n; n.k = K::End; return add(std::move(n)); }
        if (c == '.') { Node n; n.k = K::Cls; n.neg = true; n.items.push_back({ClassItem::Range, '\n', '\n', 0}); return add(std::move(n)); }
        if (c == '\\') {
            ClassItem item{};
            std::uint32_t lit = 0;
            if (parse_escape(item, lit)) {
                Node n;
                n.k = K::Cls;
                n.items.push_back(item);
                return add(std::move(n));
            }
            Node n; n.k = K::Lit; n.cp = lit; n.icase = icase_;
            return add(std::move(n));
        }
        Node n; n.k = K::Lit; n.cp = c; n.icase = icase_;
        return add(std::move(n));
    }

    int parse_quant(int atom) {
        while (!at_end()) {
            const std::uint32_t c = peek();
            int mn = 0, mx = 0;
            if (c == '*') { mn = 0; mx = -1; ++pos_; }
            else if (c == '+') { mn = 1; mx = -1; ++pos_; }
            else if (c == '?') { mn = 0; mx = 1; ++pos_; }
            else if (c == '{') {
                std::size_t p = pos_ + 1;
                auto num = [&](int& out) {
                    bool any = false; out = 0;
                    while (p < pat_.size() && pat_[p] >= '0' && pat_[p] <= '9') { out = out * 10 + static_cast<int>(pat_[p++] - '0'); any = true; }
                    return any;
                };
                if (!num(mn)) return atom; // literal '{'
                mx = mn;
                if (p < pat_.size() && pat_[p] == ',') { ++p; if (!num(mx)) mx = -1; }
                if (p >= pat_.size() || pat_[p] != '}') return atom;
                pos_ = p + 1;
            } else {
                return atom;
            }
            Node n;
            n.k = K::Rep;
            n.min = mn;
            n.max = mx;
            n.kids = {atom};
            if (!at_end() && peek() == '?') { n.greedy = false; ++pos_; }
            else if (!at_end() && peek() == '+') { ++pos_; } // possessive treated as greedy
            atom = add(std::move(n));
        }
        return atom;
    }

    int parse_seq(bool in_group) {
        Node n;
        n.k = K::Seq;
        while (!at_end()) {
            const std::uint32_t c = peek();
            if (c == '|' || (c == ')' && in_group)) break;
            if (c == ')') throw std::runtime_error("pretokenizer regex: unbalanced ')'");
            n.kids.push_back(parse_quant(parse_atom()));
        }
        if (n.kids.size() == 1) return n.kids[0];
        if (n.kids.empty()) { Node e; e.k = K::Empty; return add(std::move(e)); }
        return add(std::move(n));
    }

    int parse_alt(bool in_group) {
        Node n;
        n.k = K::Alt;
        n.kids.push_back(parse_seq(in_group));
        while (!at_end() && peek() == '|') { ++pos_; n.kids.push_back(parse_seq(in_group)); }
        if (n.kids.size() == 1) return n.kids[0];
        return add(std::move(n));
    }

    static bool class_item_match(const ClassItem& it, std::uint32_t cp) {
        switch (it.t) {
            case ClassItem::Range: return cp >= it.a && cp <= it.b;
            case ClassItem::Prop: return (it.mask >> static_cast<unsigned>(category(cp))) & 1u;
            case ClassItem::NotProp: return !((it.mask >> static_cast<unsigned>(category(cp))) & 1u);
            case ClassItem::Space: return is_white_space(cp);
            case ClassItem::NotSpace: return !is_white_space(cp);
        }
        return false;
    }

    bool single_match(const Node& n, std::uint32_t cp) const {
        if (n.k == K::Lit) {
            if (cp == n.cp) return true;
            if (n.icase && cp < 128 && n.cp < 128) {
                auto lower = [](std::uint32_t x) { return (x >= 'A' && x <= 'Z') ? x + 32 : x; };
                return lower(cp) == lower(n.cp);
            }
            return false;
        }
        bool any = false;
        for (const auto& it : n.items) {
            if (class_item_match(it, cp)) { any = true; break; }
        }
        return any != n.neg;
    }

    bool run_cont(const Ctx& ctx, std::size_t pos, const Cont* k, long& out) const {
        switch (k->t) {
            case Cont::Done: out = static_cast<long>(pos); return true;
            case Cont::SeqRest: {
                const Node& seq = nodes_[k->node];
                if (k->idx >= seq.kids.size()) return run_cont(ctx, pos, k->up, out);
                const Cont nx{Cont::SeqRest, k->node, k->idx + 1, 0, k->up};
                return match(ctx, seq.kids[k->idx], pos, &nx, out);
            }
            case Cont::RepMore: return rep(ctx, k->node, k->idx, k->start, pos, k->up, out);
        }
        return false;
    }

    // General (child of arbitrary shape) repetition after `count` iterations, the last one ending at `pos`.
    bool rep(const Ctx& ctx, int node, std::size_t count, std::size_t iter_start, std::size_t pos, const Cont* k, long& out) const {
        const Node& n = nodes_[node];
        if (count > 0 && pos == iter_start && count > static_cast<std::size_t>(n.min)) return false; // empty iteration
        const bool can_more = n.max < 0 || count < static_cast<std::size_t>(n.max);
        const bool can_stop = count >= static_cast<std::size_t>(n.min);
        const Cont more{Cont::RepMore, node, count + 1, pos, k};
        if (n.greedy) {
            if (can_more && match(ctx, n.kids[0], pos, &more, out)) return true;
            return can_stop && run_cont(ctx, pos, k, out);
        }
        if (can_stop && run_cont(ctx, pos, k, out)) return true;
        return can_more && match(ctx, n.kids[0], pos, &more, out);
    }

    bool match(const Ctx& ctx, int node, std::size_t pos, const Cont* k, long& out) const {
        const Node& n = nodes_[node];
        const auto& s = *ctx.s;
        switch (n.k) {
            case K::Empty: return run_cont(ctx, pos, k, out);
            case K::Lit:
            case K::Cls:
                if (pos < ctx.end && single_match(n, s[pos])) return run_cont(ctx, pos + 1, k, out);
                return false;
            case K::End: return pos == ctx.end && run_cont(ctx, pos, k, out);
            case K::Seq: {
                const Cont nx{Cont::SeqRest, node, 1, 0, k};
                return match(ctx, n.kids[0], pos, &nx, out);
            }
            case K::Alt:
                for (int kid : n.kids) {
                    if (match(ctx, kid, pos, k, out)) return true;
                }
                return false;
            case K::Look: {
                long dummy = -1;
                const Cont done{Cont::Done, -1, 0, 0, nullptr};
                const bool hit = match(ctx, n.kids[0], pos, &done, dummy);
                return (hit != n.neg) && run_cont(ctx, pos, k, out);
            }
            case K::Rep: {
                const Node& child = nodes_[n.kids[0]];
                if (child.k == K::Lit || child.k == K::Cls) {
                    // fast path: single-character atom -> count the run, then back off
                    std::size_t avail = 0;
                    const std::size_t lim = n.max < 0 ? ctx.end - pos : std::min<std::size_t>(ctx.end - pos, static_cast<std::size_t>(n.max));
                    while (avail < lim && single_match(child, s[pos + avail])) ++avail;
                    if (avail < static_cast<std::size_t>(n.min)) return false;
                    if (n.greedy) {
                        for (std::size_t c = avail + 1; c-- > static_cast<std::size_t>(n.min);) {
                            if (run_cont(ctx, pos + c, k, out)) return true;
                        }
                    } else {
                        for (std::size_t c = static_cast<std::size_t>(n.min); c <= avail; ++c) {
                            if (run_cont(ctx, pos + c, k, out)) return true;
                        }
                    }
                    return false;
                }
                return rep(ctx, node, 0, pos, pos, k, out);
            }
        }
        return false;
    }
};

// Ordered list of patterns applied like llama.cpp's unicode_regex_split (pieces are byte ranges).
class PreTokenizer {
public:
    PreTokenizer() = default;
    explicit PreTokenizer(const std::vector<std::string>& patterns) {
        for (const auto& p : patterns) regs_.push_back(std::make_shared<Regex>(p));
    }
    bool empty() const noexcept { return regs_.empty(); }
    std::size_t size() const noexcept { return regs_.size(); }

    // Split `text` into pieces (byte substrings) covering the whole input in order.
    std::vector<std::string_view> split(std::string_view text) const {
        std::vector<std::string_view> out;
        if (text.empty()) return out;
        std::vector<std::uint32_t> cps;
        std::vector<std::size_t> offs;
        decode_utf8(text, cps, offs);
        std::vector<std::pair<std::size_t, std::size_t>> segs{{0, cps.size()}}; // code-point ranges
        for (const auto& re : regs_) {
            std::vector<std::pair<std::size_t, std::size_t>> next;
            for (const auto& [b, e] : segs) {
                std::size_t p = b, gap = b;
                while (p < e) {
                    const long len = re->match_at(cps, p, e);
                    if (len > 0) {
                        if (gap < p) next.emplace_back(gap, p);
                        next.emplace_back(p, p + static_cast<std::size_t>(len));
                        p += static_cast<std::size_t>(len);
                        gap = p;
                    } else {
                        ++p;
                    }
                }
                if (gap < e) next.emplace_back(gap, e);
            }
            segs.swap(next);
        }
        out.reserve(segs.size());
        for (const auto& [b, e] : segs) out.push_back(text.substr(offs[b], offs[e] - offs[b]));
        return out;
    }

    // Pattern set for a GGUF `tokenizer.ggml.pre` name (mirrors llama.cpp's table; original HF regexes).
    static std::vector<std::string> patterns_for_pre(std::string_view pre) {
        static const std::string kContr = "(?i:'s|'t|'re|'ve|'m|'ll|'d)";
        static const std::string kWs = "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        static const std::string kGpt4oWords =
            "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
            "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?";
        if (pre == "llama3" || pre == "llama-v3" || pre == "llama-bpe" || pre == "falcon3" || pre == "dbrx" ||
            pre == "smaug-bpe" || pre == "lfm2") {
            return {kContr + "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|" + kWs};
        }
        if (pre == "qwen2" || pre == "deepseek-r1-qwen" || pre == "stablelm2" || pre == "megrez" || pre == "hunyuan") {
            return {kContr + "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|" + kWs};
        }
        if (pre == "qwen35" || pre == "qwen4") {
            return {kContr + "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|" + kWs};
        }
        if (pre == "gpt-4o" || pre == "llama4" || pre == "phi4" || pre == "o200k" || pre == "minimax-m2") {
            return {kGpt4oWords + "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|" + kWs};
        }
        if (pre == "tekken" || pre == "pixtral") {
            return {"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
                    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
                    "\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|" + kWs};
        }
        if (pre == "deepseek-v3") {
            return {"\\p{N}{1,3}", "[\\x{4e00}-\\x{9fa5}\\x{3040}-\\x{309f}\\x{30a0}-\\x{30ff}]+",
                    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*|" + kWs};
        }
        if (pre == "deepseek-llm") {
            return {"[\r\n]",
                    "\\s?[A-Za-z\u00b5\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u01ba\u01bc-\u01bf\u01c4-\u0293\u0295-\u02af"
                    "\u0370-\u0373\u0376\u0377\u037b-\u037d\u037f\u0386\u0388-\u038a\u038c\u038e-\u03a1\u03a3-\u03f5"
                    "\u03f7-\u0481\u048a-\u052f\u0531-\u0556\u10a0-\u10c5\u13a0-\u13f5\u13f8-\u13fd\u1c90-\u1cba"
                    "\u1cbd-\u1cbf\u1d00-\u1d2b\u1d6b-\u1d77\u1d79-\u1d9a\u1e00-\u1f15\u1f18-\u1f1d\u1f20-\u1f45"
                    "\u1f48-\u1f4d\u1f50-\u1f57\u1f59\u1f5b\u1f5d\u1f5f-\u1f7d\u1f80-\u1fb4\u1fb6-\u1fbc\u1fbe"
                    "\u1fc2-\u1fc4\u1fc6-\u1fcc\u1fd0-\u1fd3\u1fd6-\u1fdb\u1fe0-\u1fec\u1ff2-\u1ff4\u1ff6-\u1ffc"
                    "\u2102\u2107\u210a-\u2113\u2115\u2119-\u211d\u2124\u2126\u2128\u212a-\u212d\u212f-\u2134"
                    "\u2139\u213c-\u213f\u2145-\u2149\u214e\u2183\u2184\u2c00-\u2c7b\u2c7e-\u2ce4\u2ceb-\u2cee"
                    "\u2cf2\u2cf3\ua640-\ua66d\ua680-\ua69b\ua722-\ua76f\ua771-\ua787\ua78b-\ua78e\uab70-\uabbf"
                    "\ufb00-\ufb06\ufb13-\ufb17\uff21-\uff3a\uff41-\uff5a\U00010400-\U0001044f\U000104b0-\U000104d3"
                    "\U000104d8-\U000104fb\U00010c80-\U00010cb2\U00010cc0-\U00010cf2\U000118a0-\U000118df\U0001e900-\U0001e943]+",
                    "\\s?[!-/:-~\uff01-\uff0f\uff1a-\uff5e\u2018-\u201f\u3000-\u3002]+",
                    "\\s+$",
                    "[\u4e00-\u9fa5\u0800-\u4e00\uac00-\ud7ff]+",
                    "\\p{N}+"};
        }
        // gpt-2 and every unknown name: the GPT-2 ByteLevel regex
        return {"'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"};
    }

    // HF `ignore_merges` (llama.cpp sets it for these pre-tokenizer families)
    static bool ignores_merges(std::string_view pre) {
        return pre == "llama3" || pre == "llama-v3" || pre == "llama-bpe" || pre == "falcon3" || pre == "falcon-h1" ||
               pre == "midm-2.0" || pre == "lfm2" || pre == "deepseek-v3" || pre == "qwen35" || pre == "qwen4" ||
               pre == "bilge" || pre == "chatglm-bpe" || pre == "glm4" || pre == "glm5" || pre == "tekken" ||
               pre == "pixtral";
    }

private:
    std::vector<std::shared_ptr<Regex>> regs_;
};

} // namespace drex::unicode
