#!/usr/bin/env python3
"""Reference pieces for DREX's regex pre-tokenizer (tests/loader/test_tokenizer.cpp: pretokenizer_* tests).

Uses Python's `regex` module (full Unicode property support) as an independent oracle for the HF / tiktoken
pre-tokenizer patterns, applied with llama.cpp's multi-pattern semantics (each pattern splits the previous pieces,
unmatched gaps are kept). Writes tests/fixtures/tokenizer/pretokenizer_cases.json.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

try:
    import regex
except ImportError:
    sys.stderr.write("pip install regex\n")
    sys.exit(2)

HERE = Path(__file__).resolve().parent
CONTR = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
WS = r"\s*[\r\n]+|\s+(?!\S)|\s+"
GPT4O_WORDS = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+" + CONTR + "?|"
               r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*" + CONTR + "?")
PATTERNS = {
    "llama-bpe": [CONTR + r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|" + WS],
    "qwen2": [CONTR + r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|" + WS],
    "qwen35": [CONTR + r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|" + WS],
    "gpt-4o": [GPT4O_WORDS + r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|" + WS],
    "tekken": [r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
               r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
               r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|" + WS],
    "deepseek-v3": [r"\p{N}{1,3}", "[一-龥぀-ゟ゠-ヿ]+",
                    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|" + WS],
    "gpt-2": [r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"],
}

SAMPLES = [
    "Hello World", "HelloWorld", "IPhone 15 Pro", "don't STOP'S", "I'M HERE", "x = a/b/c\n", "/usr/local/bin\r\n",
    "Cửa Việt", "naïve café résumé", "Ünïcödé ÀÉÎÕÜ", "1234567890", "3.14159", "½ ¾ ²³", "٣٤٥ ۱۲۳", "Ⅻ Ⅳ",
    "你好，世界！", "日本語のテキストです。", "한국어 텍스트", "Привет, мир!", "Γειά σου Κόσμε", "مرحبا بالعالم",
    "🦙.cpp 😁👍🏽", "\t\ttabs  and   spaces\n\n\n", "   leading", "trailing   ", "a b c　d",
    "<|im_start|>user", "é̂ combining", "ǅungla ǈj ǋ", "ʰʲ ˢ modifier", "ɐɑɒ IPA", "𝒜𝓁𝓅𝒽𝒶 math",
    "$100 & 50% off!!", "--flag=value", "C++/Rust/Go", "'quoted' \"double\"", "what's up? it's 5pm",
]
ALPH = list("abcXYZ019 \t\n\r'/.-,!?$%_") + ["é", "ü", "ß", "Ä", "ǅ", "ʰ", "́", "٣", "½", "Ⅳ", "你", "の",
                                              "한", "П", "я", "Ω", "ω", "🦙", "😁", " ", "　", "。", "，", "“", "”"]


def split(patterns, text):
    segs = [(0, len(text))]
    for pat in patterns:
        rx = regex.compile(pat)
        nxt = []
        for b, e in segs:
            gap, pos = b, b
            sub = text[b:e]
            for m in rx.finditer(sub):
                if m.end() == m.start():
                    continue
                s, t = b + m.start(), b + m.end()
                if gap < s:
                    nxt.append((gap, s))
                nxt.append((s, t))
                gap = t
            if gap < e:
                nxt.append((gap, e))
        segs = nxt
    return [text[b:e] for b, e in segs]


def main() -> int:
    rng = random.Random(11)
    texts = list(SAMPLES)
    for _ in range(2000):
        texts.append("".join(rng.choice(ALPH) for _ in range(rng.randint(1, 24))))
    out = {name: [{"text": t, "pieces": split(pats, t)} for t in texts] for name, pats in PATTERNS.items()}
    dst = HERE.parents[2] / "tests" / "fixtures" / "tokenizer" / "pretokenizer_cases.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False))
    print(f"wrote {dst}: {len(texts)} strings x {len(PATTERNS)} pre-tokenizers (regex {regex.__version__})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
