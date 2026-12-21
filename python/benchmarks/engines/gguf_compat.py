"""Make a GGUF usable by llama.cpp: append the tokenizer.ggml.* metadata it requires when the file lacks it.

The tensor bytes of the copy are bit-identical, so both engines run exactly the same weights.
(Moved unchanged from the pre-v5 scripts/bench_vs_llamacpp.py.)
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any, List, Tuple

_GGUF_SCALAR_SIZES = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8
}


def _gguf_read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _gguf_skip_val(f, vt: int) -> None:
    if vt == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, os.SEEK_CUR)
    elif vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et == 8:
            for _ in range(cnt):
                n = struct.unpack("<Q", f.read(8))[0]
                f.seek(n, os.SEEK_CUR)
        elif et in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[et] * cnt, os.SEEK_CUR)
        else:
            raise ValueError(f"Unsupported GGUF array element type: {et}")
    elif vt in _GGUF_SCALAR_SIZES:
        f.seek(_GGUF_SCALAR_SIZES[vt], os.SEEK_CUR)
    else:
        raise ValueError(f"Unsupported GGUF value type: {vt}")


def _gguf_write_str(out, s: str) -> None:
    b = s.encode("utf-8")
    out.write(struct.pack("<Q", len(b)))
    out.write(b)


def ensure_llamacpp_compatible_gguf(model_path: Path, cache_dir: Path) -> Path:
    """Return a GGUF path that has tokenizer.ggml.* keys required by llama.cpp.

    If `model_path` already contains `tokenizer.ggml.model` and `tokenizer.ggml.tokens`,
    it is returned directly. Otherwise a cached copy with tokenizer metadata appended
    (and bit-identical tensor bytes) is created in `cache_dir`.
    """
    with open(model_path, "rb") as f:
        if f.read(4) != b"GGUF":
            return model_path
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver != 3:
            return model_path
        kv_start = f.tell()
        keys_seen = set()
        for _ in range(n_kv):
            key = _gguf_read_str(f)
            keys_seen.add(key)
            vt = struct.unpack("<I", f.read(4))[0]
            _gguf_skip_val(f, vt)
        kv_end = f.tell()

        if "tokenizer.ggml.model" in keys_seen and "tokenizer.ggml.tokens" in keys_seen:
            return model_path

        cache_dir.mkdir(parents=True, exist_ok=True)
        out_gguf = cache_dir / f"{model_path.stem}-llamacpp.gguf"
        if out_gguf.exists() and out_gguf.stat().st_mtime >= model_path.stat().st_mtime:
            return out_gguf

        model_dir = model_path.parent
        tok_json = model_dir / "tokenizer.json"
        merges_txt = model_dir / "merges.txt"
        cfg_json = model_dir / "config.json"
        if not tok_json.exists() or not merges_txt.exists():
            raise FileNotFoundError(
                f"{model_path.name} lacks tokenizer.ggml.* metadata for llama.cpp and "
                f"tokenizer.json/merges.txt were not found in {model_dir}."
            )

        print(f"[Setup] Preparing llama.cpp-compatible GGUF copy (bit-identical tensors) -> {out_gguf.name} ...", flush=True)
        tj = json.loads(tok_json.read_text(encoding="utf-8"))
        cfg = json.loads(cfg_json.read_text(encoding="utf-8")) if cfg_json.exists() else {}

        vocab_size = int(cfg.get("vocab_size", 0))
        raw_vocab = tj.get("model", {}).get("vocab", {})
        max_tid = max([int(v) for v in raw_vocab.values()] + [int(it.get("id", 0)) for it in tj.get("added_tokens", [])] + [0])
        vocab_size = max(vocab_size, max_tid + 1)

        tokens = [f"<|extra_{i}|>" for i in range(vocab_size)]
        ttypes = [3] * vocab_size
        for tok, tid in raw_vocab.items():
            if 0 <= tid < vocab_size:
                tokens[tid] = tok
                ttypes[tid] = 1
        for item in tj.get("added_tokens", []):
            tid = int(item.get("id", -1))
            if 0 <= tid < vocab_size:
                tokens[tid] = item["content"]
                ttypes[tid] = 3 if item.get("special", False) else 1

        with open(merges_txt, "r", encoding="utf-8") as mf:
            merges = [ln.rstrip("\r\n") for ln in mf if ln.strip() and not ln.startswith("#version:")]

        eos_id = int(cfg.get("eos_token_id", 151645)) if isinstance(cfg.get("eos_token_id", 151645), int) else 151645
        bos_id = int(cfg.get("bos_token_id", 151643)) if isinstance(cfg.get("bos_token_id", 151643), int) else 151643

        extra_kvs: List[Tuple[str, Any]] = []
        if "tokenizer.ggml.model" not in keys_seen:
            extra_kvs.append(("tokenizer.ggml.model", ("str", "gpt2")))
        if "tokenizer.ggml.pre" not in keys_seen:
            extra_kvs.append(("tokenizer.ggml.pre", ("str", str(cfg.get("model_type", "qwen2")))))
        if "tokenizer.ggml.tokens" not in keys_seen:
            extra_kvs.append(("tokenizer.ggml.tokens", ("str_arr", tokens)))
        if "tokenizer.ggml.token_type" not in keys_seen:
            extra_kvs.append(("tokenizer.ggml.token_type", ("i32_arr", ttypes)))
        if "tokenizer.ggml.eos_token_id" not in keys_seen:
            extra_kvs.append(("tokenizer.ggml.eos_token_id", ("u32", eos_id)))
        if "tokenizer.ggml.bos_token_id" not in keys_seen:
            extra_kvs.append(("tokenizer.ggml.bos_token_id", ("u32", bos_id)))
        if "tokenizer.ggml.merges" not in keys_seen:
            extra_kvs.append(("tokenizer.ggml.merges", ("str_arr", merges)))

        ti_start = kv_end
        for _ in range(n_tensors):
            _gguf_read_str(f)
            ndim = struct.unpack("<I", f.read(4))[0]
            f.seek(8 * ndim + 4 + 8, os.SEEK_CUR)
        ti_end = f.tell()
        data_start = (ti_end + 31) & ~31

        f.seek(kv_start)
        raw_kv = f.read(kv_end - kv_start)
        f.seek(ti_start)
        raw_ti = f.read(ti_end - ti_start)

        with open(out_gguf, "wb") as out:
            out.write(b"GGUF")
            out.write(struct.pack("<IQQ", 3, n_tensors, n_kv + len(extra_kvs)))
            out.write(raw_kv)
            for k, (kind, val) in extra_kvs:
                _gguf_write_str(out, k)
                if kind == "str":
                    out.write(struct.pack("<I", 8))
                    _gguf_write_str(out, val)
                elif kind == "u32":
                    out.write(struct.pack("<II", 4, val))
                elif kind == "str_arr":
                    out.write(struct.pack("<IIQ", 9, 8, len(val)))
                    for s in val:
                        _gguf_write_str(out, s)
                elif kind == "i32_arr":
                    out.write(struct.pack("<IIQ", 9, 5, len(val)))
                    out.write(struct.pack(f"<{len(val)}i", *val))
            out.write(raw_ti)
            pos = out.tell()
            pad = ((pos + 31) & ~31) - pos
            if pad:
                out.write(b"\x00" * pad)
            f.seek(data_start)
            while True:
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    return out_gguf
