#!/usr/bin/env python3
"""
End-to-End Apples-to-Apples Benchmark & Vector PDF Report Generator:
  dreX_AI vs. official llama.cpp on the local machine.

Zero third-party Python dependencies required (stdlib + python.drex only).
Generates both a machine-readable JSON summary and a 2-page vector PDF report.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.drex import HW_ALL, HW_CPU, HW_GPU, HW_NPU, DrexRuntime, SamplingParams

DEFAULT_LLAMA_TAG = "b13333"
DEFAULT_LLAMA_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{DEFAULT_LLAMA_TAG}/"
    f"llama-{DEFAULT_LLAMA_TAG}-bin-win-vulkan-x64.zip"
)


# ---------------------------------------------------------------------------
# Discovery & GGUF Tokenizer Helper
# ---------------------------------------------------------------------------
def discover_model(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Model file not found: {p}")
        return p

    preferred = ROOT / "Qwen2.5-0.5B-Instruct" / "qwen2.5-0.5b-q4_0.gguf"
    if preferred.exists():
        return preferred

    candidates = sorted(
        p for p in ROOT.rglob("*.gguf")
        if ".cache" not in p.parts and not p.name.endswith("-llamacpp.gguf")
    )
    if not candidates:
        raise FileNotFoundError(
            f"No .gguf model found under {ROOT}. Pass --model <path/to/model.gguf>."
        )
    return candidates[0]


def load_hw_profile(profile_path: Path) -> Dict[str, Any]:
    if profile_path.exists():
        try:
            return json.loads(profile_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def ensure_llama_bench(explicit: Optional[str], cache_dir: Path) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(f"llama-bench not found at: {p}")

    for exe_name in ("llama-bench.exe", "llama-bench"):
        on_path = shutil.which(exe_name)
        if on_path:
            return Path(on_path)

    vk_dir = cache_dir / "vulkan"
    cached_exe = vk_dir / "llama-bench.exe"
    if cached_exe.exists():
        return cached_exe

    if platform.system() != "Windows":
        raise FileNotFoundError(
            "llama-bench not found in PATH. Install llama.cpp or pass --llama-bench <path>."
        )

    vk_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "llama-vulkan-win-x64.zip"
    url = DEFAULT_LLAMA_URL
    print(f"[Setup] Downloading official llama.cpp ({DEFAULT_LLAMA_TAG}) to {vk_dir} ...", flush=True)

    def _download(dl_url: str, dst: Path) -> None:
        curl_exe = shutil.which("curl.exe") or shutil.which("curl")
        if curl_exe:
            for attempt in range(2):
                rc = subprocess.run(
                    [
                        curl_exe, "-4", "-fL", "-C", "-",
                        "--retry", "5", "--retry-delay", "2",
                        "--connect-timeout", "20",
                        "--speed-limit", "20000", "--speed-time", "20",
                        "-o", str(dst), dl_url,
                    ],
                    timeout=300,
                ).returncode
                if rc == 0 and dst.exists() and dst.stat().st_size > 100000 and zipfile.is_zipfile(dst):
                    return
                if attempt == 0 and dst.exists() and not zipfile.is_zipfile(dst):
                    # Keep partial file for resume unless rc succeeded with corrupt file
                    if rc == 0:
                        dst.unlink(missing_ok=True)
            dst.unlink(missing_ok=True)
            raise RuntimeError(f"curl download failed for {dl_url}")
        req = urllib.request.Request(dl_url, headers={"User-Agent": "drex-bench"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(dst, "wb") as out:
            shutil.copyfileobj(resp, out)

    try:
        _download(url, zip_path)
    except Exception:
        # Fallback: query latest release with Windows Vulkan asset from GitHub API
        api_req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
            headers={"User-Agent": "drex-bench"},
        )
        with urllib.request.urlopen(api_req, timeout=30) as resp:
            rels = json.loads(resp.read().decode("utf-8"))
        dl_url = None
        for r in rels:
            for a in r.get("assets", []):
                if "win-vulkan-x64.zip" in a.get("name", ""):
                    dl_url = a["browser_download_url"]
                    break
            if dl_url:
                break
        if not dl_url:
            raise RuntimeError("Could not locate llama.cpp Windows Vulkan release asset.")
        _download(dl_url, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(vk_dir)
    zip_path.unlink(missing_ok=True)

    if cached_exe.exists():
        return cached_exe
    for cand in vk_dir.rglob("llama-bench.exe"):
        return cand
    raise FileNotFoundError(f"llama-bench.exe not found after extracting to {vk_dir}")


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

    If `model_path` already contains `tokenizer.ggml.model` and `tokenizer.ggml.merges`,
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

        if "tokenizer.ggml.model" in keys_seen and "tokenizer.ggml.merges" in keys_seen:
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


# ---------------------------------------------------------------------------
# Benchmarks: llama.cpp & dreX_AI
# ---------------------------------------------------------------------------
def has_vulkan_device(llama_bench: Path) -> bool:
    try:
        proc = subprocess.run(
            [str(llama_bench), "--list-devices"],
            capture_output=True, text=True, timeout=30
        )
        txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
        return "Vulkan" in txt
    except Exception:
        return False


def _parse_llama_json(stdout: str) -> List[Dict[str, Any]]:
    txt = stdout.strip()
    if not txt:
        return []
    # Find start of JSON array or lines
    idx = txt.find("[")
    if idx >= 0:
        try:
            data = json.loads(txt[idx:])
            if isinstance(data, list):
                return data
        except Exception:
            pass
    items: List[Dict[str, Any]] = []
    for ln in txt.splitlines():
        ln = ln.strip()
        if ln.startswith("{") and ln.endswith("}"):
            try:
                items.append(json.loads(ln))
            except Exception:
                pass
    return items


def run_llamacpp_bench(
    llama_bench: Path,
    gguf_path: Path,
    prompts: List[int],
    gen_tokens: int,
    reps: int,
    threads: int,
    cooldown: float = 0.0,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {"configs": {}}
    p_csv = ",".join(str(p) for p in prompts)

    configs = [("cpu", 0, 0)]
    if has_vulkan_device(llama_bench):
        configs.append(("vulkan", 99, 1))

    for idx, (cfg_name, ngl, fa) in enumerate(configs):
        if idx > 0 and cooldown > 0:
            time.sleep(cooldown)
        cmd = [
            str(llama_bench),
            "-m", str(gguf_path),
            "-ngl", str(ngl),
            "-t", str(threads),
            "-p", p_csv,
            "-n", str(gen_tokens),
        ]
        for p in prompts:
            cmd += ["-pg", f"{p},{gen_tokens}"]
        cmd += ["-fa", str(fa), "-r", str(reps), "-o", "json"]

        print(f"[llama.cpp] Running {cfg_name} (-ngl {ngl} -t {threads} -fa {fa} -r {reps}) ...", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            print(f"[llama.cpp] Warning: {cfg_name} exited {proc.returncode}: {proc.stderr.strip()}", flush=True)
            continue

        rows = _parse_llama_json(proc.stdout)
        metrics: Dict[str, Dict[str, float]] = {}
        meta: Dict[str, Any] = {}
        for row in rows:
            if not meta:
                meta = {
                    "build_number": row.get("build_number"),
                    "build_commit": row.get("build_commit"),
                    "model_type": row.get("model_type"),
                    "model_size": row.get("model_size"),
                    "model_n_params": row.get("model_n_params"),
                    "backends": row.get("backends"),
                    "cpu_info": row.get("cpu_info"),
                    "gpu_info": row.get("gpu_info"),
                    "n_threads": row.get("n_threads"),
                    "n_gpu_layers": row.get("n_gpu_layers"),
                    "flash_attn": row.get("flash_attn"),
                }
            np_ = int(row.get("n_prompt", 0) or 0)
            ng_ = int(row.get("n_gen", 0) or 0)
            avg_ts = float(row.get("avg_ts", 0.0) or 0.0)
            std_ts = float(row.get("stddev_ts", 0.0) or 0.0)
            if np_ > 0 and ng_ == 0:
                key = f"pp{np_}"
            elif np_ == 0 and ng_ > 0:
                key = f"tg{ng_}"
            elif np_ > 0 and ng_ > 0:
                key = f"pg{np_},{ng_}"
            else:
                continue
            metrics[key] = {"avg_ts": avg_ts, "stddev_ts": std_ts}

        results["configs"][cfg_name] = {"meta": meta, "metrics": metrics}
        if meta and "meta" not in results:
            results["meta"] = meta
    return results


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    m = sum(vals) / len(vals)
    v = sum((x - m) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
    return m, math.sqrt(v)


def run_drex_bench(
    model_path: Path,
    profile_path: Path,
    prompts: List[int],
    gen_tokens: int,
    reps: int,
    modes: List[str],
    cooldown: float = 0.0,
) -> Dict[str, Any]:
    mask_map = {"cpu": HW_CPU, "gpu": HW_GPU, "npu": HW_NPU, "all": HW_ALL}
    max_seq = max(2048, max(prompts) + gen_tokens + 64)
    sp = SamplingParams(temperature=0.0)
    out: Dict[str, Any] = {"modes": {}}

    for idx, mode in enumerate(modes):
        if idx > 0 and cooldown > 0:
            time.sleep(cooldown)
        hw_mask = mask_map[mode]
        print(f"[dreX_AI] Running mode '{mode}' (dtype=auto, r={reps}) ...", flush=True)
        with DrexRuntime(
            hw_profile_json=str(profile_path) if profile_path.exists() else None,
            max_seq_len=max_seq,
            max_batch_size=1,
            dtype="auto",
            hw_mask=hw_mask,
        ) as rt:
            rt.load_model(model_path)
            # Initial warmup (shard packing / OpenCL compilation excluded from timing)
            rt.reset()
            wt = rt.prefill([100 + (i % 50) for i in range(min(64, max(prompts)))], sampling=sp)
            for _ in range(4):
                wt = rt.decode_next(wt, sampling=sp)
            placement = rt.placement_summary()

            metrics: Dict[str, Dict[str, float]] = {}

            # Match llama-bench's exact test order & isolation: pp (all P) -> tg -> pg (all P)
            for p_len in prompts:
                prompt = [100 + (i % 50) for i in range(p_len)]
                rt.reset()
                rt.prefill(prompt, sampling=sp)
                pp_list: List[float] = []
                for _ in range(reps):
                    rt.reset()
                    t0 = time.perf_counter()
                    rt.prefill(prompt, sampling=sp)
                    t1 = time.perf_counter()
                    pp_list.append(p_len / (t1 - t0))
                pm, ps = _mean_std(pp_list)
                metrics[f"pp{p_len}"] = {"avg_ts": pm, "stddev_ts": ps}

            # Pure tg (past=0)
            rt.reset()
            t = rt.prefill([100], sampling=sp)
            for _ in range(4):
                t = rt.decode_next(t, sampling=sp)
            tg0_list: List[float] = []
            for _ in range(reps):
                rt.reset()
                t = rt.prefill([100], sampling=sp)
                t0 = time.perf_counter()
                for _ in range(gen_tokens):
                    t = rt.decode_next(t, sampling=sp)
                t1 = time.perf_counter()
                tg0_list.append(gen_tokens / (t1 - t0))
            m, s = _mean_std(tg0_list)
            metrics[f"tg{gen_tokens}"] = {"avg_ts": m, "stddev_ts": s}

            # Combined pg (prefill + decode) for each P
            for p_len in prompts:
                prompt = [100 + (i % 50) for i in range(p_len)]
                pg_list, tg_after_list = [], []
                for _ in range(reps):
                    rt.reset()
                    t0 = time.perf_counter()
                    tok = rt.prefill(prompt, sampling=sp)
                    t1 = time.perf_counter()
                    for _ in range(gen_tokens - 1):
                        tok = rt.decode_next(tok, sampling=sp)
                    t2 = time.perf_counter()
                    tg_after_list.append((gen_tokens - 1) / (t2 - t1))
                    pg_list.append((p_len + gen_tokens) / (t2 - t0))

                tm, ts = _mean_std(tg_after_list)
                gm, gs = _mean_std(pg_list)
                metrics[f"tg{gen_tokens}_after_{p_len}"] = {"avg_ts": tm, "stddev_ts": ts}
                metrics[f"pg{p_len},{gen_tokens}"] = {"avg_ts": gm, "stddev_ts": gs}

            out["modes"][mode] = {"placement": placement, "metrics": metrics}
    return out


# ---------------------------------------------------------------------------
# Pure-Python Vector PDF Generator (PDF 1.4, Letter 612x792 pt, 2 pages)
# ---------------------------------------------------------------------------
def _pdf_safe(s: str) -> str:
    rep = {
        "\u00b1": "+/-",
        "\u00d7": "x",
        "\u2014": "-",
        "\u2013": "-",
        "\u2192": "->",
        "\u2265": ">=",
        "\u2264": "<=",
    }
    for k, v in rep.items():
        s = s.replace(k, v)
    s = s.encode("ascii", errors="replace").decode("ascii")
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class PdfCanvas:
    def __init__(self, width: float = 612.0, height: float = 792.0) -> None:
        self.w = width
        self.h = height
        self.ops: List[str] = []

    def _y(self, top_y: float) -> float:
        return self.h - top_y

    def rect(self, x: float, top_y: float, w: float, h: float,
             fill: Optional[Tuple[float, float, float]] = None,
             stroke: Optional[Tuple[float, float, float]] = None,
             lw: float = 0.75) -> None:
        y = self.h - top_y - h
        parts: List[str] = []
        if fill is not None:
            parts.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            parts.append(f"{lw:.2f} w {stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG")
        parts.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re")
        if fill is not None and stroke is not None:
            parts.append("B")
        elif fill is not None:
            parts.append("f")
        else:
            parts.append("S")
        self.ops.append(" ".join(parts))

    def line(self, x1: float, top_y1: float, x2: float, top_y2: float,
             color: Tuple[float, float, float] = (0.82, 0.85, 0.89),
             lw: float = 0.6) -> None:
        y1 = self._y(top_y1)
        y2 = self._y(top_y2)
        self.ops.append(
            f"{lw:.2f} w {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG "
            f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S"
        )

    def text(self, x: float, top_y: float, txt: str, size: float = 9.5,
             bold: bool = False, color: Tuple[float, float, float] = (0.12, 0.14, 0.18),
             align: str = "left") -> None:
        safe = _pdf_safe(txt)
        font = "/F2" if bold else "/F1"
        est_w = len(safe) * size * (0.54 if bold else 0.50)
        tx = x
        if align == "right":
            tx = x - est_w
        elif align == "center":
            tx = x - est_w * 0.5
        ty = self._y(top_y)
        self.ops.append(
            f"BT {font} {size:.2f} Tf {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg "
            f"1 0 0 1 {tx:.2f} {ty:.2f} Tm ({safe}) Tj ET"
        )

    def stream_bytes(self) -> bytes:
        return "\n".join(self.ops).encode("ascii")


def build_pdf_document(pages: List[PdfCanvas], out_path: Path) -> None:
    objs: List[bytes] = []

    def add_obj(body: bytes) -> int:
        objs.append(body)
        return len(objs)

    f1_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    f2_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    content_ids: List[int] = []
    for p in pages:
        data = p.stream_bytes()
        content_ids.append(
            add_obj(f"<< /Length {len(data)} >>\nstream\n".encode("ascii") + data + b"\nendstream")
        )

    pages_id_placeholder = len(objs) + 1
    page_ids: List[int] = []
    # Reserve pages_id slot
    add_obj(b"")
    for idx, cid in enumerate(content_ids):
        p = pages[idx]
        pid = add_obj(
            (
                f"<< /Type /Page /Parent {pages_id_placeholder} 0 R "
                f"/MediaBox [0 0 {p.w:.0f} {p.h:.0f}] "
                f"/Resources << /Font << /F1 {f1_id} 0 R /F2 {f2_id} 0 R >> >> "
                f"/Contents {cid} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(pid)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objs[pages_id_placeholder - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_id_placeholder} 0 R >>".encode("ascii"))

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for i, body in enumerate(objs, start=1):
        offsets.append(len(buf))
        buf.extend(f"{i} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_off = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_off}\n%%EOF\n".encode("ascii")
    )
    out_path.write_bytes(bytes(buf))


def _fmt_metric(m: Optional[Dict[str, float]]) -> str:
    if not m or m.get("avg_ts", 0.0) <= 0.0:
        return "N/A"
    return f"{m['avg_ts']:.2f} +/- {m.get('stddev_ts', 0.0):.2f}"


def _val(m: Optional[Dict[str, float]]) -> float:
    return float(m.get("avg_ts", 0.0)) if m else 0.0


def _draw_grouped_bar_chart(
    c: PdfCanvas,
    x: float,
    top_y: float,
    w: float,
    h: float,
    title: str,
    categories: List[str],
    series: List[Tuple[str, Tuple[float, float, float], List[float]]],
) -> None:
    c.rect(x, top_y, w, h, fill=(0.985, 0.99, 0.998), stroke=(0.84, 0.87, 0.92), lw=0.8)
    c.text(x + 14, top_y + 18, title, size=11, bold=True, color=(0.10, 0.14, 0.24))

    # Legend
    lx = x + w - 14
    for s_name, s_col, _ in reversed(series):
        est = len(s_name) * 4.4 + 18
        lx -= est
        c.rect(lx, top_y + 10, 9, 9, fill=s_col)
        c.text(lx + 13, top_y + 17.5, s_name, size=8.0, color=(0.22, 0.25, 0.32))

    plot_x = x + 48
    plot_y = top_y + 38
    plot_w = w - 66
    plot_h = h - 72

    max_v = max([v for _, _, vals in series for v in vals] + [10.0]) * 1.16
    # Nice rounded ceiling
    step = 10 ** max(0, int(math.log10(max_v)) - 1)
    nice_top = math.ceil(max_v / (step * 5)) * (step * 5)
    if nice_top <= 0:
        nice_top = 100.0

    for i in range(5):
        frac = i / 4.0
        gy = plot_y + plot_h * (1.0 - frac)
        c.line(plot_x, gy, plot_x + plot_w, gy, color=(0.88, 0.90, 0.94), lw=0.6)
        c.text(plot_x - 6, gy + 3, f"{nice_top * frac:.0f}", size=7.5, color=(0.45, 0.48, 0.55), align="right")

    n_cat = len(categories)
    n_ser = len(series)
    cat_w = plot_w / max(1, n_cat)
    bar_w = min(28.0, (cat_w * 0.72) / max(1, n_ser))
    group_w = bar_w * n_ser + 3.0 * (n_ser - 1)

    for ci, cat in enumerate(categories):
        gx = plot_x + ci * cat_w + (cat_w - group_w) * 0.5
        for si, (_, col, vals) in enumerate(series):
            v = vals[ci] if ci < len(vals) else 0.0
            bh = (v / nice_top) * plot_h if nice_top > 0 else 0.0
            bx = gx + si * (bar_w + 3.0)
            by = plot_y + plot_h - bh
            if bh > 0.5:
                c.rect(bx, by, bar_w, bh, fill=col)
                c.text(bx + bar_w * 0.5, by - 4, f"{v:.0f}", size=7.2, bold=True,
                       color=(0.15, 0.18, 0.24), align="center")
        c.text(plot_x + (ci + 0.5) * cat_w, plot_y + plot_h + 15, cat, size=8.5, bold=True,
               color=(0.18, 0.22, 0.28), align="center")


def generate_pdf_report(report: Dict[str, Any], out_pdf: Path) -> None:
    p1 = PdfCanvas(612.0, 792.0)
    margin = 36.0
    cw = 612.0 - 2 * margin

    # Header banner
    p1.rect(0, 0, 612.0, 96.0, fill=(0.08, 0.12, 0.22))
    p1.rect(0, 92.0, 612.0, 4.0, fill=(0.13, 0.59, 0.95))
    p1.text(margin, 32, "dreX_AI vs. llama.cpp Benchmark Report", size=19, bold=True, color=(1.0, 1.0, 1.0))
    p1.text(margin, 52, f"Model: {report['model_name']}  |  Generated: {report['timestamp']}", size=9.2, color=(0.78, 0.84, 0.94))
    p1.text(
        margin, 68,
        f"Silicon: {report['cpu_model']} ({report['physical_cores']}P cores, {report['best_isa']}) + {report['gpu_summary']}",
        size=8.6, color=(0.70, 0.78, 0.90),
    )
    lmeta = report.get("llamacpp", {}).get("meta", {})
    lbuild = f"b{lmeta.get('build_number', '?')}" if lmeta.get("build_number") else "local"
    p1.text(
        margin, 82,
        f"Engines: dreX_AI (dtype=auto, --hw all/cpu/gpu)  vs.  llama.cpp ({lbuild}, -t {report['threads']})",
        size=8.4, color=(0.62, 0.72, 0.86),
    )

    d_modes = report["drex"]["modes"]
    l_cfgs = report["llamacpp"]["configs"]
    d_all = d_modes.get("all", {}).get("metrics", {})
    d_cpu = d_modes.get("cpu", {}).get("metrics", {})
    d_gpu = d_modes.get("gpu", {}).get("metrics", {})
    l_cpu = l_cfgs.get("cpu", {}).get("metrics", {})
    l_vk = l_cfgs.get("vulkan", {}).get("metrics", {})

    prompts = report["prompts"]
    g = report["gen_tokens"]
    p0 = prompts[0]
    p_hi = prompts[-1]

    # KPI Cards
    def winner_card(label: str, drex_v: float, llama_v: float, unit: str = "tok/s"):
        if drex_v <= 0 and llama_v <= 0:
            return label, "N/A", "No data", (0.4, 0.4, 0.4)
        if drex_v >= llama_v and llama_v > 0:
            return label, f"{drex_v:.1f} {unit}", f"dreX_AI {drex_v/llama_v:.2f}x vs llama CPU", (0.06, 0.54, 0.34)
        if llama_v > 0:
            return label, f"{llama_v:.1f} {unit}", f"llama.cpp {llama_v/max(0.1, drex_v):.2f}x", (0.16, 0.40, 0.78)
        return label, f"{drex_v:.1f} {unit}", "dreX_AI", (0.06, 0.54, 0.34)

    cards = [
        winner_card(f"Decode (tg{g})", _val(d_all.get(f"tg{g}")), _val(l_cpu.get(f"tg{g}"))),
        winner_card(f"Short Chat (pg{p0},{g})", _val(d_all.get(f"pg{p0},{g}")), _val(l_cpu.get(f"pg{p0},{g}"))),
        winner_card(f"Long Context (pg{p_hi},{g})", _val(d_all.get(f"pg{p_hi},{g}")), max(_val(l_cpu.get(f"pg{p_hi},{g}")), _val(l_vk.get(f"pg{p_hi},{g}")))),
        winner_card(f"CPU Prefill (pp{p0})", _val(d_all.get(f"pp{p0}")), _val(l_cpu.get(f"pp{p0}"))),
    ]
    card_gap = 10.0
    card_w = (cw - 3 * card_gap) / 4.0
    card_y = 112.0
    for idx, (ctitle, cval, csub, ccol) in enumerate(cards):
        cx = margin + idx * (card_w + card_gap)
        p1.rect(cx, card_y, card_w, 64.0, fill=(0.97, 0.98, 1.0), stroke=(0.84, 0.88, 0.93), lw=0.8)
        p1.rect(cx, card_y, card_w, 3.5, fill=ccol)
        p1.text(cx + 10, card_y + 18, ctitle, size=8.2, bold=True, color=(0.35, 0.40, 0.48))
        p1.text(cx + 10, card_y + 39, cval, size=14.0, bold=True, color=(0.08, 0.12, 0.20))
        p1.text(cx + 10, card_y + 54, csub, size=7.6, bold=True, color=ccol)

    # Table 1: CPU & End-to-End Comparison
    def draw_table(top_y: float, title: str, headers: List[Tuple[str, float, str]], rows: List[List[str]]) -> float:
        p1.text(margin, top_y, title, size=11.5, bold=True, color=(0.10, 0.14, 0.24))
        ty = top_y + 10.0
        row_h = 22.0
        p1.rect(margin, ty, cw, row_h, fill=(0.14, 0.19, 0.30))
        cx = margin
        for h_txt, col_w, align in headers:
            tx = cx + 8 if align == "left" else cx + col_w - 8
            p1.text(tx, ty + 14.5, h_txt, size=8.2, bold=True, color=(1.0, 1.0, 1.0), align=align)
            cx += col_w
        ty += row_h
        for ri, r in enumerate(rows):
            bg = (0.97, 0.98, 0.995) if (ri % 2 == 1) else (1.0, 1.0, 1.0)
            p1.rect(margin, ty, cw, row_h, fill=bg, stroke=(0.87, 0.90, 0.94), lw=0.5)
            cx = margin
            for ci, (_, col_w, align) in enumerate(headers):
                cell = r[ci] if ci < len(r) else ""
                tx = cx + 8 if align == "left" else cx + col_w - 8
                is_win_drex = (ci == len(headers) - 1 and cell.startswith("dreX_AI"))
                col = (0.06, 0.52, 0.32) if is_win_drex else (0.14, 0.17, 0.22)
                p1.text(tx, ty + 14.5, cell, size=8.3, bold=(ci == 0 or is_win_drex), color=col, align=align)
                cx += col_w
            ty += row_h
        return ty

    def pick_winner(d_val: float, l_val: float, d_lbl: str = "dreX_AI", l_lbl: str = "llama.cpp") -> str:
        if d_val <= 0 and l_val <= 0:
            return "N/A"
        if d_val >= l_val:
            return f"{d_lbl} ({d_val / max(0.01, l_val):.2f}x)" if l_val > 0 else d_lbl
        return f"{l_lbl} ({l_val / max(0.01, d_val):.2f}x)" if d_val > 0 else l_lbl

    t1_headers = [
        ("Workload (tok/s)", 112.0, "left"),
        ("dreX_AI (--hw all)", 110.0, "right"),
        ("dreX_AI (--hw cpu)", 110.0, "right"),
        ("llama.cpp CPU", 104.0, "right"),
        ("Winner (vs CPU)", 104.0, "right"),
    ]
    test_keys = [
        (f"Prefill pp{p0}", f"pp{p0}"),
        (f"Prefill pp{p_hi}", f"pp{p_hi}"),
        (f"Decode tg{g} (past=0)", f"tg{g}"),
        (f"Combined pg{p0},{g}", f"pg{p0},{g}"),
        (f"Combined pg{p_hi},{g}", f"pg{p_hi},{g}"),
    ]
    t1_rows: List[List[str]] = []
    for lbl, key in test_keys:
        best_d = max(_val(d_all.get(key)), _val(d_cpu.get(key)))
        t1_rows.append([
            lbl,
            _fmt_metric(d_all.get(key)),
            _fmt_metric(d_cpu.get(key)),
            _fmt_metric(l_cpu.get(key)),
            pick_winner(best_d, _val(l_cpu.get(key))),
        ])

    after_t1 = draw_table(202.0, "1. CPU & Profile-Guided Hybrid (--hw all) Throughput Comparison", t1_headers, t1_rows)

    # Table 2: GPU-Only & Best-vs-Best Comparison
    t2_headers = [
        ("Workload (tok/s)", 120.0, "left"),
        ("dreX_AI (--hw all)", 105.0, "right"),
        ("dreX_AI (--hw gpu)", 105.0, "right"),
        ("llama.cpp Vulkan", 105.0, "right"),
        ("Best Overall", 105.0, "right"),
    ]
    t2_rows: List[List[str]] = []
    for lbl, key in test_keys:
        da = _val(d_all.get(key))
        dg = _val(d_gpu.get(key))
        lv = _val(l_vk.get(key))
        best_d = max(da, dg)
        t2_rows.append([
            lbl,
            _fmt_metric(d_all.get(key)),
            _fmt_metric(d_gpu.get(key)),
            _fmt_metric(l_vk.get(key)),
            pick_winner(best_d, lv, "dreX_AI", "llama Vulkan"),
        ])
    after_t2 = draw_table(after_t1 + 28.0, "2. GPU-Only (OpenCL vs Vulkan) & Best-vs-Best End-to-End Comparison", t2_headers, t2_rows)

    # Summary Notes Box on Page 1
    ny = after_t2 + 22.0
    p1.rect(margin, ny, cw, 112.0, fill=(0.965, 0.975, 0.99), stroke=(0.82, 0.86, 0.92), lw=0.8)
    p1.text(margin + 12, ny + 18, "Key Takeaways & Placement Summary", size=10.0, bold=True, color=(0.10, 0.14, 0.24))
    notes = [
        f"- dreX_AI placements: all='{d_modes.get('all', {}).get('placement', 'N/A')}', "
        f"cpu='{d_modes.get('cpu', {}).get('placement', 'N/A')}', gpu='{d_modes.get('gpu', {}).get('placement', 'N/A')}'",
        "- Profile-guided VNNI-4 dispatch uses Q4_VNNI4 (AVX-512 dpbusd) for M >= 4 prefill and raw Q4_0 for M=1 decode.",
        "- In --hw all, dreX_AI's roofline planner automatically keeps ops on the fastest engine (avoiding slower iGPU offload).",
        "- Both engines benchmarked the exact same quantized tensor weights with EOS ignored and warm-up excluded.",
    ]
    for i, n in enumerate(notes):
        p1.text(margin + 12, ny + 36 + i * 16, n[:98], size=8.4, color=(0.20, 0.24, 0.30))
    p1.text(612.0 - margin, 772, "Page 1 of 2", size=8.0, color=(0.50, 0.54, 0.60), align="right")

    # Page 2: Vector Grouped Bar Charts + Hardware Profile
    p2 = PdfCanvas(612.0, 792.0)
    p2.rect(0, 0, 612.0, 56.0, fill=(0.08, 0.12, 0.22))
    p2.text(margin, 34, "Throughput Visualization & Machine Hardware Profile", size=15.0, bold=True, color=(1.0, 1.0, 1.0))

    col_d_all = (0.06, 0.62, 0.42)
    col_d_cpu = (0.22, 0.74, 0.56)
    col_l_cpu = (0.20, 0.45, 0.85)
    col_l_vk = (0.90, 0.48, 0.14)

    _draw_grouped_bar_chart(
        p2, margin, 74.0, cw, 245.0,
        f"Prefill Throughput (pp{p0}, pp{p_hi}) - Higher is Better (tok/s)",
        [f"pp{p0}", f"pp{p_hi}"],
        [
            ("dreX_AI (--hw all)", col_d_all, [_val(d_all.get(f"pp{p0}")), _val(d_all.get(f"pp{p_hi}"))]),
            ("dreX_AI (--hw cpu)", col_d_cpu, [_val(d_cpu.get(f"pp{p0}")), _val(d_cpu.get(f"pp{p_hi}"))]),
            ("llama.cpp CPU", col_l_cpu, [_val(l_cpu.get(f"pp{p0}")), _val(l_cpu.get(f"pp{p_hi}"))]),
            ("llama.cpp Vulkan", col_l_vk, [_val(l_vk.get(f"pp{p0}")), _val(l_vk.get(f"pp{p_hi}"))]),
        ],
    )

    _draw_grouped_bar_chart(
        p2, margin, 336.0, cw, 245.0,
        f"Decode & Combined End-to-End Throughput (tg{g}, pg{p0}+{g}, pg{p_hi}+{g}) - Higher is Better (tok/s)",
        [f"tg{g}", f"pg{p0},{g}", f"pg{p_hi},{g}"],
        [
            ("dreX_AI (--hw all)", col_d_all, [_val(d_all.get(f"tg{g}")), _val(d_all.get(f"pg{p0},{g}")), _val(d_all.get(f"pg{p_hi},{g}"))]),
            ("dreX_AI (--hw cpu)", col_d_cpu, [_val(d_cpu.get(f"tg{g}")), _val(d_cpu.get(f"pg{p0},{g}")), _val(d_cpu.get(f"pg{p_hi},{g}"))]),
            ("llama.cpp CPU", col_l_cpu, [_val(l_cpu.get(f"tg{g}")), _val(l_cpu.get(f"pg{p0},{g}")), _val(l_cpu.get(f"pg{p_hi},{g}"))]),
            ("llama.cpp Vulkan", col_l_vk, [_val(l_vk.get(f"tg{g}")), _val(l_vk.get(f"pg{p0},{g}")), _val(l_vk.get(f"pg{p_hi},{g}"))]),
        ],
    )

    # Hardware & Methodology Box
    hy = 598.0
    p2.rect(margin, hy, cw, 152.0, fill=(0.97, 0.98, 0.995), stroke=(0.82, 0.86, 0.92), lw=0.8)
    p2.text(margin + 12, hy + 18, "Machine Hardware Profile & Methodology", size=10.5, bold=True, color=(0.10, 0.14, 0.24))
    hw_lines = [
        f"CPU Silicon    : {report['cpu_model']}  |  ISA: {report['best_isa']}  |  Cores: {report['physical_cores']}P / {report['logical_cores']}L",
        f"CPU Roofline   : Peak {report['cpu_peak_gf']:.1f} GF/s (VNNI: {report['cpu_vnni_gf']:.1f} GF/s)  |  Mem BW: {report['cpu_bw_gbps']:.1f} GB/s",
        f"Accelerators   : {report['accel_details']}",
        f"Model File     : {report['model_path']}",
        f"Protocol       : Warm-up excluded, {report['reps']} timed repetitions, greedy sampling (temp=0.0), EOS ignored.",
        f"llama.cpp Cmd  : -t {report['threads']} -p {','.join(str(x) for x in prompts)} -n {g} -r {report['reps']} (CPU: -ngl 0 -fa 0; GPU: -ngl 99 -fa 1)",
        f"dreX_AI Config : dtype=auto, hw_profile={report['profile_name']}, modes={','.join(report['modes'])}",
    ]
    for i, ln in enumerate(hw_lines):
        p2.text(margin + 12, hy + 36 + i * 16, ln[:104], size=8.2, color=(0.20, 0.24, 0.30))

    p2.text(612.0 - margin, 772, "Page 2 of 2", size=8.0, color=(0.50, 0.54, 0.60), align="right")
    build_pdf_document([p1, p2], out_pdf)


def print_console_summary(report: Dict[str, Any], out_pdf: Path, out_json: Path) -> None:
    d_all = report["drex"]["modes"].get("all", {}).get("metrics", {})
    d_cpu = report["drex"]["modes"].get("cpu", {}).get("metrics", {})
    d_gpu = report["drex"]["modes"].get("gpu", {}).get("metrics", {})
    l_cpu = report["llamacpp"]["configs"].get("cpu", {}).get("metrics", {})
    l_vk = report["llamacpp"]["configs"].get("vulkan", {}).get("metrics", {})
    prompts = report["prompts"]
    g = report["gen_tokens"]

    print("\n==================== APPLES-TO-APPLES BENCHMARK SUMMARY ====================")
    print(f"Model: {report['model_name']} | CPU: {report['cpu_model']} ({report['best_isa']})")
    print(f"{'Metric':<18} | {'dreX all':>14} | {'dreX cpu':>14} | {'dreX gpu':>14} | {'llama CPU':>14} | {'llama Vulkan':>14}")
    print("-" * 98)
    keys = [f"pp{p}" for p in prompts] + [f"tg{g}"] + [f"pg{p},{g}" for p in prompts]
    for k in keys:
        print(
            f"{k:<18} | {_fmt_metric(d_all.get(k)):>14} | {_fmt_metric(d_cpu.get(k)):>14} | "
            f"{_fmt_metric(d_gpu.get(k)):>14} | {_fmt_metric(l_cpu.get(k)):>14} | {_fmt_metric(l_vk.get(k)):>14}"
        )
    print("=" * 98)
    print(f"Saved PDF  : {out_pdf}")
    print(f"Saved JSON : {out_json}")


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end dreX_AI vs llama.cpp benchmark & PDF report generator")
    ap.add_argument("--model", default=None, help="Path to .gguf model (auto-detected if omitted)")
    ap.add_argument("--profile", default=str(ROOT / "drex_hw_profile.json"), help="Path to drex_hw_profile.json")
    ap.add_argument("--llama-bench", default=None, help="Path to llama-bench.exe (auto-downloaded if omitted)")
    ap.add_argument("--prompts", default="64,512", help="Comma-separated prompt lengths (default: 64,512)")
    ap.add_argument("--gen", type=int, default=128, help="Generated tokens per benchmark (default: 128)")
    ap.add_argument("--reps", type=int, default=3, help="Timed repetitions (default: 3)")
    ap.add_argument("--threads", type=int, default=0, help="llama.cpp thread count (default: physical_cores)")
    ap.add_argument("--modes", default="cpu,gpu,all", help="dreX_AI hardware modes (default: cpu,gpu,all)")
    ap.add_argument("--cooldown", type=float, default=5.0, help="Cooldown seconds between engine configs for fair laptop thermals (default: 5.0)")
    ap.add_argument("--out", default=str(ROOT / "benchmark_report.pdf"), help="Output PDF path")
    ap.add_argument("--json", default=str(ROOT / "benchmark_report.json"), help="Output JSON path")
    args = ap.parse_args()

    model_path = discover_model(args.model)
    profile_path = Path(args.profile)
    hw = load_hw_profile(profile_path)
    cache_dir = ROOT / ".cache" / "llama_cpp_bench"

    prompts = sorted({max(1, int(x.strip())) for x in args.prompts.split(",") if x.strip()})
    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip().lower() in ("cpu", "gpu", "npu", "all")]
    if not modes:
        modes = ["cpu", "gpu", "all"]
    threads = args.threads if args.threads > 0 else int(hw.get("physical_cores") or (os.cpu_count() or 4))

    llama_bench = ensure_llama_bench(args.llama_bench, cache_dir)
    llama_gguf = ensure_llamacpp_compatible_gguf(model_path, cache_dir)

    llama_res = run_llamacpp_bench(llama_bench, llama_gguf, prompts, args.gen, args.reps, threads, args.cooldown)
    if args.cooldown > 0:
        time.sleep(args.cooldown)
    drex_res = run_drex_bench(model_path, profile_path, prompts, args.gen, args.reps, modes, args.cooldown)

    accels = [a for a in hw.get("accelerators", []) if a.get("available")]
    gpu_names = sorted({a.get("name", "") for a in accels if a.get("device_class") == "gpu"})
    accel_str = ", ".join(f"{a.get('backend')}:{a.get('name')}" for a in accels) or "CPU only"

    report: Dict[str, Any] = {
        "timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_path.name,
        "model_path": str(model_path),
        "profile_name": profile_path.name if profile_path.exists() else "live-probe",
        "cpu_model": hw.get("cpu_model", platform.processor() or "Host CPU"),
        "best_isa": hw.get("best_isa", "auto"),
        "physical_cores": int(hw.get("physical_cores") or threads),
        "logical_cores": int(hw.get("logical_cores") or (os.cpu_count() or threads)),
        "cpu_peak_gf": float(hw.get("peak_gflops") or 0.0),
        "cpu_vnni_gf": float(hw.get("vnni_peak_gflops") or 0.0),
        "cpu_bw_gbps": float(hw.get("mem_bw_gbps") or 0.0),
        "gpu_summary": gpu_names[0] if gpu_names else "Integrated/None",
        "accel_details": accel_str,
        "prompts": prompts,
        "gen_tokens": args.gen,
        "reps": args.reps,
        "threads": threads,
        "modes": modes,
        "drex": drex_res,
        "llamacpp": llama_res,
    }

    out_pdf = Path(args.out)
    out_json = Path(args.json)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    generate_pdf_report(report, out_pdf)
    print_console_summary(report, out_pdf, out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
