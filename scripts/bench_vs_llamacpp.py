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
DEFAULT_TECTONIC_URL = (
    "https://github.com/tectonic-typesetting/tectonic/releases/download/"
    "tectonic%400.17.0/tectonic-0.17.0-x86_64-pc-windows-msvc.zip"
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
    warmups: int = 2,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {"configs": {}}
    p_csv = ",".join(str(p) for p in prompts)

    configs = [("cpu", 0, 0)]
    if has_vulkan_device(llama_bench):
        configs.append(("vulkan", 99, 1))

    for idx, (cfg_name, ngl, fa) in enumerate(configs):
        if idx > 0 and cooldown > 0:
            time.sleep(cooldown)
        # Warmups are full runs of the same test. llama-bench keeps the samples in order, so the first
        # `warmups` of them are dropped; its own single warmup is off, or it would get one more than dreX.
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
        cmd += ["-fa", str(fa), "-r", str(warmups + reps), "--no-warmup", "--delay", str(math.ceil(cooldown)), "-o", "json"]

        print(f"[llama.cpp] Running {cfg_name} (-ngl {ngl} -t {threads} -fa {fa}, {warmups} warmups + {reps} timed) ...", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=6 * 3600)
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
            samples = [float(x) for x in row.get("samples_ts") or []]
            if len(samples) != warmups + reps:
                raise RuntimeError(f"llama-bench returned {len(samples)} samples, expected {warmups + reps}")
            samples = samples[warmups:]
            avg_ts, std_ts = _mean_std(samples)
            if np_ > 0 and ng_ == 0:
                key = f"pp{np_}"
            elif np_ == 0 and ng_ > 0:
                key = f"tg{ng_}"
            elif np_ > 0 and ng_ > 0:
                key = f"pg{np_},{ng_}"
            else:
                continue
            metrics[key] = {"avg_ts": avg_ts, "stddev_ts": std_ts, "samples": samples}

        results["configs"][cfg_name] = {"meta": meta, "metrics": metrics}
        if meta and "meta" not in results:
            results["meta"] = meta
    return results


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    m = sum(vals) / len(vals)
    v = sum((x - m) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
    return m, math.sqrt(v)


MODE_MASKS = {"cpu": HW_CPU, "gpu": HW_GPU, "npu": HW_NPU, "all": HW_ALL}


def bench_context(prompts: List[int], gen_tokens: int) -> int:
    return max(2048, max(prompts) + gen_tokens + 64)


def _runtime(profile_path: Path, max_seq: int, hw_mask: int, lib: Optional[str], tune: Optional[str] = None) -> DrexRuntime:
    return DrexRuntime(
        hw_profile_json=str(profile_path) if profile_path.exists() else None,
        max_seq_len=max_seq,
        max_batch_size=1,
        dtype="auto",
        hw_mask=hw_mask,
        lib_path=lib,
        tune=tune,
    )


def settle_strategy(model_path: Path, profile_path: Path, max_seq: int, hw_mask: int, deep: bool,
                    lib: Optional[str] = None) -> Dict[str, Any]:
    """Start the engine until its own tuning is finished, so no measured run includes or follows tuning.

    Each start spends at most its startup budget. `deep` runs the explicit long search first.
    """
    history: List[Dict[str, Any]] = []
    for i in range(12):
        tune = "deep" if deep and i == 0 else None
        with _runtime(profile_path, max_seq, hw_mask, lib, tune) as rt:
            rt.load_model(model_path)
            if not rt.strategy_summary():
                break  # no tuner in this library, or nothing to tune
            rep = rt.strategy_report()
            history.append({"mode": tune or "auto", "seconds": rep.get("seconds", 0.0),
                            "measured": rep.get("measured", False), "note": rep.get("note", ""), "report": rep})
            print(f"[dreX_AI]   start {i + 1} ({history[-1]['mode']}): {rep.get('seconds', 0.0):.1f} s, "
                  f"{rt.strategy_summary()} - {rep.get('note', '')}", flush=True)
            if rep.get("from_cache") and not rep.get("measured"):
                break
    return {"tuning_starts": [h for h in history if h["measured"]]}


def run_drex_bench(
    model_path: Path,
    profile_path: Path,
    prompts: List[int],
    gen_tokens: int,
    reps: int,
    modes: List[str],
    cooldown: float = 0.0,
    warmups: int = 2,
    tuned: Optional[Dict[str, Dict[str, Any]]] = None,
    lib: Optional[str] = None,
) -> Dict[str, Any]:
    max_seq = bench_context(prompts, gen_tokens)
    sp = SamplingParams(temperature=0.0)
    out: Dict[str, Any] = {"modes": {}}
    for mode in modes:
        time.sleep(cooldown)
        print(f"[dreX_AI] Running mode '{mode}' (dtype=auto, {warmups} warmups + {reps} timed) ...", flush=True)
        with _runtime(profile_path, max_seq, MODE_MASKS[mode], lib) as rt:
            rt.load_model(model_path)
            strategy: Dict[str, Any] = {}
            if rt.strategy_summary():
                strategy = {"summary": rt.strategy_summary(), "report": rt.strategy_report(), **(tuned or {}).get(mode, {})}
                print(f"[dreX_AI] Strategy: {strategy['summary']} "
                      f"(tuning took {strategy['report'].get('seconds', 0.0):.1f} s)", flush=True)

            # One run of a test returns a rate per metric: {metric: tokens per second}
            def run_pp(p_len: int) -> Dict[str, float]:
                prompt = [100 + (i % 50) for i in range(p_len)]
                rt.reset()
                t0 = time.perf_counter()
                rt.prefill(prompt, sampling=sp)
                return {f"pp{p_len}": p_len / (time.perf_counter() - t0)}

            def run_tg() -> Dict[str, float]:
                rt.reset()
                tok = rt.prefill([100], sampling=sp)
                t0 = time.perf_counter()
                for _ in range(gen_tokens):
                    tok = rt.decode_next(tok, sampling=sp)
                return {f"tg{gen_tokens}": gen_tokens / (time.perf_counter() - t0)}

            def run_pg(p_len: int) -> Dict[str, float]:
                prompt = [100 + (i % 50) for i in range(p_len)]
                rt.reset()
                t0 = time.perf_counter()
                tok = rt.prefill(prompt, sampling=sp)
                t1 = time.perf_counter()
                for _ in range(gen_tokens - 1):
                    tok = rt.decode_next(tok, sampling=sp)
                t2 = time.perf_counter()
                return {f"tg{gen_tokens}_after_{p_len}": (gen_tokens - 1) / (t2 - t1),
                        f"pg{p_len},{gen_tokens}": (p_len + gen_tokens) / (t2 - t0)}

            metrics: Dict[str, Dict[str, Any]] = {}

            def bench(run: Any, *args: int) -> None:
                time.sleep(cooldown)
                for _ in range(warmups):
                    run(*args)
                rows = [run(*args) for _ in range(reps)]
                for key in rows[0]:
                    vals = [r[key] for r in rows]
                    m, s = _mean_std(vals)
                    metrics[key] = {"avg_ts": m, "stddev_ts": s, "samples": vals}

            # Same order and isolation as llama-bench: pp (all P) -> tg -> pg (all P)
            for p_len in prompts:
                bench(run_pp, p_len)
            bench(run_tg)
            for p_len in prompts:
                bench(run_pg, p_len)

            out["modes"][mode] = {"placement": rt.placement_summary(), "metrics": metrics}
            if strategy:
                out["modes"][mode]["strategy"] = strategy
    return out


# ---------------------------------------------------------------------------
# Publication-Grade LaTeX Benchmark Report Generator (.tex -> .pdf via Tectonic/TeX)
# ---------------------------------------------------------------------------
def _fmt_metric(m: Optional[Dict[str, float]]) -> str:
    if not m or m.get("avg_ts", 0.0) <= 0.0:
        return "N/A"
    return f"{m['avg_ts']:.2f} +/- {m.get('stddev_ts', 0.0):.2f}"


def _val(m: Optional[Dict[str, float]]) -> float:
    return float(m.get("avg_ts", 0.0)) if m else 0.0


def _tex_escape(s: str) -> str:
    repl_map = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl_map.get(ch, ch) for ch in str(s))


def _fmt_metric_tex(m: Optional[Dict[str, float]], bold: bool = False) -> str:
    if not m or m.get("avg_ts", 0.0) <= 0.0:
        return r"\textcolor{MutedGray}{N/A}"
    avg = f"{m['avg_ts']:,.2f}"
    std = f"{m.get('stddev_ts', 0.0):.2f}"
    if bold:
        return rf"\textbf{{{avg}}} \textcolor{{MutedGray}}{{\scriptsize$\pm$ {std}}}"
    return rf"{avg} \textcolor{{MutedGray}}{{\scriptsize$\pm$ {std}}}"


def ensure_latex_compiler(cache_dir: Path) -> Tuple[str, Path]:
    """Locate an installed LaTeX compiler or auto-cache standalone Tectonic."""
    tectonic_cached = cache_dir / "tectonic" / ("tectonic.exe" if platform.system() == "Windows" else "tectonic")
    if tectonic_cached.exists():
        return ("tectonic", tectonic_cached)

    for name in ("tectonic", "pdflatex", "xelatex", "lualatex"):
        found = shutil.which(name)
        if found:
            return (name, Path(found))

    if platform.system() != "Windows":
        raise FileNotFoundError(
            "No LaTeX compiler (tectonic/pdflatex/xelatex) found on PATH. "
            "Install tectonic or texlive to compile benchmark_report.tex."
        )

    tec_dir = cache_dir / "tectonic"
    tec_dir.mkdir(parents=True, exist_ok=True)
    zip_path = tec_dir / "tectonic-win.zip"
    print(f"[Setup] Downloading standalone LaTeX engine (Tectonic 0.17.0) to {tec_dir} ...", flush=True)
    curl_exe = shutil.which("curl.exe") or shutil.which("curl")
    if curl_exe:
        proc = subprocess.run(
            [curl_exe, "-4", "-fL", "-C", "-", "--retry", "3", "--connect-timeout", "30",
             "-o", str(zip_path), DEFAULT_TECTONIC_URL],
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to download Tectonic (curl exit {proc.returncode}).")
    else:
        req = urllib.request.Request(DEFAULT_TECTONIC_URL, headers={"User-Agent": "drex-bench/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(zip_path, "wb") as out:
            shutil.copyfileobj(resp, out)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tec_dir)
    zip_path.unlink(missing_ok=True)

    if tectonic_cached.exists():
        return ("tectonic", tectonic_cached)
    for cand in tec_dir.rglob("tectonic.exe"):
        return ("tectonic", cand)
    raise FileNotFoundError(f"tectonic.exe not found after extracting to {tec_dir}")


def build_roofline_block(strategy: Optional[Dict[str, Any]]) -> str:
    """Hardware ceiling, prediction and measurement of the selected strategy, then the strategies it was compared with."""
    rep = (strategy or {}).get("report", {})
    roofs = rep.get("roofline", [])
    if not roofs:
        return ""
    rows, notes = [], []
    for e in roofs:
        name = f"{_tex_escape(e['phase'].capitalize())} ({_tex_escape(e['device'])})"
        if not e.get("known"):
            rows.append(rf"  {name} & \multicolumn{{7}}{{l}}{{\textcolor{{MutedGray}}{{a rate is missing from the hardware profile}}}} \\")
            continue
        flag = r"\textsuperscript{*}" if e["above_ceiling"] else ""
        rows.append(
            rf"  {name} & {e['peak_gflops']:,.0f} / {e['peak_gbps']:.1f} & {e['intensity']:,.1f} & {e['bound']} "
            rf"& {e['ceiling_ms']:,.1f} & {e['predicted_ms']:,.1f} & {e['achieved_ms']:,.1f} & {100 * e['efficiency']:.0f}\%{flag} \\")
        side = "slower" if e["unexplained_ms"] >= 0 else "faster"
        notes.append(f"{e['phase']}: {abs(e['unexplained_ms']):.1f} ms {side} than predicted, {e['overhead_ms']:.2f} ms launch overhead")
    if rep.get("active", {}).get("plan", {}).get("screened_head"):
        notes.append("the decode ceiling counts all weight bytes, although the screened LM head reads fewer")
    if any(e.get("above_ceiling") for e in roofs):
        notes.append("* faster than the profiled ceiling, so that ceiling is too low")

    def ms(m: Dict[str, Any], key: str) -> str:
        return f"{m[key]:,.1f}" if m else "--"

    tried = [rf"  {_tex_escape(c['label'])} & {_tex_escape(c['state'].replace('_', ' '))} & {ms(c.get('measured', {}), 'first_ms')} "
             rf"& {ms(c.get('measured', {}), 'step_ms')} & {_tex_escape(c['reason'])} \\" for c in rep.get("candidates", [])[:14]]
    challengers = "" if not tried else rf"""
\vspace{{6pt}}
\noindent
{{\footnotesize
\begin{{tabularx}}{{\textwidth}}{{@{{}}L l r r L@{{}}}}
  \toprule
  \textbf{{Candidate at this start}} & \textbf{{Result}} & \textbf{{TTFT (ms)}} & \textbf{{ITL (ms)}} & \textbf{{Reason}} \\
  \midrule
{chr(10).join(tried)}
  \bottomrule
\end{{tabularx}}}}"""
    return rf"""
\newpage
\section{{Roofline Analysis of the Selected Strategy}}
\noindent
{{\footnotesize
\begin{{tabularx}}{{\textwidth}}{{@{{}}L r r l r r r r@{{}}}}
  \toprule
  \textbf{{Phase}} & \textbf{{Peak GF/s / GB/s}} & \textbf{{F/B}} & \textbf{{Bound}} & \textbf{{Ceiling (ms)}} & \textbf{{Predicted (ms)}} & \textbf{{Achieved (ms)}} & \textbf{{Efficiency}} \\
  \midrule
{chr(10).join(rows)}
  \bottomrule
\end{{tabularx}}}}

\vspace{{4pt}}
{{\footnotesize Selected: \textit{{{_tex_escape(strategy['summary'])}}}. {_tex_escape('; '.join(notes))}. Ceiling and prediction come from the hardware profile; achieved times were measured while tuning.}}
{challengers}"""


def build_latex_source(report: Dict[str, Any]) -> str:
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

    lmeta = l_cfgs.get("cpu", {}).get("meta") or report["llamacpp"].get("meta", {})
    lbuild = f"b{lmeta.get('build_number', '?')}" if lmeta.get("build_number") else "local"

    def kpi_card(title: str, drex_v: float, ref_v: float, ref_name: str) -> str:
        if drex_v <= 0 and ref_v <= 0:
            val_s = "N/A"
            sub_s = r"\textcolor{MutedGray}{No data}"
        elif drex_v >= ref_v and ref_v > 0:
            val_s = f"{drex_v:,.1f}"
            ratio = drex_v / ref_v
            sub_s = rf"\textcolor{{DeepTeal}}{{\textbf{{{ratio:.2f}$\times$ vs.\ {_tex_escape(ref_name)}}}}}"
        elif ref_v > 0:
            val_s = f"{drex_v:,.1f}"
            ratio = ref_v / max(0.01, drex_v)
            sub_s = rf"\textcolor{{MutedGray}}{{{_tex_escape(ref_name)} {ratio:.2f}$\times$}}"
        else:
            val_s = f"{drex_v:,.1f}"
            sub_s = r"\textcolor{DeepTeal}{\textbf{dreX\_AI}}"
        return (
            r"\begin{minipage}[t]{\linewidth}" "\n"
            r"  \colorbox{WarmTint}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{%" "\n"
            r"    \vspace{2pt}" "\n"
            rf"    {{\scriptsize\bfseries\color{{MutedGray}}\MakeUppercase{{{_tex_escape(title)}}}}}\\[4pt]" "\n"
            rf"    {{\Large\bfseries\color{{SlateInk}}{val_s}}} {{\scriptsize\color{{MutedGray}}tok/s}}\\[3pt]" "\n"
            rf"    {{\footnotesize {sub_s}}}" "\n"
            r"    \vspace{2pt}" "\n"
            r"  }}" "\n"
            r"\end{minipage}"
        )

    def _best_llama(key: str) -> Tuple[float, str]:
        vc, vv = _val(l_cpu.get(key)), _val(l_vk.get(key))
        return (vv, "llama Vulkan") if vv >= vc else (vc, "llama CPU")

    best_pp0_llama, best_pp0_ref = _best_llama(f"pp{p0}")
    best_pphi_llama, best_pphi_ref = _best_llama(f"pp{p_hi}")
    best_tg_llama, best_tg_ref = _best_llama(f"tg{g}")
    best_pg_hi_llama, best_pg_hi_ref = _best_llama(f"pg{p_hi},{g}")

    card1 = kpi_card(f"Prefill (pp{p0})", _val(d_all.get(f"pp{p0}")), best_pp0_llama, best_pp0_ref)
    card2 = kpi_card(f"Long Prefill (pp{p_hi})", _val(d_all.get(f"pp{p_hi}")), best_pphi_llama, best_pphi_ref)
    card3 = kpi_card(f"Decode (tg{g})", _val(d_all.get(f"tg{g}")), best_tg_llama, best_tg_ref)
    card4 = kpi_card(f"End-to-End (pg{p_hi},{g})", _val(d_all.get(f"pg{p_hi},{g}")), best_pg_hi_llama, best_pg_hi_ref)

    def winner_cell(d_val: float, l_val: float, d_lbl: str = "dreX\\_AI", l_lbl: str = "llama.cpp") -> str:
        if d_val <= 0 and l_val <= 0:
            return r"\textcolor{MutedGray}{N/A}"
        if d_val >= l_val:
            mult = f" ({d_val / max(0.01, l_val):.2f}$\\times$)" if l_val > 0 else ""
            return rf"\textcolor{{DeepTeal}}{{\textbf{{{d_lbl}{mult}}}}}"
        mult = f" ({l_val / max(0.01, d_val):.2f}$\\times$)" if d_val > 0 else ""
        return rf"\textcolor{{BrickRed}}{{{l_lbl}{mult}}}"

    pp_keys = [(f"Prefill (\\texttt{{pp{p}}})", f"pp{p}") for p in prompts]
    tg_keys = [(f"Decode (\\texttt{{tg{g}}}, past=0)", f"tg{g}")]
    pg_keys = [(f"Combined (\\texttt{{pg{p},{g}}})", f"pg{p},{g}") for p in prompts]

    cpu_mode = "all" if d_all else "cpu"
    gpu_mode = "all" if d_all else "gpu"

    def _build_t1_rows(keys: List[Tuple[str, str]]) -> List[str]:
        rows: List[str] = []
        for lbl, key in keys:
            va, vc, vl = _val(d_all.get(key)), _val(d_cpu.get(key)), _val(l_cpu.get(key))
            top = max(va, vc, vl)
            rows.append(
                f"    {lbl} & {_fmt_metric_tex(d_all.get(key), va >= top and va > 0)} "
                f"& {_fmt_metric_tex(d_cpu.get(key), vc >= top and vc > 0)} "
                f"& {_fmt_metric_tex(l_cpu.get(key), vl >= top and vl > 0)} "
                f"& {winner_cell(va if d_all else vc, vl)} \\\\"
            )
        return rows

    def _build_t2_rows(keys: List[Tuple[str, str]]) -> List[str]:
        rows: List[str] = []
        for lbl, key in keys:
            va, vg, vv = _val(d_all.get(key)), _val(d_gpu.get(key)), _val(l_vk.get(key))
            top = max(va, vg, vv)
            rows.append(
                f"    {lbl} & {_fmt_metric_tex(d_all.get(key), va >= top and va > 0)} "
                f"& {_fmt_metric_tex(d_gpu.get(key), vg >= top and vg > 0)} "
                f"& {_fmt_metric_tex(l_vk.get(key), vv >= top and vv > 0)} "
                f"& {winner_cell(va if d_all else vg, vv, 'dreX\\_AI', 'llama Vulkan')} \\\\"
            )
        return rows

    t1_lines = _build_t1_rows(pp_keys) + ["  \\midrule"] + _build_t1_rows(tg_keys) + ["  \\midrule"] + _build_t1_rows(pg_keys)
    t2_lines = _build_t2_rows(pp_keys) + ["  \\midrule"] + _build_t2_rows(tg_keys) + ["  \\midrule"] + _build_t2_rows(pg_keys)

    # 2-prompt bar chart coordinates (compact layout when len(prompts) <= 3)
    pp_da = " ".join(f"(pp{p},{_val(d_all.get(f'pp{p}')):.1f})" for p in prompts)
    pp_dc = " ".join(f"(pp{p},{_val(d_cpu.get(f'pp{p}')):.1f})" for p in prompts)
    pp_lc = " ".join(f"(pp{p},{_val(l_cpu.get(f'pp{p}')):.1f})" for p in prompts)
    pp_lv = " ".join(f"(pp{p},{_val(l_vk.get(f'pp{p}')):.1f})" for p in prompts)
    pp_cats = ", ".join(f"pp{p}" for p in prompts)

    dg_cats = ", ".join([f"tg{g}"] + [f"pg{p}+{g}" for p in prompts])
    def _dg_coords(m: Dict[str, Dict[str, float]]) -> str:
        pts = [f"(tg{g},{_val(m.get(f'tg{g}')):.1f})"]
        pts += [f"(pg{p}+{g},{_val(m.get(f'pg{p},{g}')):.1f})" for p in prompts]
        return " ".join(pts)

    dg_da = _dg_coords(d_all)
    dg_dc = _dg_coords(d_cpu)
    dg_lc = _dg_coords(l_cpu)
    dg_lv = _dg_coords(l_vk)

    # Multi-length line plot coordinates (when len(prompts) > 3)
    sweep_cats = ", ".join(str(p) for p in prompts)
    def _line_coords(m: Dict[str, Dict[str, float]], fmt_key: str) -> str:
        return " ".join(f"({p},{_val(m.get(fmt_key.format(p=p, g=g))):.1f})" for p in prompts)

    lp_pp_da = _line_coords(d_all, "pp{p}")
    lp_pp_dg = _line_coords(d_gpu, "pp{p}")
    lp_pp_dc = _line_coords(d_cpu, "pp{p}")
    lp_pp_lv = _line_coords(l_vk, "pp{p}")
    lp_pp_lc = _line_coords(l_cpu, "pp{p}")

    lp_pg_da = _line_coords(d_all, "pg{p},{g}")
    lp_pg_dg = _line_coords(d_gpu, "pg{p},{g}")
    lp_pg_dc = _line_coords(d_cpu, "pg{p},{g}")
    lp_pg_lv = _line_coords(l_vk, "pg{p},{g}")
    lp_pg_lc = _line_coords(l_cpu, "pg{p},{g}")

    tg_note = (
        f"Pure Decode (\\texttt{{tg{g}}}, past=0): "
        f"dreX\\_AI (\\texttt{{all}}) = \\textbf{{{_val(d_all.get(f'tg{g}')):.1f}}}, "
        f"dreX\\_AI (\\texttt{{cpu}}) = \\textbf{{{_val(d_cpu.get(f'tg{g}')):.1f}}}, "
        f"dreX\\_AI (\\texttt{{gpu}}) = {_val(d_gpu.get(f'tg{g}')):.1f}, "
        f"llama CPU = {_val(l_cpu.get(f'tg{g}')):.1f}, "
        f"llama Vulkan = {_val(l_vk.get(f'tg{g}')):.1f} tok/s."
    )

    pl_all = _tex_escape(d_modes.get("all", {}).get("placement", "N/A"))
    pl_cpu = _tex_escape(d_modes.get("cpu", {}).get("placement", "N/A"))
    pl_gpu = _tex_escape(d_modes.get("gpu", {}).get("placement", "N/A"))
    prompts_csv = ",".join(str(x) for x in prompts)
    modes_csv = ",".join(report.get("modes", []))
    model_path_posix = str(report["model_path"]).replace("\\", "/")

    is_multi = len(prompts) > 3
    tbl_stretch = "1.18" if is_multi else "1.34"
    tbl_font = r"\small" if is_multi else r"\normalsize"

    table1_block = rf"""%-----------TABLE 1: CPU & HYBRID-----------
\section{{CPU \& Profile-Guided Hybrid (\texttt{{--hw all}}) Throughput}}
\renewcommand{{\arraystretch}}{{{tbl_stretch}}}
\setlength{{\tabcolsep}}{{5pt}}
\noindent
{{{tbl_font}
\begin{{tabularx}}{{\textwidth}}{{@{{}}l R R R r@{{}}}}
  \toprule
  \textbf{{Workload (tok/s)}} & \textbf{{dreX\_AI (\texttt{{all}})}} & \textbf{{dreX\_AI (\texttt{{cpu}})}} & \textbf{{llama.cpp CPU}} & \textbf{{{cpu_mode} vs.\ CPU}} \\
  \midrule
{chr(10).join(t1_lines)}
  \bottomrule
\end{{tabularx}}}}"""

    table2_block = rf"""%-----------TABLE 2: GPU & HYBRID-----------
\section{{GPU Throughput and Comparison with llama.cpp Vulkan}}
\renewcommand{{\arraystretch}}{{{tbl_stretch}}}
\setlength{{\tabcolsep}}{{5pt}}
\noindent
{{{tbl_font}
\begin{{tabularx}}{{\textwidth}}{{@{{}}l R R R r@{{}}}}
  \toprule
  \textbf{{Workload (tok/s)}} & \textbf{{dreX\_AI (\texttt{{all}})}} & \textbf{{dreX\_AI (\texttt{{gpu}})}} & \textbf{{llama.cpp Vulkan}} & \textbf{{{gpu_mode} vs.\ Vulkan}} \\
  \midrule
{chr(10).join(t2_lines)}
  \bottomrule
\end{{tabularx}}}}"""

    notes = []
    if d_all and l_cpu and l_vk:
        keys = [key for _, key in pp_keys + tg_keys + pg_keys
                if all(_val(m.get(key)) > 0 for m in (d_all, l_cpu, l_vk))]
        wins = sum(_val(d_all[k]) > _best_llama(k)[0] for k in keys)
        if keys:
            notes.append(rf"\textbf{{Head-to-head results.}} The \texttt{{--hw all}} run beat both llama.cpp backends "
                         rf"on {wins} of {len(keys)} workloads. Each table compares this mode with the named baseline. "
                         r"Bold values mark the highest mean across the three throughput columns.")
            close = [f"{k} vs {name}" for k in keys for name, l in (("CPU", l_cpu), ("Vulkan", l_vk))
                     if _val(d_all[k]) > _val(l[k]) and d_all[k].get("samples") and l[k].get("samples")
                     and min(d_all[k]["samples"]) <= max(l[k]["samples"])]
            if close:
                notes.append(r"\textbf{Close results.} dreX\_AI wins on the mean, but its slowest run was not faster than the fastest "
                             r"llama.cpp run in: " + "; ".join(rf"\texttt{{{_tex_escape(c)}}}" for c in close) + ".")
    if d_cpu and l_cpu:
        both = [key for _, key in pp_keys + tg_keys + pg_keys if _val(d_cpu.get(key)) > 0 and _val(l_cpu.get(key)) > 0]
        behind = [k for k in both if _val(d_cpu[k]) <= _val(l_cpu[k])]
        if behind:
            notes.append(rf"\textbf{{CPU only.}} Without the GPU (\texttt{{--hw cpu}}), dreX\_AI is slower than llama.cpp CPU on "
                         rf"{len(behind)} of {len(both)} workloads: " + "; ".join(rf"\texttt{{{_tex_escape(k)}}}" for k in behind) + ".")
    notes.append(rf"\textbf{{Placement.}} \texttt{{--hw all}} used \textit{{{pl_all}}}. "
                 rf"The CPU and GPU runs used \textit{{{pl_cpu}}} and \textit{{{pl_gpu}}}, respectively.")
    strat = d_modes.get("all", {}).get("strategy")
    if strat:
        rep = strat["report"]
        starts = strat.get("tuning_starts") or []
        spent = sum(x["seconds"] for x in starts)
        deep = any(x["mode"] == "deep" for x in starts)
        deep_note = "" if not deep else " with an explicit deep search" if len(starts) == 1 else ", one of them an explicit deep search"
        origin = (f"found by the engine's own tuning in {len(starts)} start{'s' if len(starts) != 1 else ''}{deep_note}, "
                  f"{spent:.0f} s in total, before any measurement" if starts
                  else "loaded from the strategy cache" if rep.get("from_cache")
                  else f"found in {rep.get('seconds', 0.0):.1f} s of startup tuning")
        notes.append(rf"\textbf{{Strategy.}} \texttt{{--hw all}} ran \textit{{{_tex_escape(strat['summary'])}}}, {origin}.")
    if strat and strat["report"].get("active", {}).get("plan", {}).get("screened_head"):
        notes.append(r"\textbf{LM head.} For greedy decoding dreX\_AI first rules out vocabulary rows with an 8-bit copy of the LM head "
                     r"and a proven error bound, then evaluates every remaining row with the original F16 weights. The token is "
                     r"the F16 argmax, but fewer bytes are read. llama.cpp evaluates all rows in F16, "
                     r"as dreX\_AI does when it samples or applies penalties.")
    policy = report.get("f16_cpu_policy")
    # Tuned kernels replace the profile's policy, so describing the profile would be wrong
    if policy and not (strat and strat["report"].get("active", {}).get("plan", {}).get("kernels")):
        def prefetch(suffix: str) -> str:
            hint = policy.get("gemv_prefetch_hint" + suffix, policy["gemv_prefetch_hint"])
            distance = policy.get("gemv_prefetch_bytes" + suffix, policy["gemv_prefetch_bytes"])
            if hint == "none" or not distance:
                return "software prefetch off"
            return f"{_tex_escape(hint.upper())} prefetch at {distance} bytes"

        notes.append(rf"\textbf{{F16 decode.}} The probe selected a K unroll of {policy['gemv_k_unroll']}. "
                     rf"For strides that alias the L1 data cache, it selected NR={policy['gemv_nr_aliased']} "
                     rf"with {prefetch('_aliased')}. For other strides it selected NR={policy['gemv_nr']} "
                     rf"with {prefetch('')}.")
    notes.append(rf"\textbf{{Reading the results.}} Each entry shows mean throughput $\pm$ standard deviation "
                 rf"over {report['reps']} timed repetitions. Higher throughput is better.")
    items = "\n".join(r"  \item[\textcolor{BrickRed}{$\bullet$}] \small " + note for note in notes)
    takeaways_block = rf"""\section{{Results and Runtime Placement}}
\begin{{itemize}}[leftmargin=0.18in, itemsep=3.5pt, topsep=2pt, parsep=0pt]
{items}
\end{{itemize}}"""

    warm, cool = report.get("warmups"), report.get("cooldown")
    llama_extra = "" if warm is None else f" --no-warmup --delay {math.ceil(cool)}"
    protocol = ("Warm-up excluded," if warm is None else
                f"Before every test of both engines: {cool:g} s cooldown, then {warm} untimed warm-up runs of that test. Then")
    hw_table_block = rf"""%-----------HARDWARE & PROTOCOL TABLE-----------
\section{{Machine Hardware Profile \& Benchmark Protocol}}
\renewcommand{{\arraystretch}}{{1.28}}
\setlength{{\tabcolsep}}{{5pt}}
\noindent
\begin{{tabularx}}{{\textwidth}}{{@{{}}p{{3.5cm}} L@{{}}}}
  \toprule
  \textbf{{Parameter}} & \textbf{{Configuration / Measured Value}} \\
  \midrule
  \textbf{{CPU Silicon}} & {_tex_escape(report['cpu_model'])} \textbar\ ISA: \texttt{{{_tex_escape(report['best_isa'])}}} \textbar\ Cores: {report['physical_cores']}P / {report['logical_cores']}L \\
  \textbf{{CPU Roofline}} & FP/BF16 Peak: {report['cpu_peak_gf']:.1f} GF/s \textbar\ VNNI-4 Peak: {report['cpu_vnni_gf']:.1f} GOPS \textbar\ Cold DRAM BW: {report['cpu_bw_gbps']:.1f} GB/s \\
  \textbf{{Accelerators}} & \small {_tex_escape(report['accel_details'])} \\
  \textbf{{Model Weights}} & \small\nolinkurl{{{model_path_posix}}} \\
  \textbf{{llama.cpp Flags}} & \small\texttt{{-t {report['threads']} -p {prompts_csv} -n {g} -r {report.get('warmups', 0) + report['reps']}{llama_extra}}} (CPU: \texttt{{-ngl 0 -fa 0}}; Vulkan: \texttt{{-ngl 99 -fa 1}}) \\
  \textbf{{dreX\_AI Config}} & \small\texttt{{dtype=auto}}, profile=\texttt{{{_tex_escape(report['profile_name'])}}}, modes=\texttt{{{_tex_escape(modes_csv)}}} \\
  \textbf{{Test Protocol}} & \small {protocol} {report['reps']} timed repetitions, greedy (\texttt{{temp=0.0}}), EOS ignored, isolated \texttt{{pp}}$\rightarrow$\texttt{{tg}}$\rightarrow$\texttt{{pg}} ordering. \\
  \bottomrule
\end{{tabularx}}"""

    if is_multi:
        body_pages = rf"""{table1_block}

\vspace{{4pt}}

{takeaways_block}

%===========================================================================
\newpage
%===========================================================================

{table2_block}

\vspace{{6pt}}

{hw_table_block}

%===========================================================================
\newpage
%===========================================================================

%-----------CHART 1: PREFILL SCALING-----------
\section{{Prompt Prefill Scaling (\texttt{{pp{p0}}} -- \texttt{{pp{p_hi}}}, tok/s, Higher is Better)}}
\vspace{{4pt}}
\begin{{center}}
\begin{{tikzpicture}}
\begin{{axis}}[
  width=\textwidth,
  height=7.6cm,
  xlabel={{Prompt Length (tokens)}},
  xlabel style={{font=\small, text=MutedGray}},
  ylabel={{Tokens / second (tok/s)}},
  ylabel style={{font=\small, text=MutedGray}},
  symbolic x coords={{{sweep_cats}}},
  xtick=data,
  xticklabel style={{font=\small\bfseries, text=SlateInk}},
  yticklabel style={{font=\footnotesize, text=MutedGray}},
  ymin=0,
  enlarge x limits=0.08,
  enlarge y limits={{upper, value=0.14}},
  xmajorgrids=true,
  ymajorgrids=true,
  grid style={{dashed, RuleGray}},
  axis lines*=left,
  axis line style={{RuleGray}},
  tick style={{RuleGray}},
  legend style={{at={{(0.5,1.06)}}, anchor=south, legend columns=3, draw=none, fill=none, font=\footnotesize, /tikz/every even column/.append style={{column sep=12pt}}}},
]
  \addplot[color=BrickRed, ultra thick, mark=*, mark size=2.4pt] coordinates {{{lp_pp_da}}};
  \addplot[color=AccentBlue, thick, dashed, mark=triangle*, mark size=2.6pt, mark options={{solid}}] coordinates {{{lp_pp_dg}}};
  \addplot[color=DeepTeal, thick, mark=square*, mark size=2.1pt] coordinates {{{lp_pp_dc}}};
  \addplot[color=AmberGold, thick, mark=diamond*, mark size=2.6pt] coordinates {{{lp_pp_lv}}};
  \addplot[color=MutedGray, thick, dotted, mark=o, mark size=2.3pt, mark options={{solid}}] coordinates {{{lp_pp_lc}}};
  \legend{{dreX\_AI (\texttt{{all}}), dreX\_AI (\texttt{{gpu}}), dreX\_AI (\texttt{{cpu}}), llama.cpp Vulkan, llama.cpp CPU}}
\end{{axis}}
\end{{tikzpicture}}
\end{{center}}

\vspace{{6pt}}

%-----------CHART 2: END-TO-END SCALING-----------
\section{{Combined End-to-End Scaling (\texttt{{pg{p0},{g}}} -- \texttt{{pg{p_hi},{g}}}, tok/s, Higher is Better)}}
\vspace{{4pt}}
\begin{{center}}
\begin{{tikzpicture}}
\begin{{axis}}[
  width=\textwidth,
  height=7.6cm,
  xlabel={{Prompt Length (tokens, with {g} generated tokens)}},
  xlabel style={{font=\small, text=MutedGray}},
  ylabel={{Tokens / second (tok/s)}},
  ylabel style={{font=\small, text=MutedGray}},
  symbolic x coords={{{sweep_cats}}},
  xtick=data,
  xticklabel style={{font=\small\bfseries, text=SlateInk}},
  yticklabel style={{font=\footnotesize, text=MutedGray}},
  ymin=0,
  enlarge x limits=0.08,
  enlarge y limits={{upper, value=0.14}},
  xmajorgrids=true,
  ymajorgrids=true,
  grid style={{dashed, RuleGray}},
  axis lines*=left,
  axis line style={{RuleGray}},
  tick style={{RuleGray}},
  legend style={{at={{(0.5,1.06)}}, anchor=south, legend columns=3, draw=none, fill=none, font=\footnotesize, /tikz/every even column/.append style={{column sep=12pt}}}},
]
  \addplot[color=BrickRed, ultra thick, mark=*, mark size=2.4pt] coordinates {{{lp_pg_da}}};
  \addplot[color=AccentBlue, thick, dashed, mark=triangle*, mark size=2.6pt, mark options={{solid}}] coordinates {{{lp_pg_dg}}};
  \addplot[color=DeepTeal, thick, mark=square*, mark size=2.1pt] coordinates {{{lp_pg_dc}}};
  \addplot[color=AmberGold, thick, mark=diamond*, mark size=2.6pt] coordinates {{{lp_pg_lv}}};
  \addplot[color=MutedGray, thick, dotted, mark=o, mark size=2.3pt, mark options={{solid}}] coordinates {{{lp_pg_lc}}};
  \legend{{dreX\_AI (\texttt{{all}}), dreX\_AI (\texttt{{gpu}}), dreX\_AI (\texttt{{cpu}}), llama.cpp Vulkan, llama.cpp CPU}}
\end{{axis}}
\end{{tikzpicture}}
\end{{center}}
\vspace{{2pt}}
\noindent\colorbox{{WarmTint}}{{\parbox{{\dimexpr\textwidth-2\fboxsep\relax}}{{\footnotesize\color{{SlateInk}} {tg_note}}}}}"""
    else:
        body_pages = rf"""{table1_block}

\vspace{{4pt}}

{table2_block}

\vspace{{4pt}}

{takeaways_block}

%===========================================================================
\newpage
%===========================================================================

%-----------CHART 1: PREFILL-----------
\section{{Prompt Prefill Throughput (tok/s, Higher is Better)}}
\vspace{{4pt}}
\begin{{center}}
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar=4pt,
  bar width=19pt,
  width=\textwidth,
  height=6.7cm,
  ylabel={{Tokens / second (tok/s)}},
  ylabel style={{font=\small, text=MutedGray}},
  symbolic x coords={{{pp_cats}}},
  xtick=data,
  xticklabel style={{font=\small\bfseries, text=SlateInk}},
  yticklabel style={{font=\footnotesize, text=MutedGray}},
  ymin=0,
  enlarge x limits=0.38,
  enlarge y limits={{upper, value=0.22}},
  ymajorgrids=true,
  grid style={{dashed, RuleGray}},
  axis lines*=left,
  axis line style={{RuleGray}},
  tick style={{RuleGray}},
  nodes near coords,
  nodes near coords style={{font=\scriptsize\bfseries, text=SlateInk, /pgf/number format/fixed, /pgf/number format/precision=0, yshift=2pt}},
  legend style={{at={{(0.5,1.06)}}, anchor=south, legend columns=4, draw=none, fill=none, font=\footnotesize, /tikz/every even column/.append style={{column sep=10pt}}}},
]
  \addplot[fill=BrickRed, draw=none]  coordinates {{{pp_da}}};
  \addplot[fill=DeepTeal, draw=none]  coordinates {{{pp_dc}}};
  \addplot[fill=MutedGray, draw=none] coordinates {{{pp_lc}}};
  \addplot[fill=AmberGold, draw=none] coordinates {{{pp_lv}}};
  \legend{{dreX\_AI (\texttt{{all}}), dreX\_AI (\texttt{{cpu}}), llama.cpp CPU, llama.cpp Vulkan}}
\end{{axis}}
\end{{tikzpicture}}
\end{{center}}

\vspace{{4pt}}

%-----------CHART 2: DECODE & END-TO-END-----------
\section{{Decode \& Combined End-to-End Throughput (tok/s, Higher is Better)}}
\vspace{{4pt}}
\begin{{center}}
\begin{{tikzpicture}}
\begin{{axis}}[
  ybar=3.5pt,
  bar width=15pt,
  width=\textwidth,
  height=6.7cm,
  ylabel={{Tokens / second (tok/s)}},
  ylabel style={{font=\small, text=MutedGray}},
  symbolic x coords={{{dg_cats}}},
  xtick=data,
  xticklabel style={{font=\small\bfseries, text=SlateInk}},
  yticklabel style={{font=\footnotesize, text=MutedGray}},
  ymin=0,
  enlarge x limits=0.26,
  enlarge y limits={{upper, value=0.24}},
  ymajorgrids=true,
  grid style={{dashed, RuleGray}},
  axis lines*=left,
  axis line style={{RuleGray}},
  tick style={{RuleGray}},
  nodes near coords,
  nodes near coords style={{font=\scriptsize\bfseries, text=SlateInk, /pgf/number format/fixed, /pgf/number format/precision=0, yshift=2pt}},
  legend style={{at={{(0.5,1.06)}}, anchor=south, legend columns=4, draw=none, fill=none, font=\footnotesize, /tikz/every even column/.append style={{column sep=10pt}}}},
]
  \addplot[fill=BrickRed, draw=none]  coordinates {{{dg_da}}};
  \addplot[fill=DeepTeal, draw=none]  coordinates {{{dg_dc}}};
  \addplot[fill=MutedGray, draw=none] coordinates {{{dg_lc}}};
  \addplot[fill=AmberGold, draw=none] coordinates {{{dg_lv}}};
  \legend{{dreX\_AI (\texttt{{all}}), dreX\_AI (\texttt{{cpu}}), llama.cpp CPU, llama.cpp Vulkan}}
\end{{axis}}
\end{{tikzpicture}}
\end{{center}}

\vspace{{4pt}}

{hw_table_block}"""

    return rf"""%-------------------------
% DREX (dreX_AI) vs. llama.cpp — Apples-to-Apples Benchmark Report
% Auto-generated by scripts/bench_vs_llamacpp.py
% Compatible with Tectonic, XeLaTeX, and pdfLaTeX (Overleaf)
%-------------------------
\documentclass[a4paper,10pt]{{article}}

\ifdefined\XeTeXrevision
  \usepackage{{lmodern}}
\else
  \usepackage[T1]{{fontenc}}
  \usepackage[utf8]{{inputenc}}
  \usepackage{{times}}
\fi
\usepackage[a4paper,top=0.52in,bottom=0.58in,left=0.58in,right=0.58in]{{geometry}}
\usepackage{{titlesec}}
\usepackage[dvipsnames,table]{{xcolor}}
\usepackage{{booktabs}}
\usepackage{{tabularx}}
\usepackage{{array}}
\usepackage{{enumitem}}
\usepackage{{fancyhdr}}
\usepackage{{lastpage}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
\usepackage[hidelinks]{{hyperref}}

\ifdefined\pdfgentounicode
  \input{{glyphtounicode}}
  \pdfgentounicode=1
\fi

% Palette inspired by clean editorial & BrickRed styling
\definecolor{{BrickRed}}{{HTML}}{{B6321C}}
\definecolor{{DeepTeal}}{{HTML}}{{0F766E}}
\definecolor{{AccentBlue}}{{HTML}}{{2563EB}}
\definecolor{{SlateInk}}{{HTML}}{{1E293B}}
\definecolor{{MutedGray}}{{HTML}}{{64748B}}
\definecolor{{AmberGold}}{{HTML}}{{D97706}}
\definecolor{{WarmTint}}{{HTML}}{{FAF7F5}}
\definecolor{{RuleGray}}{{HTML}}{{CBD5E1}}
\definecolor{{RowTint}}{{HTML}}{{F8FAFC}}

\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{0pt}}
\color{{SlateInk}}

% Section headings: crisp BrickRed uppercase + full-width rule
\titleformat{{\section}}{{%
  \color{{BrickRed}}\raggedright\normalsize\bfseries
}}{{}}{{0em}}{{\MakeUppercase}}[\vspace{{-1pt}}\color{{BrickRed}}\titlerule]
\titlespacing*{{\section}}{{0pt}}{{13pt}}{{7pt}}

% Footer
\pagestyle{{fancy}}
\fancyhf{{}}
\renewcommand{{\headrulewidth}}{{0pt}}
\renewcommand{{\footrulewidth}}{{0.4pt}}
\renewcommand{{\footrule}}{{\hbox to\headwidth{{\color{{RuleGray}}\leaders\hrule height \footrulewidth\hfill}}}}
\fancyfoot[L]{{\footnotesize\color{{MutedGray}}dreX\_AI v4.1 Apples-to-Apples Benchmark Report \textbar\ {_tex_escape(report['model_name'])}}}
\fancyfoot[R]{{\footnotesize\color{{MutedGray}}Page \thepage\ of \pageref{{LastPage}}}}

\newcolumntype{{R}}{{>{{\raggedleft\arraybackslash}}X}}
\newcolumntype{{L}}{{>{{\raggedright\arraybackslash}}X}}

\begin{{document}}

%-----------TITLE HEADER-----------
\begin{{center}}
  {{\Huge\bfseries\color{{SlateInk}} \MakeUppercase{{dreX\_AI vs.\ llama.cpp}}}} \\[4pt]
  {{\large\bfseries Apples-to-Apples Inference Benchmark Report \textcolor{{BrickRed}}{{(Profile-Guided Roofline)}}}} \\[6pt]
  {{\footnotesize\color{{MutedGray}}
    \textbf{{\color{{SlateInk}}Model:}} {_tex_escape(report['model_name'])} \;\textbar\;
    \textbf{{\color{{SlateInk}}Silicon:}} {_tex_escape(report['cpu_model'])} ({report['physical_cores']}P/{report['logical_cores']}L, \texttt{{{_tex_escape(report['best_isa'])}}}) \\[2pt]
    \textbf{{\color{{SlateInk}}GPU:}} {_tex_escape(report['gpu_summary'])} \;\textbar\;
    \textbf{{\color{{SlateInk}}Engines:}} dreX\_AI (\texttt{{dtype=auto}}) vs.\ llama.cpp (\texttt{{{_tex_escape(lbuild)}}}, \texttt{{-t {report['threads']}}}) \;\textbar\;
    \textbf{{\color{{SlateInk}}Date:}} {_tex_escape(report['timestamp'])}
  }}
\end{{center}}
\vspace{{2pt}}
{{\color{{BrickRed}}\hrule height 1.2pt}}
\vspace{{10pt}}

%-----------KPI SUMMARY CARDS-----------
\noindent
\begin{{tabularx}}{{\textwidth}}{{@{{}}X@{{\hspace{{7pt}}}}X@{{\hspace{{7pt}}}}X@{{\hspace{{7pt}}}}X@{{}}}}
{card1} & {card2} & {card3} & {card4} \\
\end{{tabularx}}
\vspace{{4pt}}

{body_pages}
{build_roofline_block(strat)}

\end{{document}}
"""


def generate_pdf_report(report: Dict[str, Any], out_pdf: Path, cache_dir: Optional[Path] = None) -> Path:
    out_tex = out_pdf.with_suffix(".tex")
    tex_src = build_latex_source(report)
    out_tex.write_text(tex_src, encoding="utf-8")

    cdir = cache_dir if cache_dir is not None else (ROOT / ".cache")
    kind, compiler = ensure_latex_compiler(cdir)
    print(f"[Report] Compiling LaTeX report via {kind} -> {out_pdf.name} ...", flush=True)

    if kind == "tectonic":
        cmd = [str(compiler), "-X", "compile", str(out_tex), "--outdir", str(out_pdf.parent)]
        proc = subprocess.run(cmd, timeout=300)
        if proc.returncode != 0:
            raise RuntimeError(f"Tectonic failed with exit code {proc.returncode}.")
    else:
        for _ in range(2):
            cmd = [str(compiler), "-interaction=nonstopmode", "-halt-on-error",
                   f"-output-directory={out_pdf.parent}", str(out_tex)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if proc.returncode != 0:
                raise RuntimeError(f"{kind} failed ({proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr}")
        for ext in (".aux", ".log", ".out"):
            out_tex.with_suffix(ext).unlink(missing_ok=True)

    compiled_pdf = out_tex.with_suffix(".pdf")
    if compiled_pdf.resolve() != out_pdf.resolve() and compiled_pdf.exists():
        shutil.move(str(compiled_pdf), str(out_pdf))
    return out_tex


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
    ap.add_argument("--prompts", default="128,256,512,1024,2048,4096,8192", help="Comma-separated prompt lengths (default: 128,256,512,1024,2048,4096,8192)")
    ap.add_argument("--gen", type=int, default=128, help="Generated tokens per benchmark (default: 128)")
    ap.add_argument("--reps", type=int, default=3, help="Timed repetitions (default: 3)")
    ap.add_argument("--threads", type=int, default=0, help="llama.cpp thread count (default: physical_cores)")
    ap.add_argument("--modes", default="cpu,gpu,all", help="dreX_AI hardware modes (default: cpu,gpu,all)")
    ap.add_argument("--cooldown", type=float, default=5.0, help="Cooldown seconds before every test of every engine (default: 5.0)")
    ap.add_argument("--warmups", type=int, default=2, help="Untimed runs of each test before its timed repetitions, both engines (default: 2)")
    ap.add_argument("--deep", action="store_true", help="Run dreX_AI's explicit deep tuning once per mode before measuring")
    ap.add_argument("--lib", default=None, help="Path to the dreX_AI shared library (default: the repository's build)")
    ap.add_argument("--out", default=str(ROOT / "benchmark_report.pdf"), help="Output PDF path")
    ap.add_argument("--json", default=str(ROOT / "benchmark_report.json"), help="Output JSON path")
    ap.add_argument("--render-only", default=None, help="Skip benchmarking and compile .tex/.pdf directly from an existing JSON report")
    args = ap.parse_args()

    out_pdf = Path(args.out)
    out_json = Path(args.json)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if args.render_only:
        src_json = Path(args.render_only)
        report = json.loads(src_json.read_text(encoding="utf-8"))
        out_tex = generate_pdf_report(report, out_pdf, ROOT / ".cache")
        print_console_summary(report, out_pdf, src_json)
        print(f"Saved TeX  : {out_tex}")
        return 0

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

    # Tuning comes first, so that neither engine is measured on a machine it has just heated up
    tuned: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        print(f"[dreX_AI] Tuning mode '{mode}' ...", flush=True)
        tuned[mode] = settle_strategy(model_path, profile_path, bench_context(prompts, args.gen), MODE_MASKS[mode], args.deep, args.lib)
    time.sleep(max(args.cooldown, 30.0))

    llama_res = run_llamacpp_bench(llama_bench, llama_gguf, prompts, args.gen, args.reps, threads, args.cooldown, args.warmups)
    if args.cooldown > 0:
        time.sleep(args.cooldown)
    drex_res = run_drex_bench(model_path, profile_path, prompts, args.gen, args.reps, modes, args.cooldown,
                              args.warmups, tuned, args.lib)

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
        "warmups": args.warmups,
        "cooldown": args.cooldown,
        "threads": threads,
        "modes": modes,
        "drex": drex_res,
        "llamacpp": llama_res,
    }

    model_type = llama_res["configs"].get("cpu", {}).get("meta", {}).get("model_type", "")
    if model_type.upper().endswith(" F16"):
        entry = next((d for d in hw.get("dtype_rooflines", []) if d["dtype"] == "f16"), {})
        if entry.get("cpu_policy"):
            report["f16_cpu_policy"] = entry["cpu_policy"]
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_tex = generate_pdf_report(report, out_pdf, ROOT / ".cache")
    print_console_summary(report, out_pdf, out_json)
    print(f"Saved TeX  : {out_tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
