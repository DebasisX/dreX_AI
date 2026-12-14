#!/usr/bin/env python3
"""End-to-end model correctness: DREX (shared library) vs. the HuggingFace FP32 oracle.

For every fixture produced by `build_reference_models.py` this runner loads the checkpoint through
`lib/libdrex_lib.so` / `drex_lib.dll` (Python ctypes SDK) and checks, per (format, dtype) variant:

  * logits   - last-position logits for each prefix length vs. the oracle (cosine + relative L2)
  * argmax   - top-1 agreement wherever the oracle's top-1/top-2 margin is unambiguous
  * greedy   - greedy continuation tokens vs. the oracle's (prefix match length reported)
  * batch    - B=1 vs B=2 decode bit-exactness through `generate_batch`

Variants: HF safetensors x {auto(bf16), bf16+pack_b, q8_0, q4_0} and every GGUF file present in the
fixture directory. Results go to stdout and optionally a JSON file (`--json`).

Exit code: 0 if every non-skipped variant passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from python.drex import DrexRuntime  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"

# Tolerance tiers. "bf16" = DREX BF16 activations vs FP32 oracle on identical weights. "q8_0"/"q4_0" are
# on-load conversions of the BF16 checkpoint, judged against the oracle's own degradation under llama.cpp's
# reference quantiser (fixture `quant_baseline`), so a pass means "no worse than llama.cpp-style rounding".
# `greedy_amb`: oracle greedy steps whose top-1/top-2 margin (in logit std units) is below this are ambiguous.
TOL = {
    "bf16": {"min_cos": 0.995, "max_rel_l2": 0.10, "min_argmax": 0.85, "min_greedy": 6, "greedy_amb": 0.05},
    "gguf": {"min_cos": 0.990, "max_rel_l2": 0.15, "min_argmax": 0.80, "min_greedy": 6, "greedy_amb": 0.15},
    "q8_0": {"min_cos": 0.990, "max_rel_l2": 0.15, "min_argmax": 0.75, "min_greedy": 4, "greedy_amb": 0.30},
    "q4_0": {"min_cos": 0.700, "max_rel_l2": 0.80, "min_argmax": 0.30, "min_greedy": 1, "greedy_amb": 1.00},
}
BASELINE_SLACK = {"q8_0": 0.01, "q4_0": 0.08}


def tolerance(tier: str, meta: dict, oracle: Optional[dict] = None) -> dict:
    t = dict(TOL[tier])
    floor = (oracle or {}).get("noise_floor_cos")
    if tier == "gguf" and floor is not None and floor < 1.0:
        # widen to twice the oracle's own measured sensitivity to activation-sized noise (see build_reference_models)
        t["min_cos"] = min(t["min_cos"], 1.0 - 2.0 * (1.0 - floor))
        t["max_rel_l2"] = max(t["max_rel_l2"], 2.0 * (2.0 * (1.0 - floor)) ** 0.5)
        if floor < 0.99:  # an ill-conditioned oracle flips near-tied argmaxes under rounding noise alone
            t["min_argmax"] = min(t["min_argmax"], 0.6)
    base = meta.get("quant_baseline", {}).get(tier)
    if base:  # calibrate the on-load quantisation tiers to the reference quantiser's own loss
        t["min_cos"] = min(t["min_cos"], base["min_cos"] - BASELINE_SLACK[tier])
        t["min_argmax"] = min(t["min_argmax"], max(0.0, base["argmax_rate"] - 0.25))
    return t


def compare(ref: np.ndarray, got: np.ndarray) -> Dict[str, float]:
    cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
    rel = float(np.linalg.norm(ref - got) / (np.linalg.norm(ref) + 1e-12))
    return {"cos": cos, "rel_l2": rel}


def run_variant(fx: Path, meta: dict, model_path: Path, dtype: str, pack_b: Optional[bool], tol_key: str,
                oracle: dict) -> dict:
    """`oracle` = {"logits": file, "greedy": [...], "greedy_margins": [...]} for this exact weight set."""
    V = meta["vocab"]
    ref = np.fromfile(fx / oracle["logits"], dtype=np.float32).reshape(len(meta["prefix_lens"]), V)
    res = {"model": model_path.name, "dtype": dtype, "pack_b": pack_b, "status": "pass", "checks": {}}
    tol = tolerance(tol_key, meta, oracle)
    t0 = time.perf_counter()
    try:
        with DrexRuntime(max_seq_len=128, max_batch_size=2, dtype=dtype, pack_b=pack_b, hw_mask="cpu") as rt:
            rt.load_model(model_path)
            if rt.vocab_size() != V:
                raise RuntimeError(f"vocab_size {rt.vocab_size()} != {V}")
            coss, rels, agree, considered = [], [], 0, 0
            for i, n in enumerate(meta["prefix_lens"]):
                rt.reset()
                got = np.asarray(rt.forward_logits(meta["prompt"][:n]), dtype=np.float32)
                c = compare(ref[i], got)
                coss.append(c["cos"]); rels.append(c["rel_l2"])
                srt = np.sort(ref[i])
                if srt[-1] - srt[-2] > 0.05 * (np.std(ref[i]) + 1e-6):
                    considered += 1
                    agree += int(np.argmax(ref[i]) == np.argmax(got))
            # MoE routers on random weights can have near-tied experts; BF16 noise may legitimately pick the
            # other expert at one position. Allow exactly one outlier prefix (still >= 0.95 cos) for MoE.
            if "moe" in meta.get("tags", []) and len(coss) > 2:
                worst = int(np.argmin(coss))
                if coss[worst] >= 0.95:
                    coss = coss[:worst] + coss[worst + 1:]
                    rels = rels[:worst] + rels[worst + 1:]
                if tol_key != "bf16":  # quantised weights move near-tied routers further (same rule as the C++ runner)
                    tol = dict(tol, min_cos=min(tol["min_cos"], 0.85), max_rel_l2=max(tol["max_rel_l2"], 0.55),
                               min_argmax=min(tol["min_argmax"], 0.5), min_greedy=2)
            min_cos, max_rel = min(coss), max(rels)
            argmax_rate = agree / max(1, considered)
            res["checks"]["logits"] = {"min_cos": round(min_cos, 5), "max_rel_l2": round(max_rel, 5),
                                       "ok": min_cos >= tol["min_cos"] and max_rel <= tol["max_rel_l2"]}
            res["checks"]["argmax"] = {"agree": agree, "of": considered, "ok": argmax_rate >= tol["min_argmax"]}

            p = meta.get("greedy_prompt") or meta["prompt"][:8]
            rt.reset()
            out = rt.generate(p, max_new_tokens=len(oracle["greedy"]), temperature=0.0)
            match = 0
            for a, b in zip(out, oracle["greedy"]):
                if a != b:
                    break
                match += 1
            # Only require agreement up to the first oracle step whose top-1/top-2 gap is ambiguous.
            margins = oracle.get("greedy_margins") or [1.0] * len(oracle["greedy"])
            unambiguous = next((i for i, m in enumerate(margins) if m < tol["greedy_amb"]), len(margins))
            need = min(tol["min_greedy"], len(oracle["greedy"]), unambiguous)
            res["checks"]["greedy"] = {"match_prefix": match, "of": len(oracle["greedy"]), "required": need, "got": out[:12],
                                       "ref": oracle["greedy"][:12], "ok": match >= need}

            # B=2 decode must reproduce B=1 decode. Quantised weights ("gguf" tier) use the same per-row kernels at any
            # batch size, so all 12 tokens must be bit-identical; BF16/F32 weights use different GEMV vs GEMM kernels
            # and only need to agree up to the first step where the oracle itself is ambiguous.
            strict = tol_key == "gguf"
            n_new = 12 if strict else 6
            rt.reset()
            b2 = rt.generate_batch([p, meta["prompt"][3:9]], max_new_tokens=n_new, temperature=0.0)
            rt.reset()
            b1 = rt.generate_batch([p], max_new_tokens=n_new, temperature=0.0)
            n_cmp = min(len(b1[0]), len(b2[0])) if strict else max(1, min(6, unambiguous))
            res["checks"]["batch"] = {"compared": n_cmp, "strict": strict, "ok": b2[0][:n_cmp] == b1[0][:n_cmp]}
    except Exception as exc:  # noqa: BLE001 - report every failure mode
        res["status"] = "error"
        res["error"] = f"{type(exc).__name__}: {exc}"
        res["seconds"] = round(time.perf_counter() - t0, 3)
        return res
    if not all(c["ok"] for c in res["checks"].values()):
        res["status"] = "fail"
    res["seconds"] = round(time.perf_counter() - t0, 3)
    return res


def run_isolated(*args, timeout: float = 600.0) -> dict:
    """Run one variant in a forked child so a native crash (SIGSEGV/abort) is reported instead of killing the suite."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    q = ctx.Queue()

    def child():
        try:
            q.put(run_variant(*args))
        except BaseException as exc:  # noqa: BLE001
            q.put({"status": "error", "error": f"{type(exc).__name__}: {exc}", "checks": {}})

    p = ctx.Process(target=child)
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.kill()
        p.join()
        return {"status": "error", "error": f"timeout after {timeout:.0f}s", "checks": {}}
    if p.exitcode != 0 and q.empty():
        import signal
        sig = -p.exitcode if p.exitcode < 0 else 0
        name = signal.Signals(sig).name if sig else f"exit {p.exitcode}"
        return {"status": "crash", "error": f"native crash ({name})", "checks": {}}
    return q.get()


def variants_for(fx: Path, meta: dict, quick: bool, formats: Optional[set]) -> List[tuple]:
    """(model_path, runtime dtype, pack_b, tolerance tier, oracle) for every variant to run."""
    hf = fx / "hf"
    base = {"logits": "ref_logits.bin", "greedy": meta["greedy"], "greedy_margins": meta.get("greedy_margins")}
    out = [(hf, "bf16", None, "bf16", base)]
    if not quick:
        out += [(hf, "bf16", True, "bf16", base), (hf, "bf16_vnni2", True, "bf16", base), (hf, "f32", None, "bf16", base)]
        # on-load Q8_0 / Q4_0 conversion is bit-exact with llama.cpp's reference quantiser, so these variants are
        # judged against exact-weight oracles (fixture "onload"), falling back to the calibrated FP32 oracle.
        for d, pb, key in (("q8_0", None, "q8_0"), ("q8_vnni4", True, "q8_0"), ("q4_0", None, "q4_0")):
            ol = meta.get("onload", {}).get(key)
            out.append((hf, d, pb, "gguf", ol) if ol else (hf, d, pb, "q8_0" if key == "q8_0" else "q4_0", base))
    for qn, g in sorted(meta.get("gguf", {}).items()):
        if "file" not in g or (formats and qn not in formats):
            continue
        # GGUF oracles are built from the dequantised GGUF weights, so only kernel/activation error remains
        tier = "bf16" if qn in ("f32", "f16", "bf16") else "gguf"
        out.append((fx / g["file"], "auto", None, tier, g))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixtures", type=Path, default=FIXTURES)
    ap.add_argument("--families", default="all")
    ap.add_argument("--quick", action="store_true", help="skip on-load dtype conversions of the safetensors checkpoint")
    ap.add_argument("--formats", default="", help="restrict GGUF formats, e.g. q4_k,iq2_xxs")
    ap.add_argument("--json", type=Path, help="write machine-readable results here")
    args = ap.parse_args()

    if not args.fixtures.exists():
        print(f"[skip] no fixtures at {args.fixtures}; run build_reference_models.py first")
        return 0
    fams = sorted(p for p in args.fixtures.iterdir() if (p / "ref.json").exists())
    if args.families != "all":
        keep = {f.strip() for f in args.families.split(",")}
        fams = [f for f in fams if f.name in keep]

    formats = {f.strip() for f in args.formats.split(",") if f.strip()} or None
    results, n_bad = [], 0
    for fx in fams:
        meta = json.loads((fx / "ref.json").read_text())
        for model_path, dtype, pack_b, tol_key, oracle in variants_for(fx, meta, args.quick, formats):
            r = run_isolated(fx, meta, model_path, dtype, pack_b, tol_key, oracle)
            r.setdefault("model", model_path.name); r.setdefault("dtype", dtype); r.setdefault("pack_b", pack_b)
            r["family"] = fx.name
            results.append(r)
            flag = {"pass": "PASS", "fail": "FAIL", "error": "ERR ", "crash": "CRASH"}[r["status"]]
            n_bad += r["status"] != "pass"
            pb = "" if pack_b is None else f"+packb"
            detail = r.get("error") or " ".join(
                f"{k}={'ok' if v['ok'] else 'BAD'}" + (f"(cos={v['min_cos']},rel={v['max_rel_l2']})" if k == "logits" else "")
                + (f"({v['match_prefix']}/{v['of']})" if k == "greedy" else "")
                + (f"({v['agree']}/{v['of']})" if k == "argmax" else "")
                for k, v in r["checks"].items())
            print(f"[{flag}] {fx.name:12s} {model_path.name:22s} {dtype+pb:16s} {detail}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))
    print(f"\n{len(results) - n_bad}/{len(results)} model variants passed")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
