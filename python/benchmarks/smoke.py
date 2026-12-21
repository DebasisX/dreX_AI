"""Quick per-model smoke benchmark through the shared library: every synthetic family (or a given model), several
dtypes and batch sizes, selectable hardware, including the Qwen-Image pipeline. For publishable comparisons use
`python -m python.benchmarks run`.

  python -m python.benchmarks.smoke --model all --dtype auto,bf16 --batch 1,4 --hw cpu
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from python.drex import (
    HW_ALL,
    HW_CPU,
    HW_GPU,
    HW_NPU,
    DrexImagePipeline,
    DrexRuntime,
    SamplingParams,
    compiled_config,
    hw_mask_name,
    parse_hw_mask,
)
from python.models.synth_models import generate_model


def resolve_hw_mask(args: argparse.Namespace) -> int:
    seen = False
    mask = 0
    if args.hw_cpu:
        seen = True
        mask |= HW_CPU
    if args.hw_gpu:
        seen = True
        mask |= HW_GPU
    if args.hw_npu:
        seen = True
        mask |= HW_NPU
    if args.hw_all:
        seen = True
        mask = HW_ALL
    if args.hw:
        seen = True
        mask |= parse_hw_mask(args.hw)
    if not seen:
        return HW_ALL
    return mask if mask != 0 else HW_CPU


def parse_csv_str(items: List[str]) -> List[str]:
    out: List[str] = []
    for raw in items:
        for x in raw.split(","):
            xs = x.strip()
            if xs:
                out.append(xs)
    return out


def parse_csv_int(items: List[str]) -> List[int]:
    out: List[int] = []
    for raw in items:
        for x in raw.split(","):
            xs = x.strip()
            if xs:
                out.append(max(1, int(xs)))
    return out


def bench_llm(
    name: str,
    model_path: Path,
    profile: Optional[str],
    lib_path: Optional[str],
    dtypes: List[str],
    batches: List[int],
    hw_mask: int,
    sampling: SamplingParams,
    seq_len: int = 32,
    gen_toks: int = 24,
) -> None:
    prompt_base = [(i * 17 + 5) % 100 + 1 for i in range(seq_len)]
    for dt in dtypes:
        pb = dt.endswith("+packb")
        base_dt = dt.replace("+packb", "")
        try:
            with DrexRuntime(
                hw_profile_json=profile if profile and Path(profile).exists() else None,
                max_seq_len=max(128, seq_len + gen_toks + 16),
                max_batch_size=max(batches),
                dtype=base_dt,
                pack_b=pb,
                hw_mask=hw_mask,
                lib_path=lib_path,
            ) as rt:
                rt.load_model(model_path)
                # Warmup (excluded from timed numbers)
                rt.generate_batch([prompt_base[:8]], max_new_tokens=4, sampling=sampling)
                placement = rt.placement_summary()
                for B in batches:
                    prompts = [prompt_base[:] for _ in range(B)]
                    t0 = time.perf_counter()
                    rt.generate_batch(prompts, max_new_tokens=gen_toks, sampling=sampling)
                    wall_s = time.perf_counter() - t0
                    st = rt.stats()
                    itl_ms = (1000.0 * B / st.decode_tok_s) if st.decode_tok_s > 0.0 else 0.0
                    gpu_str = f" | GPU: {st.gpu_row_pct:5.1f}% ({st.gpu_ops}/{st.total_ops} ops)" if st.total_ops > 0 else ""
                    print(
                        f"  {name:<20} | {dt:<12} | B={B:<2} | "
                        f"Prefill: {st.prefill_tok_s:8.1f} tok/s | "
                        f"Decode: {st.decode_tok_s:7.2f} tok/s ({itl_ms:5.2f} ms/tok) | "
                        f"Wall: {wall_s*1000:6.1f} ms{gpu_str} | {placement}"
                    )
        except Exception as exc:
            print(f"  {name:<20} | {dt:<12} | SKIP ({exc})")


def bench_image(
    name: str,
    img_dir: Path,
    profile: Optional[str],
    lib_path: Optional[str],
    hw_mask: int,
    dtypes: Optional[List[str]] = None,
) -> None:
    pairs = []
    if dtypes:
        for dt in dtypes:
            pairs.append((dt.replace("+packb", ""), dt.endswith("+packb")))
    else:
        pairs = [("bf16", False), ("bf16", True), ("bf16_vnni2", True)]

    for dt, pb in pairs:
        pipe = DrexImagePipeline(
            dit_path=img_dir / "transformer",
            vae_dir=img_dir / "vae",
            hw_profile_json=profile if profile and Path(profile).exists() else None,
            dtype=dt,
            pack_b=pb,
            hw_mask=hw_mask,
            lib_path=lib_path,
        )
        try:
            emb = [0.04] * (4 * 32)
            pipe.t2i_batch(emb, 4, 32, width=32, height=32, steps=2, batch_size=1, seed=1)
            for B in [1, 2]:
                t0 = time.perf_counter()
                pipe.t2i_batch(emb, 4, 32, width=32, height=32, steps=4, batch_size=B, seed=42)
                ms = (time.perf_counter() - t0) * 1000.0
                lbl = f"{dt}+packb" if pb else dt
                print(f"  {name:<20} | {lbl:<12} | B={B:<2} | 32x32 4-step T2I -> {ms:6.2f} ms ({1000.0*B/ms:5.2f} img/s)")
        finally:
            pipe.close()


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark DREX models via shared library (drex_lib)")
    p.add_argument("--model", default="all", help="Model path, alias, 'auto' (scan models/), or 'all'")
    p.add_argument("--lib", default=None, help="Path to drex_lib.dll / libdrex_lib.so")
    p.add_argument("--profile", default="drex_hw_profile.json")
    p.add_argument("--dtype", nargs="+", default=None, help="Comma/space-separated dtypes (e.g. auto,f32,bf16,q8_0,q8_vnni4,q4_0)")
    p.add_argument("--batch", nargs="+", default=["1,4"], help="Comma/space-separated batch sizes (default: 1,4)")
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--gen-tokens", type=int, default=24)
    p.add_argument("--hw-cpu", action="store_true")
    p.add_argument("--hw-gpu", action="store_true")
    p.add_argument("--hw-npu", action="store_true")
    p.add_argument("--hw-all", action="store_true")
    p.add_argument("--hw", default=None, help="Hardware mask spec (cpu, gpu, npu, cpu+gpu, all)")
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--repeat-penalty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    hw_mask = resolve_hw_mask(args)
    batches = parse_csv_int(args.batch)
    custom_dtypes = parse_csv_str(args.dtype) if args.dtype else None
    sampling = SamplingParams(
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        repeat_penalty=args.repeat_penalty,
        seed=args.seed,
    )

    print("=== DREX Shared-Library Benchmark Suite ===")
    print(f"Active HW Mask  : {hw_mask_name(hw_mask)} (mask={hw_mask})")
    print("Compiled Config :", compiled_config(args.lib))
    print("-" * 108)

    tmp = Path(tempfile.mkdtemp(prefix="drex_bench_"))
    try:
        m = args.model.lower()
        real_qwen = ROOT / "Qwen2.5-0.5B-Instruct"

        if m == "auto":
            ggufs = sorted((ROOT / "models").glob("*.gguf")) if (ROOT / "models").exists() else []
            if not ggufs:
                raise FileNotFoundError("No .gguf models found in models/")
            for g in ggufs:
                dts = custom_dtypes or ["auto", "bf16", "q8_0", "q8_vnni4", "q4_0"]
                bench_llm(g.name, g, args.profile, args.lib, dts, batches, hw_mask, sampling, args.seq_len, args.gen_tokens)
            print("-" * 108)
            return 0

        if m in ("all", "qwen2-dense-fp32", "qwen2"):
            d = generate_model("qwen2-dense-fp32", tmp)
            dts = custom_dtypes or ["f32", "bf16", "bf16+packb", "bf16_vnni2", "q8_0", "q8_vnni4", "q4_0"]
            bench_llm("qwen2-dense-fp32", d, args.profile, args.lib, dts, batches, hw_mask, sampling, args.seq_len, args.gen_tokens)

        if m in ("all", "qwen3-moe"):
            d = generate_model("qwen3-moe", tmp)
            dts = custom_dtypes or ["bf16", "bf16+packb", "q8_0"]
            bench_llm("qwen3-moe", d, args.profile, args.lib, dts, batches, hw_mask, sampling, args.seq_len, args.gen_tokens)

        if m in ("all", "qwen3.5-hybrid"):
            d = generate_model("qwen3.5-hybrid", tmp)
            dts = custom_dtypes or ["bf16", "bf16+packb", "q8_0"]
            bench_llm("qwen3.5-hybrid", d, args.profile, args.lib, dts, batches, hw_mask, sampling, args.seq_len, args.gen_tokens)

        if m in ("all", "qwen2-vl"):
            d = generate_model("qwen2-vl", tmp)
            dts = custom_dtypes or ["bf16", "q8_0"]
            bench_llm("qwen2-vl", d, args.profile, args.lib, dts, batches, hw_mask, sampling, args.seq_len, args.gen_tokens)

        if m in ("all", "qwen-image-2.1"):
            d = generate_model("qwen-image-2.1", tmp)
            bench_image("qwen-image-2.1", d, args.profile, args.lib, hw_mask, custom_dtypes)

        if m in ("all", "qwen2.5-0.5b") and real_qwen.exists():
            print("-" * 108)
            dts = custom_dtypes or ["bf16", "bf16_vnni2", "q8_0", "q8_vnni4", "q4_0"]
            bench_llm("Qwen2.5-0.5B (real)", real_qwen, args.profile, args.lib, dts, batches, hw_mask, sampling, args.seq_len, args.gen_tokens)
        elif m == "qwen2.5-0.5b" and not real_qwen.exists():
            print(f"Real model directory not found at {real_qwen}")
        elif m not in ("all", "qwen2-dense-fp32", "qwen2", "qwen3-moe", "qwen3.5-hybrid", "qwen2-vl", "qwen-image-2.1", "qwen2.5-0.5b"):
            custom_p = Path(args.model)
            if not custom_p.exists():
                raise FileNotFoundError(f"Model not found: {args.model}")
            dts = custom_dtypes or ["auto", "bf16", "q8_0", "q8_vnni4", "q4_0"]
            bench_llm(custom_p.name, custom_p, args.profile, args.lib, dts, batches, hw_mask, sampling, args.seq_len, args.gen_tokens)

        print("-" * 108)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
