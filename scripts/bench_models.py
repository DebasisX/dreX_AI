"""Shared-library benchmark suite for all DREX v3 models (single & batched, multi-precision)."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from python.drex_v3 import DrexImagePipeline, DrexRuntime, compiled_config
from scripts.synth_models import generate_model


def bench_llm(name: str, model_path: Path, profile: Optional[str], lib_path: Optional[str],
              dtypes: List[str], batches: List[int], seq_len: int = 32, gen_toks: int = 24) -> None:
    prompt_base = [(i * 17 + 5) % 100 + 1 for i in range(seq_len)]
    for dt in dtypes:
        pb = dt.endswith("+packb")
        base_dt = dt.replace("+packb", "")
        try:
            rt = DrexRuntime(
                hw_profile_json=profile if profile and Path(profile).exists() else None,
                max_seq_len=max(128, seq_len + gen_toks + 16),
                max_batch_size=max(batches),
                dtype=base_dt,
                pack_b=pb,
                lib_path=lib_path,
            )
            rt.load_model(model_path)
        except Exception as exc:
            print(f"  {name:<20} | {dt:<12} | SKIP ({exc})")
            continue

        with rt:
            # Warmup
            rt.generate_batch([prompt_base[:8]], max_new_tokens=4, temperature=0.0)
            for B in batches:
                prompts = [prompt_base[:] for _ in range(B)]
                t0 = time.perf_counter()
                rt.generate_batch(prompts, max_new_tokens=gen_toks, temperature=0.0)
                wall_s = time.perf_counter() - t0
                st = rt.stats()
                gpu_str = f" | GPU: {st.gpu_row_pct:5.1f}% ({st.gpu_ops}/{st.total_ops} ops)" if st.total_ops > 0 else ""
                print(
                    f"  {name:<20} | {dt:<12} | B={B:<2} | "
                    f"Prefill: {st.prefill_tok_s:8.1f} tok/s | "
                    f"Decode: {st.decode_tok_s:7.2f} tok/s | Wall: {wall_s*1000:6.1f} ms{gpu_str}"
                )


def bench_image(name: str, img_dir: Path, profile: Optional[str], lib_path: Optional[str]) -> None:
    for dt, pb in [("bf16", False), ("bf16", True), ("bf16_vnni2", True)]:
        pipe = DrexImagePipeline(
            dit_path=img_dir / "transformer",
            vae_dir=img_dir / "vae",
            hw_profile_json=profile if profile and Path(profile).exists() else None,
            dtype=dt,
            pack_b=pb,
            lib_path=lib_path,
        )
        try:
            emb = [0.04] * (4 * 32)
            # Warmup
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
    p = argparse.ArgumentParser(description="Benchmark DREX v3 models via shared library")
    p.add_argument("--model", default="all", help="Model alias/path or 'all'")
    p.add_argument("--lib", default=None, help="Path to drex_v3.dll / libdrex_v3.so")
    p.add_argument("--profile", default="drex_hw_profile.json")
    args = p.parse_args()

    print("=== DREX v3 Shared-Library Benchmark Suite ===")
    print("Compiled Config:", compiled_config(args.lib))
    print("-" * 92)

    tmp = Path(tempfile.mkdtemp(prefix="drex_v3_bench_"))
    try:
        m = args.model.lower()
        real_qwen = ROOT / "Qwen2.5-0.5B-Instruct"

        if m in ("all", "qwen2-dense-fp32", "qwen2"):
            d = generate_model("qwen2-dense-fp32", tmp)
            bench_llm("qwen2-dense-fp32", d, args.profile, args.lib, ["f32", "bf16", "bf16+packb", "bf16_vnni2", "q8_0", "q8_vnni4", "q4_0"], [1, 4])

        if m in ("all", "qwen3-moe"):
            d = generate_model("qwen3-moe", tmp)
            bench_llm("qwen3-moe", d, args.profile, args.lib, ["bf16", "bf16+packb", "q8_0"], [1, 4])

        if m in ("all", "qwen3.5-hybrid"):
            d = generate_model("qwen3.5-hybrid", tmp)
            bench_llm("qwen3.5-hybrid", d, args.profile, args.lib, ["bf16", "bf16+packb", "q8_0"], [1, 4])

        if m in ("all", "qwen2-vl"):
            d = generate_model("qwen2-vl", tmp)
            bench_llm("qwen2-vl", d, args.profile, args.lib, ["bf16", "q8_0"], [1, 4])

        if m in ("all", "qwen-image-2.1"):
            d = generate_model("qwen-image-2.1", tmp)
            bench_image("qwen-image-2.1", d, args.profile, args.lib)

        if m in ("all", "qwen2.5-0.5b") and real_qwen.exists():
            print("-" * 92)
            bench_llm("Qwen2.5-0.5B (real)", real_qwen, args.profile, args.lib, ["bf16", "bf16_vnni2", "q8_0", "q8_vnni4", "q4_0"], [1, 4], seq_len=32, gen_toks=24)
        elif m == "qwen2.5-0.5b" and not real_qwen.exists():
            print(f"Real model directory not found at {real_qwen}")
        elif m not in ("all", "qwen2-dense-fp32", "qwen2", "qwen3-moe", "qwen3.5-hybrid", "qwen2-vl", "qwen-image-2.1", "qwen2.5-0.5b"):
            custom_p = Path(args.model)
            if not custom_p.exists():
                raise FileNotFoundError(f"Model not found: {args.model}")
            bench_llm(custom_p.name, custom_p, args.profile, args.lib, ["auto", "bf16", "q8_0", "q8_vnni4", "q4_0"], [1, 4])

        print("-" * 92)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
