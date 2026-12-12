"""Python shared-library integration tests across all 5 DREX v3 model families."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from python.drex_v3 import DrexImagePipeline, DrexRuntime, compiled_config
from scripts.synth_models import generate_model


def main() -> int:
    cfg = compiled_config()
    print(f"[Python Test] Compiled Config: {cfg}")
    assert "compiled_profile" in cfg and "mr" in cfg and "pack_b" in cfg

    tmp = Path(tempfile.mkdtemp(prefix="drex_v3_py_test_"))
    try:
        # 1. FP32 model on disk -> run in BF16 (with Pack-B), Q8_0, and Q4_0!
        fp32_dir = generate_model("qwen2-dense-fp32", tmp)
        prompts = [[1, 5, 9, 13], [2, 7, 15, 21, 3], [8, 12]]
        for dtype, pack_b in [("bf16", True), ("bf16_vnni2", True), ("q8_0", False), ("q8_vnni4", True), ("q4_0", False), ("f32", True)]:
            with DrexRuntime(max_seq_len=64, max_batch_size=3, dtype=dtype, pack_b=pack_b) as rt:
                rt.load_model(fp32_dir)
                # Independent B=1 baselines
                b1_outs = [rt.generate_batch([p], max_new_tokens=6, temperature=0.0)[0] for p in prompts]
                # Single batched B=3 pass
                b3_outs = rt.generate_batch(prompts, max_new_tokens=6, temperature=0.0)
                assert b3_outs == b1_outs, f"Batch mismatch for FP32->{dtype} pack_b={pack_b}: {b3_outs} vs {b1_outs}"
                st = rt.stats()
                assert st.generated_tokens == 18 and st.prompt_tokens == 11
            print(f"  [PASS] PyTest Dense FP32 -> {dtype.upper()} (pack_b={pack_b}) B=1 vs B=3 exact match!")

        # 2. Qwen3-MoE, Qwen3.5 Hybrid DeltaNet, and Qwen2-VL text/batching via shared lib
        for family in ["qwen3-moe", "qwen3.5-hybrid", "qwen2-vl"]:
            mdir = generate_model(family, tmp)
            with DrexRuntime(max_seq_len=64, max_batch_size=3, dtype="bf16", pack_b=True) as rt:
                rt.load_model(mdir)
                b1 = [rt.generate_batch([p], max_new_tokens=5)[0] for p in prompts]
                b3 = rt.generate_batch(prompts, max_new_tokens=5)
                assert b3 == b1, f"Batch mismatch for {family}: {b3} vs {b1}"
            print(f"  [PASS] PyTest {family} B=3 vs B=1 exact match via shared library!")

        # 3. Batched Qwen-Image-2.1 T2I (B=2) via shared library
        img_dir = generate_model("qwen-image-2.1", tmp)
        pipe = DrexImagePipeline(
            dit_path=img_dir / "transformer",
            vae_dir=img_dir / "vae",
            dtype="bf16",
            pack_b=True,
        )
        rgba_bytes = pipe.t2i_batch([0.05] * (4 * 32), text_len=4, text_dim=32, width=16, height=16, steps=2, batch_size=2, seed=42)
        pipe.close()
        assert len(rgba_bytes) == 2 * 16 * 16 * 4
        assert rgba_bytes[: 16 * 16 * 4] != rgba_bytes[16 * 16 * 4 :], "B=2 images with different seeds must differ"
        print("  [PASS] PyTest Qwen-Image-2.1 B=2 Batched T2I via shared library!")

        print("\nALL PYTHON SHARED LIBRARY TESTS PASSED!")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
