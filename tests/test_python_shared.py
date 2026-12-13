"""Python shared-library integration tests across all DREX models & APIs."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from python.drex import (
    HW_ALL,
    HW_CPU,
    HW_GPU,
    DrexImagePipeline,
    DrexRuntime,
    SamplingParams,
    compiled_config,
    hw_mask_name,
    parse_hw_mask,
)
from python.drex_v3 import DrexRuntime as LegacyDrexRuntime
from scripts.synth_models import generate_model


def main() -> int:
    assert LegacyDrexRuntime is DrexRuntime
    assert parse_hw_mask("cpu+gpu") == (HW_CPU | HW_GPU)
    assert hw_mask_name(HW_ALL) == "all"

    cfg = compiled_config()
    print(f"[Python Test] Compiled Config: {cfg}")
    assert "compiled_profile" in cfg and "mr" in cfg and "pack_b" in cfg

    tmp = Path(tempfile.mkdtemp(prefix="drex_py_test_"))
    try:
        # 1. FP32 model on disk -> run in BF16 (with Pack-B), Q8_0, Q8_VNNI4, Q4_0, and F32!
        fp32_dir = generate_model("qwen2-dense-fp32", tmp)
        prompts = [[1, 5, 9, 13], [2, 7, 15, 21, 3], [8, 12]]
        for dtype, pack_b in [("bf16", True), ("bf16_vnni2", True), ("q8_0", False), ("q8_vnni4", True), ("q4_0", False), ("f32", True)]:
            with DrexRuntime(max_seq_len=64, max_batch_size=3, dtype=dtype, pack_b=pack_b) as rt:
                rt.load_model(fp32_dir)
                b1_outs = [rt.generate_batch([p], max_new_tokens=6, temperature=0.0)[0] for p in prompts]
                b3_outs = rt.generate_batch(prompts, max_new_tokens=6, temperature=0.0)
                assert b3_outs == b1_outs, f"Batch mismatch for FP32->{dtype} pack_b={pack_b}: {b3_outs} vs {b1_outs}"
                st = rt.stats()
                assert st.generated_tokens == 18 and st.prompt_tokens == 11
            print(f"  [PASS] PyTest Dense FP32 -> {dtype.upper()} (pack_b={pack_b}) B=1 vs B=3 exact match!")

        # 2. SamplingParams (top_k, top_p, min_p, repeat_penalty, seed), streaming, speculative, logits, hw_mask
        with DrexRuntime(max_seq_len=64, max_batch_size=2, dtype="bf16", hw_mask=HW_CPU) as rt:
            rt.load_model(fp32_dir)
            assert rt.hw_mask() == HW_CPU
            v = rt.vocab_size()
            assert v > 0
            logits = rt.forward_logits([1, 5, 9, 13])
            assert len(logits) == v

            rt.reset()
            streamed = []
            sp = SamplingParams(temperature=0.8, top_k=20, top_p=0.9, min_p=0.05, repeat_penalty=1.15, repeat_last_n=32, seed=123)
            out1 = rt.generate([1, 5, 9, 13], max_new_tokens=8, sampling=sp, on_token=streamed.append)
            assert out1 == streamed and len(out1) >= 1
            st = rt.stats()
            assert st.active_hw_mask == HW_CPU and st.gpu_ops == 0

            # Deterministic repeat with same seed
            rt.reset()
            out2 = rt.generate([1, 5, 9, 13], max_new_tokens=8, sampling=sp)
            assert out1 == out2

            # Speculative decode & dynamic hw_mask toggle
            rt.set_hw_mask("all")
            assert rt.hw_mask() == HW_ALL
            rt.reset()
            spec_out = rt.generate_speculative([1, 5, 9, 13], max_new_tokens=8, draft_k=3)
            assert len(spec_out) >= 1
            _ = rt.placement_summary()
        print("  [PASS] PyTest SamplingParams, streaming, speculative, logits, and dynamic hw_mask!")

        # 3. Qwen3-MoE, Qwen3.5 Hybrid DeltaNet, and Qwen2-VL text/batching via shared lib
        for family in ["qwen3-moe", "qwen3.5-hybrid", "qwen2-vl"]:
            mdir = generate_model(family, tmp)
            with DrexRuntime(max_seq_len=64, max_batch_size=3, dtype="bf16", pack_b=True) as rt:
                rt.load_model(mdir)
                b1 = [rt.generate_batch([p], max_new_tokens=5)[0] for p in prompts]
                b3 = rt.generate_batch(prompts, max_new_tokens=5)
                assert b3 == b1, f"Batch mismatch for {family}: {b3} vs {b1}"
            print(f"  [PASS] PyTest {family} B=3 vs B=1 exact match via shared library!")

        # 4. Batched Qwen-Image-2.1 T2I (B=2) via shared library
        img_dir = generate_model("qwen-image-2.1", tmp)
        pipe = DrexImagePipeline(
            dit_path=img_dir / "transformer",
            vae_dir=img_dir / "vae",
            dtype="bf16",
            pack_b=True,
            hw_mask="cpu+gpu",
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
