#!/usr/bin/env python3
"""
DREX v4.0 — Hailo-8 / Hailo-8L / Hailo-10H Linear Tile HEF Compiler Helper
===========================================================================
Exports a linear projection slice W[N_slice, K] into ONNX (or compiles it
directly to a Hailo Executable Format `.hef` via Hailo Dataflow Compiler)
using DREX's naming convention:

    <out_dir>/linear_<N_slice>x<K>.hef
    or
    <out_dir>/linear_<M>x<N_slice>x<K>.hef

Usage on your dev host (with Hailo Dataflow Compiler installed):
    python3 scripts/tools/hailo_export_linear_hef.py \\
        --weights weights.npy \\
        --out-dir ./hailo_hefs \\
        --hw-arch hailo8l \\
        --batch 1

Then copy ./hailo_hefs to your Raspberry Pi 5 + AI HAT+ and run:
    export DREX_HAILO_HEF_DIR=/path/to/hailo_hefs
    ./build/drex_cli ...
"""

import argparse
import os
import sys
from pathlib import Path
import numpy as np


def export_linear_onnx(weights: np.ndarray, batch_m: int, onnx_path: Path) -> None:
    try:
        import onnx
        from onnx import helper, numpy_helper, TensorProto
    except ImportError as exc:
        raise RuntimeError(
            "Missing `onnx` Python package. Install via: pip install onnx numpy"
        ) from exc

    if weights.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix [N_slice, K], got shape {weights.shape}")

    n_slice, k_dim = weights.shape
    w_t = np.ascontiguousarray(weights.astype(np.float32).T)  # [K, N_slice]

    x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [batch_m, k_dim])
    y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [batch_m, n_slice])
    w_init = numpy_helper.from_array(w_t, name="W_T")

    node = helper.make_node("MatMul", inputs=["X", "W_T"], outputs=["Y"], name="drex_linear")
    graph = helper.make_graph([node], "drex_hailo_linear", [x_info], [y_info], initializer=[w_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))


def compile_onnx_to_hef(
    onnx_path: Path,
    hef_path: Path,
    hw_arch: str,
    batch_m: int,
    k_dim: int,
    calib_samples: int,
) -> None:
    try:
        from hailo_sdk_client import ClientRunner
    except ImportError as exc:
        raise RuntimeError(
            "Hailo Dataflow Compiler (`hailo_sdk_client`) not found in this Python environment.\n"
            f"ONNX graph has been exported to: {onnx_path}\n"
            "Run this script inside the Hailo DFC container/venv to compile it to .hef."
        ) from exc

    runner = ClientRunner(hw_arch=hw_arch)
    runner.translate_onnx_model(
        str(onnx_path),
        onnx_path.stem,
        start_node_names=["X"],
        end_node_names=["Y"],
        net_input_shapes={"X": [batch_m, k_dim]},
    )

    rng = np.random.default_rng(42)
    calib = rng.standard_normal((calib_samples, batch_m, k_dim), dtype=np.float32) * 0.1
    runner.optimize(calib)

    hef_bytes = runner.compile()
    hef_path.write_bytes(hef_bytes)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile DREX linear shard into a Hailo .hef tile")
    ap.add_argument("--weights", required=True, help="Path to 2D .npy weight matrix [N_slice, K]")
    ap.add_argument("--out-dir", default="hailo_hefs", help="Output directory for DREX_HAILO_HEF_DIR")
    ap.add_argument("--hw-arch", default="hailo8l", choices=["hailo8l", "hailo8", "hailo10h", "hailo15h"])
    ap.add_argument("--batch", type=int, default=1, help="Fixed frame batch size M (default 1)")
    ap.add_argument("--calib-samples", type=int, default=64, help="Calibration batches for INT8 quant")
    ap.add_argument("--onnx-only", action="store_true", help="Only emit ONNX without calling Hailo DFC")
    args = ap.parse_args()

    w = np.load(args.weights)
    n_slice, k_dim = w.shape
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = f"linear_{n_slice}x{k_dim}" if args.batch == 1 else f"linear_{args.batch}x{n_slice}x{k_dim}"
    onnx_path = out_dir / f"{stem}.onnx"
    hef_path = out_dir / f"{stem}.hef"

    export_linear_onnx(w, args.batch, onnx_path)
    print(f"[DREX Hailo] Exported ONNX tile: {onnx_path} (M={args.batch}, N={n_slice}, K={k_dim})")

    if not args.onnx_only:
        compile_onnx_to_hef(onnx_path, hef_path, args.hw_arch, args.batch, k_dim, args.calib_samples)
        print(f"[DREX Hailo] Compiled HEF tile: {hef_path} (arch={args.hw_arch})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
