#!/usr/bin/env python3
"""Compile DREX Vulkan GLSL compute shaders (.comp) to validated SPIR-V C++ header.

Emits drex/kernels/gpu/vulkan/vulkan_spirv.hpp with all arrays & byte-size constants
in namespace drex::hal::vkspirv.
"""

from __future__ import annotations

import glob
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
SHADER_DIR = ROOT / "drex" / "kernels" / "gpu" / "vulkan" / "shaders"
OUT_HPP = ROOT / "drex" / "kernels" / "gpu" / "vulkan" / "vulkan_spirv.hpp"

# Preserve legacy symbol names where stem differs from C++ identifier
STEM_TO_SYMBOL: Dict[str, str] = {
    "drex_gemm_fp8": "drex_gemm_fp8_e4m3",
    "drex_gemm_int8": "drex_gemm_int8_scaled",
}

# Sources that are compiled several times: symbol suffix -> preprocessor definitions
VARIANTS: Dict[str, Dict[str, List[str]]] = {
    "drex_few_rows": {
        f"{fmt}_{rows}": [f"WEIGHTS_{fmt.upper()}", f"ROWS={rows}"]
        for fmt in ("q8_0", "q4_0", "f16", "bf16") for rows in (1, 4, 8, 16)
    },
    # By head size: queries, tokens at a time, invocations (VulkanBackend::kAttentionTiles). With 256 invocations and heads of 256 the driver of
    # an RTX 5050 (610.74) never finished compiling: time a new variant with a real pipeline before using it.
    "drex_res_attention_coopmat": {
        str(d): [f"D={d}", f"G={g}", f"T={t}", f"LANES={lanes}"] for d, g, t, lanes in ((64, 64, 64, 128), (128, 64, 64, 128), (256, 32, 64, 128))
    },
    # By tile: rows, outputs, columns, invocations, type of the sums. Must match VulkanBackend::kMatrixTiles, which asks the driver whether it
    # allows them: a tile that breaks its rules (16 rows with 128 invocations, on an RTX 5050) gives wrong numbers, not an error.
    "drex_gemm_coopmat": {
        f"{fmt}_{i}{x}": [f"WEIGHTS_{fmt.upper()}", f"BM={bm}", f"BN={bn}", f"BK={bk}", f"LANES={lanes}", f"SUM={total if fmt != 'bf16' else 'float'}", *(["X_F16"] if x else [])]
        for fmt in ("q8_0", "q4_0", "f16", "bf16") for x in ("", "h")
        for i, (bm, bn, bk, lanes, total) in enumerate((
            (16, 16, 64, 64, "float"),
            (16, 64, 64 if fmt.startswith("q") else 128, 128, "float"),
            (32, 64, 64, 128, "float"),
            (128, 128, 32, 256, "float"),
            (128, 128, 64, 128, "float16_t"),
            (128, 128, 32, 128, "float16_t"),
            (256, 128, 32, 128, "float16_t"),
            (64, 128, 64, 128, "float16_t"),
            (128, 256, 32, 128, "float16_t"),
            (64, 64, 64, 128, "float16_t"),
        ))
        if not x or (total != "float" and fmt != "bf16")  # "h": activations in F16, for the tiles that sum in F16
    },
}


def find_vulkan_tool(name: str) -> Optional[Path]:
    found = shutil.which(name)
    if found:
        return Path(found)
    if sys.platform == "win32":
        exe = f"{name}.exe"
        candidates = sorted(glob.glob(rf"C:\VulkanSDK\*\Bin\{exe}"), reverse=True)
        for c in candidates:
            p = Path(c)
            if p.exists():
                return p
    return None


def compile_shader(
    glslc: Path,
    spirv_val: Optional[Path],
    src_path: Path,
    tmp_dir: Path,
    defines: List[str],
) -> List[int]:
    stem = src_path.stem
    dot = stem.endswith("_dp4a") or any(d in ("WEIGHTS_Q8_0", "WEIGHTS_Q4_0") for d in defines)
    target_env = "vulkan1.3" if "coopmat" in stem else "vulkan1.2" if (stem.endswith("_f16") or dot) else "vulkan1.1"
    spv_path = tmp_dir / f"{stem}.spv"

    cmd = [
        str(glslc),
        f"--target-env={target_env}",
        "-O",
        "-fshader-stage=compute",
        *(f"-D{d}" for d in defines),
        str(src_path),
        "-o",
        str(spv_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"glslc failed for {src_path.name} ({target_env}):\n{res.stdout}\n{res.stderr}"
        )

    if spirv_val is not None:
        val_cmd = [str(spirv_val), "--target-env", target_env, str(spv_path)]
        vres = subprocess.run(val_cmd, capture_output=True, text=True)
        if vres.returncode != 0:
            raise RuntimeError(
                f"spirv-val failed for {src_path.name} ({target_env}):\n{vres.stdout}\n{vres.stderr}"
            )

    raw = spv_path.read_bytes()
    if len(raw) % 4 != 0:
        raise RuntimeError(f"SPIR-V binary {spv_path} is not 4-byte aligned ({len(raw)} bytes)")
    words = list(struct.unpack(f"<{len(raw) // 4}I", raw))
    return words


def format_u32_array(sym: str, words: List[int]) -> str:
    lines = [f"inline constexpr std::uint32_t k_{sym}[] = {{"]
    for i in range(0, len(words), 8):
        chunk = words[i : i + 8]
        hex_items = ", ".join(f"0x{w:08X}u" for w in chunk)
        lines.append(f"    {hex_items},")
    lines.append("};")
    lines.append(f"inline constexpr std::size_t k_{sym}_bytes = sizeof(k_{sym});")
    return "\n".join(lines)


def main() -> int:
    glslc = find_vulkan_tool("glslc")
    if glslc is None:
        print("ERROR: glslc not found on PATH or C:\\VulkanSDK\\*\\Bin", file=sys.stderr)
        return 1
    spirv_val = find_vulkan_tool("spirv-val")
    if spirv_val is None:
        print("WARNING: spirv-val not found; skipping validation", file=sys.stderr)

    comp_files = sorted(SHADER_DIR.glob("*.comp"))
    if not comp_files:
        print(f"ERROR: No .comp files found in {SHADER_DIR}", file=sys.stderr)
        return 1

    blocks: List[str] = [
        "#pragma once",
        "// Auto-generated by scripts/codegen/compile_vulkan_shaders.py — do not edit manually.",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace drex::hal::vkspirv {",
        "",
    ]

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        for src in comp_files:
            stem = STEM_TO_SYMBOL.get(src.stem, src.stem)
            for suffix, defines in VARIANTS.get(src.stem, {"": []}).items():
                sym = f"{stem}_{suffix}" if suffix else stem
                words = compile_shader(glslc, spirv_val, src, tmp_dir, defines)
                print(f"[Vulkan SPIR-V] {src.name} -> k_{sym} ({len(words) * 4} bytes)", flush=True)
                blocks.append(format_u32_array(sym, words))
                blocks.append("")

    blocks.append("} // namespace drex::hal::vkspirv")
    blocks.append("")

    OUT_HPP.write_text("\n".join(blocks), encoding="utf-8")
    print(f"[Vulkan SPIR-V] Wrote {OUT_HPP} ({len(comp_files)} shaders)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
