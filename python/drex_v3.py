"""Backward-compatible re-export shim for legacy `python.drex_v3` imports."""

from python.drex import (  # noqa: F401
    HW_ALL,
    HW_CPU,
    HW_GPU,
    HW_NPU,
    DrexImagePipeline,
    DrexRuntime,
    DrexStats,
    SamplingParams,
    StatsSummary,
    compiled_config,
    get_clib,
    hw_mask_name,
    parse_hw_mask,
)
