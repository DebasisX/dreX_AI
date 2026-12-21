# python/benchmarks/cuda_routes: CUDA route-selection study scripts

Scripts behind the recorded RTX 5050 profile-guided route study in
[`benchmarks/reports/rtx5050_profile_guided/`](../../../benchmarks/reports/rtx5050_profile_guided/README.md).
Each script pins dreX GPU routes (`cuda`, `vulkan`, `opencl`, hybrid prefill/decode) through the Python SDK,
checks that the outputs match, and times them against an existing campaign. No llama.cpp runs.

| Script | Purpose |
|---|---|
| `check_profiled_routes.py` | check and time profiled text inference per route against a campaign CSV |
| `recheck_profiled_prefill.py` | repeat the prefill measurements that disagreed with the campaign |
| `report_profiled_routes.py` | summarize the rechecks into the markdown report |

**Depends on:** `python/drex` and a shared library built with the GPU backends. **Used by:** the case study
in the report folder above. These are research scripts, not part of CI.
