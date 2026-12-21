# Historical laptop measurements before integration

See [the current campaign](README.md) for the integrated planner, current validation checks and sweep results. The figures below describe the earlier laptop-only implementation.

## RTX 5050 Laptop GPU inference review

The optimized CUDA path led the saved llama.cpp results in 8 of 15 Qwen cases and 3 of 15 Llama cases. Three Llama prompt tests crossed the time limit and count as no win. Gemma failed independent validation. The numbers below are diagnostic means. Small leads can disappear on repeated runs.

## Method

The original campaign covered 31 configurations and 465 workload entries on an i7-13700HX with Intel UHD and an 8 GB RTX 5050 Laptop GPU. The new check reused its model files, machine profile, CPU logits, CPU next tokens and llama.cpp b13333 CPU, Vulkan and CUDA timings. Qwen uses the pure Q4_0 conversion from F16 on both engines. The original mixed file was incompatible with some backends.

Deep tuning ran with all device classes enabled, a 128-token prompt hint, a 128-step output hint and a 22-second deep budget. Each model reopened in auto mode. CUDA won for Qwen and Llama. The check used one warm-up and three timed runs per workload without cooldown. Each cell compares mean tokens per second against the highest saved llama.cpp mean for that workload. The runs were separate, so clock, power and temperature differences can affect the comparison. A cut means elapsed time exceeded 1.6 times the saved time. In-flight GPU calls must return before the host can stop. No new llama.cpp run was made.

PP measures prompt processing, TG measures generation after one input token, and PG measures combined throughput with 128 output tokens.

| Workload | Qwen Q4 | llama.cpp | Llama F16 | llama.cpp |
|---|---:|---:|---:|---:|
| tg128 | 620.1 | 451.6 | 122.6 | 123.6 |
| pp128 | 16,903.5 | 18,615.0 | 8,218.3 | 10,115.8 |
| pp256 | 19,629.2 | 23,815.6 | cut | 13,862.9 |
| pp512 | 21,727.9 | 25,682.7 | cut | 14,377.4 |
| pp1024 | 23,404.1 | 25,711.7 | cut | 14,988.9 |
| pp2048 | 20,729.7 | 23,922.0 | 9,232.1 | 14,476.9 |
| pp4096 | 18,045.3 | 19,508.2 | 8,624.2 | 10,787.4 |
| pp8192 | 14,542.6 | 15,114.3 | 7,213.0 | 9,832.0 |
| pg128,128 | 1,152.4 | 868.6 | 243.1 | 242.1 |
| pg256,128 | 1,780.6 | 1,285.8 | 357.7 | 354.6 |
| pg512,128 | 2,700.6 | 1,993.6 | 579.2 | 563.1 |
| pg1024,128 | 4,427.5 | 3,254.8 | 991.8 | 1,005.4 |
| pg2048,128 | 6,837.6 | 5,092.9 | 1,681.3 | 1,743.0 |
| pg4096,128 | 8,633.2 | 7,296.1 | 2,658.2 | 2,859.8 |
| pg8192,128 | 9,250.4 | 9,162.4 | 3,434.6 | 4,128.7 |

## What changed

* The previous CUDA attention loop synchronized threads inside a serial walk over keys. Prefill now computes 16 causal rows per warp with BF16 tensor cores and FP32 accumulation on compatible devices. Other supported single-sequence shapes use a warp implementation. A 64-wide BF16 decode path processes eight keys concurrently per block and merges once per partition. The original paged and quantized KV paths remain available.
* CUDA now uses local RoPE tables on sliding-window layers. Repeated resident GEMMs can reuse converted weights when memory permits. The original weights remain available for decode. BF16 prefill scratch accounts for the number of partitions actually needed.
* The planner compares first-token time plus expected decode steps times median step time. Tail checks use the same horizon with p95 step time. The default is 64 steps, configurable through DREX_EXPECTED_DECODE_STEPS. The cache separates different horizons and kernel revisions. Deep tuning rechecks competitive candidates at a longer prompt length when time permits. The nearest measured bucket applies at request boundaries.
* Accelerator screening with CPU enabled uses independent CPU logits. Warm decode cost alone above twice the best measured request cost prunes a candidate. This heuristic can miss a specialized prefill path. Per-kernel dispatch still uses capability and shape checks. The planner measures complete placements and does not exhaustively time every CUDA variant.
* Release builds retain nonfinite checks. Assuming finite values caused invalid timings to survive screening in the failure tests.

## Empirical roofline

The saved CUDA probe measured 252.17 GB/s and 22.20 TFLOP/s. Separate short tests on this laptop measured median read throughput of 303.0 GB/s, device copy traffic of 247.6 GB/s and BF16 cuBLAS throughput of 26.75 TFLOP/s at 2048 square. Each median used seven groups of twelve operations after warm-up. The read test consumed 256 MiB of uint4 values, summing sixteen vectors per thread. Copy traffic includes reads and writes. The matrix test used FP32 accumulation. These are sustained reference rates for those operations. Effective clocks and shape efficiency vary.

At 128 prompt tokens, divide the BF16 rate by the planner's linear FLOP count per token for an optimistic compute estimate. For generation, divide streaming bandwidth by estimated weight and KV bytes per step. These estimates omit dispatch, synchronization, intermediate traffic and some attention work. Long-context attention increases both compute and KV traffic. A cache hit or a different matrix shape can exceed these estimates.

| Model | GFLOP per prompt token | MB per decode | Idealized PP tokens/s | Idealized TG tokens/s |
|---|---:|---:|---:|---:|
| q4 | 0.718 | 279.4 | 37,265 | 1,084.4 |
| f16 | 1.950 | 2475.7 | 13,715 | 122.4 |
| q8 | 1.400 | 1065.6 | 19,102 | 284.3 |

F16 generation is near the measured streaming estimate. Its prompt gap remains large. Qwen generation has more headroom in quantized matrix-vector products, KV traffic and launch overhead. A kernel-level trace would be needed to apportion the remaining time.

## Correctness

Passing requires at least six of eight prefix predictions against both saved CPU references and cosine at least 0.995 against saved dreX CPU logits. Qwen scored 8/8 against both and 0.99970. F16 scored 7/8 against llama.cpp, 6/8 against dreX and 0.99981. Both also matched full prefill on nine teacher-forced incremental predictions at lengths 16, 17, 127, 128, 129, 511, 512, 513 and 2048.

Gemma CUDA improved from two matches against llama.cpp to seven after the local RoPE change, but its cosine was 0.98986. A newly loaded CPU-only path also differed from the saved tuned CPU reference at 0.99146. This rules out attributing all of the numerical drift to CUDA. Keep the saved reference unchanged and isolate the first layer with divergent activations before ranking Gemma. An internal validation label alone does not establish agreement with the saved reference.

## Final planner check

After timing, the CPU screen was extended to three input distributions. Deep and auto modes now run the same checks, so resuming a partial search cannot skip the interior vocabulary sample. A separate fresh-cache check with a 12-second deep budget rejected Gemma CUDA and returned CPU. That CPU path also missed the saved cosine threshold. Qwen and Llama retained CUDA and repeated all nine incremental matches. The short budget left some selections provisional. The table records the earlier 128-step timing run with the same CUDA kernels. The last check exercised selection and correctness only.

## Reproduce

Use a separate output directory for each build. The campaign directory must contain the matching weights, profile, saved reports and CPU checks. The checked-in default hardware profile was left untouched.

```powershell
$env:DREX_EXPECTED_DECODE_STEPS = '128'
$env:PATH = "$PWD\lib;$env:PATH"
python python/benchmarks/cuda_routes/check_profiled_routes.py ../drex-rtx5050 build/opt/bin/drex_lib.dll build/opt/recheck q4 f16 q8 --budget 22 --check-decode
```
