# Profile-guided text inference on the RTX 5050 laptop

> **Superseded.** This is the earlier route-selection sweep, recorded before the dynamic CUDA IMMA/FP16/FA2
> kernels. The current results on this laptop are in
> [`../2026-12-21_i7-13700hx_rtx5050_vs_llamacpp/`](../2026-12-21_i7-13700hx_rtx5050_vs_llamacpp/README.md)
> (45/45 ahead of llama.cpp).

## Scope

This run uses the i7-13700HX, Intel UHD graphics and an 8 GB RTX 5050 Laptop GPU. The local probe exposed CUDA, Vulkan and OpenCL. No usable NPU appeared. The engine starts from upstream commit `f1ac90a`. The local tests do not reproduce the A100, Android or Iris Xe results.

The [workload matrix](matrix.csv) contains one row per model, configuration and test. The [close comparisons](rechecks.csv) are separate repeat runs. A blank throughput means there was no eligible timing. The [earlier laptop review](pre_integration_results.md) predates integration.

## Automatic results

Every one of the 24 model and configuration combinations was attempted. Of 360 planned workload cells, 53 yielded eligible samples, nine were stopped during measurement, three exceeded the projected time budget and 295 were left untimed after screening, rejection or timeout. This is a bounded sweep with incomplete timings.

Automatic selection produced 28 eligible measurements across 45 workloads. It led on mean throughput in 12. Only three automatic workloads passed the statistical screen. They were Qwen PG128, PG256 and PG8192, each with 128 output tokens.

| Model | Automatic choice | Higher mean / 15 | Passed screen | TG128 dreX | TG128 best llama.cpp |
|---|---|---:|---:|---:|---:|
| Qwen Q4_0 | CUDA for timed lengths, CPU at 32 | 11 | 3 | 529.2 | 451.6 |
| Gemma Q8_0 | CPU after accelerator accuracy failures | 0 | 0 | Cut | 178.5 |
| Llama F16 | CUDA | 1 | 0 | 118.0 | 123.6 |

Qwen led all seven combined workloads and trailed on PP256 through PP2048. Its 8192-token prefill reached 20,475 tokens/s against 15,114. The selected 32-token CPU route returned token 93 in offline replay. Llama trailed by about 26 to 27 percent on PP512 through PP2048. Its only positive mean, PG512, was within 0.04 percent of the baseline. PP256 hit the cutoff and PG8192 exceeded the two-second projected time budget. Gemma has no eligible accelerator result against the saved reference.

The matrix uses the final revision 6 automatic and independent screens. The revision field is available when a strategy was loaded. All-device validation includes the 32-token route actually used, including CPU fallback. The two additional stress inputs were checked again in a separate cache replay for the automatic configurations. Pins cannot borrow the CPU fallback. Qwen's fixed CUDA and GPU-only routes passed the original prefix check but failed the added test. Gemma's accelerator routes failed numerical checks or ran out of time. A rejection or timeout provides no evidence of a speed win.

The five repeat comparisons were selected because the preceding run was close. Both sides used the same model bytes as the saved campaign. The llama.cpp repeats used its saved CUDA device, thread count, flash attention flag, offload count and build, with two warm-ups followed by seven measured runs. The inter-test delay was disabled. Qwen PP256 and PP1024 were ahead on this repeat, while PP512 was 2.55 percent behind. Both Llama repeats were behind. These data predate the final short-length guard.

## Independent backend findings

The short prompt check measured Qwen cosine values of 0.97164 for GPU-only, 0.97705 for pinned CUDA, 0.99476 for Vulkan and both Vulkan hybrids, and 0.97484 for OpenCL. All fell below 0.995. The CPU-only route passed and measured 94.7 tokens/s against 98.9 for llama.cpp CPU before hitting the prefill cutoff. Qwen's automatic result depends on permitting both CPU and GPU execution.

Gemma's resumed CPU search compared nine pairs and reported a 2.72 percent estimated request-time gain against its internal incumbent. This is a CPU tuning result. Decode still missed the 178.5 tokens/s best saved llama.cpp mean. The pinned CUDA, GPU-only, Vulkan and Vulkan hybrid candidates failed the trusted comparison. OpenCL hit its wall-clock budget. The separate CPU-only screen ended with a provisional strategy.

For Llama, full CUDA and GPU-only configurations passed the CPU comparisons. Its CPU and hybrid searches did not validate a route within budget, and OpenCL timed out. Neither established a statistically reliable speed win. Vulkan reached 115.1 tokens/s on TG128 versus 116.9 with llama.cpp Vulkan and stopped at the PP128 screen.

## Regression checks

The release suite uses generated kernel vectors for 22 weight formats and eight RoPE configurations. The tokenizer fixtures come from the llama.cpp b13333 vocabularies. The small Hugging Face models cover Qwen2, Gemma 3 and Llama 3. All 11 CTest targets passed. The 26 end-to-end cases include the Gemma 3 llama.cpp-style metadata variant. Linear and attention parity passed for CUDA, Vulkan and OpenCL. Twelve checks for unavailable hardware or software backends were skipped. The local build uses MinGW and the Windows NVIDIA driver. Other platforms and unavailable accelerators require their own verification.

Qwen and Llama each prepared 15 exact input lengths. The cached automatic sweep ran zero CUDA timing trials and reused 51 and 61 choices, respectively. A separate offline test verified the 128-step decode limit, rejection of an unprepared 17-token input, selection of the CPU route at 32 for Qwen, and restoration of the resident CUDA path for the next longer request.

## Using the planner

The campaign numbers above predate the unified snapshot. Auto, Deep and Offline now share a cache for single-request text inference. A separate search journal holds unfinished comparisons. It can resume across starts without publishing provisional routes to Offline.

| Mode | Behavior |
|---|---|
| `auto` | Load compatible routes and automatically save validated startup results. The startup deadline ends with startup. On first use of an unseen CUDA shape, time the relevant kernels once and save successful prompt coverage. |
| `deep` | Recheck the incumbent against eligible placements and kernel variants. Revisit previously learned CUDA buckets and publish the validated result automatically. Optional preparation lengths add exact prompts before the commit. |
| `offline` | Require a matching prepared snapshot. Reject an uncovered initial prompt or requested generation horizon. Run no timing search. Driver setup, weight uploads and graph capture may still occur. |

Inspect `strategy_report()` for `prepared_lengths`, `snapshot_revision`, `backend_trials`, `backend_reused` and warnings. A startup hint can round to a different trial size. Use Auto for a new exact prompt length or include it in a Deep preparation list before requesting Offline replay. A previously unseen length can share kernels with a covered length. It still needs its own coverage entry. An interrupted search or failed preparation keeps the last complete snapshot. A concurrent writer cannot overwrite a newer revision.

Deep retimes eligible saved CUDA choices. Within a 0.5% timing margin it favors the incumbent. The placement comparison uses the existing paired promotion rules. Device-specific cuBLASLt heuristic lists can change. The cache stores indices and resolves them again on the live driver.

The existing `quick`, `verify` and `off` modes remain available. Run quick or deep tuning between requests. An application can cancel an active search. An individual native call can still take time to finish. The campaign isolates each route in a worker to enforce a wall-clock limit.

A Python application can first use Auto, then run Deep between requests, then reopen Offline. The hardware profile must come from this host. Use the same model, context capacity, mask, cache and decode hint on both opens.

```python
from python.drex import DrexRuntime, SamplingParams

options = dict(hw_profile_json=profile, lib_path=library, hw_mask=7,
               max_seq_len=8384, expected_decode_steps=128, cache_dir=cache)
with DrexRuntime(**options, tune="auto", prepare_lengths=(1, 32, 128, 1024)) as rt:
    rt.load_model(model)
    rt.prefill([100 + i % 50 for i in range(128)])
    print(rt.strategy_report()["prepared_lengths"])
    rt.reset()
    print(rt.tune("deep"))  # Optional. Auto already saves validated results.

with DrexRuntime(**options, tune="offline") as rt:
    rt.load_model(model)
    token = rt.prefill([100 + i % 50 for i in range(128)],
                       sampling=SamplingParams(temperature=0.0))
    assert rt.strategy_report()["backend_trials"] == 0
```

For stricter accuracy checks, pass `validation_tokens` and `validation_logits` on both opens. The latter is the entire trusted final-position vocabulary vector for those tokens. Their fingerprint isolates the cache. When no validated plan is available, a request with this constraint fails. A provisional search can resume on the next load. Without a supplied reference, GPU-only tuning cannot establish CPU parity on its own.

The CLI accepts `--prepare-only --prepare-lengths 1,32,128,1024` for deep preparation and `--tune offline` for replay. `DREX_EXPECTED_DECODE_STEPS` sets the horizon, defaulting to 64. C callers should zero-initialize `drex_tune_options_t` and set `struct_size`. Preparation and trusted examples target single-request text inference. Batched serving has separate strategy records.

## How decisions are made

* The planner estimates phase time per operator using the tensor format, measured compute and bandwidth, causal attention, local windows, KV traffic and available launch, sync and export costs. The estimate orders candidates. Measurements determine which eligible candidate runs.
* The request objective is first-token latency plus expected decode steps times median step latency. Tail checks substitute p95 step latency. Validated strategies for a different requested horizon can compete within the same prompt bucket. A live KV sequence retains its placement.
* Before spending time on a slower placement, the tuner measures warm decode. It prunes a candidate whose decode cost alone exceeds twice the best measured request. This can miss a useful specialist when the requested output length differs substantially from the tuning hint.
* CUDA retains the upstream multi-shape engine and paged path. Compatible requests can also try warp or tensor attention, vector FP16 decode and reusable BF16 conversions of Q4_0, aligned Q8_0 and F16 weights. The original decode weights remain available. Conversions reserve space for activation growth. An already resident model counts toward the memory it can reuse on its own backend.
* Local-attention layers use their own RoPE tables. CPU validation covers scattered, consecutive and repeated IDs. An additional short-shape test checks the next contiguous block of vocabulary IDs. If that check fails on an accelerator and CPU execution is allowed, a separately checked CPU route can cover that exact length. Fixed pins remain isolated from automatic selection.
* Kernel records contain reconstructible choices rather than pointers. cuBLASLt algorithm indices are resolved against a fresh heuristic query. Device, driver, model layout, precision, mask, workload hint, optional reference and kernel revision constrain reuse. A snapshot is published after every requested length completes preparation. Preparation checks execution and fallback, while numerical probes cover a sample of inputs. The cache does not prove correctness for every possible sequence.

To check a CUDA device with a local model, run the following from the repository root. The test uses a temporary cache and checks first-use timing, warm reuse, Deep publication, greedy output and Offline replay.

```sh
python tests/devices/test_cuda_cache.py --lib "$LIB" --profile "$PROFILE" --model "$MODEL"
```

## Validation and measurement

The models are Qwen2.5-0.5B-Instruct pure Q4_0, Gemma 3 1B IT Q8_0 and Llama 3.2 1B Instruct F16. The original public Qwen quantization mixed formats. Both local engines used the same pure Q4_0 conversion of the F16 source with llama.cpp b13333. The CSV includes model hashes. The saved CPU, Vulkan and CUDA llama.cpp samples provide 135 reference cells.

Each model has 15 workloads. TG128 times 128 decode calls after one input token. PP times prefill for powers of two from 128 through 8192. PG counts input length plus 128 output tokens and times prefill plus 127 decode calls. All rates use tokens per second. The eight dreX configurations are all devices, GPU only, CPU only, fixed CUDA, fixed Vulkan, fixed OpenCL, Vulkan prefill with CPU decode, and Vulkan prefill with shared decode.

For CPU, CUDA and Vulkan pins the comparison uses the corresponding llama.cpp backend. Automatic, GPU-only, OpenCL and hybrid configurations face the fastest saved mean for each workload. Before ranking, eight input prefixes must agree on at least six next tokens with each saved CPU reference. The 32-token logits must also reach 0.995 cosine with saved dreX CPU logits. Two more 32-token stress prompts use consecutive IDs beginning at the prompt length and a repeated ID. They are compared with a separate CPU-only runtime. The test rejects reported fallback and records actual execution. These checks sample the route and cannot certify every length or model family.

The worker stops a slow decode early and cuts a timed sample whose elapsed time exceeds 1.4 times the target duration. The first prefill can use a bounded graph setup pass. A failed TG or first PP canary stops that route. A separate process deadline handles blocking native calls. The runner also skips work projected to exceed the per-call limit. A skipped or cut cell earns no win.

Two warm-up passes precede three measured samples. A positive mean difference is labeled `ahead` unless it also passes the one-sided log-rate Welch screen against every applicable backend. The screen uses a conservative two-degree-of-freedom Student tail and a 0.05 / 45 threshold within each mode. The CSV's `win` label means the comparison passed that screen. These are historical, unpaired samples on a laptop with variable clocks. They do not establish sustained superiority across power states or independent restarts. The close reruns are sensitivity checks, never pooled into the primary comparisons.

### Why numerical validation matters

On Gemma, using local RoPE tables for local layers improved agreement, but CUDA still scored roughly 0.990 to 0.991 against the saved CPU logits. Repeated single-token IDs produced about 0.809 in a separate GPU diagnostic. Restoring the original release arithmetic for the model translation unit reproduced the saved CPU logits. The planner and tests retain nonfinite checks. The first divergent CUDA layer has not been isolated.

A separate Qwen test with IDs 32 through 63 exposed a 0.972 cosine and argmax 9 on a CUDA path. Both llama.cpp CPU and CUDA, and dreX CPU, returned 93. Changing the attention implementation alone recovered the argmax in one test, but cosine stayed below 0.995. This is why placement must be checked when reading the 32-token cosine. A CPU check cannot certify the CUDA path.

### Where time goes

The saved CUDA profile reports 252.17 GB/s of bandwidth and 22.20 TFLOP/s. The earlier independent read and BF16 GEMM probes measured 303.0 GB/s and 26.75 TFLOP/s. These rates depend on the operation and power state. The following estimates divide those independent rates by model weight traffic or linear work. They exclude attention, launch overhead, conversions and KV growth.

| Model | MB read per decode token | Linear GFLOP per prompt token | Read estimate, tokens/s | Compute estimate, tokens/s |
|---|---:|---:|---:|---:|
| Qwen Q4_0 | 279.4 | 0.718 | 1,084 | 37,256 |
| Gemma Q8_0 | 1,065.6 | 1.400 | 284 | 19,107 |
| Llama F16 | 2,475.7 | 1.950 | 122 | 13,718 |

F16 decode reads about 2.48 GB per token. At 118 tokens/s it requires approximately 292 GB/s, close to the measured read throughput. A 124-token/s llama.cpp result also shows why the measured reference is an estimate. Repacking F16 and Q4 weights once avoids paying conversion cost on every prompt. Retaining the output head on device avoids a measured Llama slowdown when free-memory accounting charged an already resident copy twice. The remaining F16 prefill gap needs per-layer timings for GEMM, attention, output projection and graph setup. Qwen has more decode headroom. The next comparison should isolate Q4 unpack, activation quantization, reductions and KV reads. No kernel-level trace was collected to assign percentages to those costs.


## Reproduction

From the repository root, set `$campaign` to the existing machine campaign containing `drex_hw_profile.json`, `weights` and `results`. These commands use its saved references and do not launch llama.cpp. Give each run a separate output directory to preserve earlier evidence.

```powershell
$env:PATH = "$PWD\lib;$env:PATH"
$lib = "build/opt/bin/drex_lib.dll"
python python/benchmarks/cuda_routes/check_profiled_routes.py $campaign $lib build/opt/retest q4 f16 --modes all --budget 38 --slowdown 1.4 --route-limit 120
python python/benchmarks/cuda_routes/check_profiled_routes.py $campaign $lib build/opt/retest q8 --modes all --budget 22 --no-prepare --slowdown 1.4 --route-limit 32
python python/benchmarks/cuda_routes/check_profiled_routes.py $campaign $lib build/opt/retest q4 q8 f16 --modes cuda gpu --budget 24 --slowdown 1.4 --route-limit 95
python python/benchmarks/cuda_routes/check_profiled_routes.py $campaign $lib build/opt/retest q4 q8 f16 --modes cpu vulkan opencl hybrid shared --budget 7 --no-prepare --slowdown 1.4 --route-limit 17 --call-limit 1.6
python python/benchmarks/cuda_routes/report_profiled_routes.py $campaign build/opt/retest build/opt/matrix.csv
```

If a close comparison stays provisional, another start with the same cache resumes it. This was needed for Gemma. A second pass used an 18-second deep budget. Use `python/benchmarks/cuda_routes/recheck_profiled_prefill.py` to retime just the close CUDA prefill references. `--only` accepts workload keys such as `pp512` and `--cached` skips the initial deep pass.

## Remaining engineering work

1. Trace Gemma at the layer boundaries using identical hidden states and compare Q/K normalization, rotary tables, local attention, the activation and output projection. Reject a device variant at the first verified divergence. Test additional models and input distributions before widening coverage.
2. For Qwen, isolate the projection and attention errors on consecutive IDs. Compare intermediate values with a higher-precision reference. The exact-length CPU route is a safety measure and adds placement-switch overhead.
3. For F16, measure kernel and memory traffic before adding more variants. Compare fused projections and attention schedules using the actual layer shapes, then retest the whole request. Preserve the existing paged server path.
4. Revalidate each independent backend after further numerical fixes. Repeat the close comparisons in randomized order under matched power and thermal conditions across fresh processes. Run separate regression campaigns on A100, mobile devices and NPU-capable hosts. The laptop alone cannot validate those deployments.
