# Command-line tools

The three programs in [`tools/`](../../tools/README.md). Each prints its options with `--help`.

## drex_probe

Profiles the machine (stage 1 of the pipeline). `scripts/build/profile` builds and runs it.

```
drex_probe [options]
  -o, --output <path>      profile JSON to write (default: drex_hw_profile.json)
      --emit-header <path> also emit drex_compiled_config.hpp (+ drex_compiled_accel_config.hpp beside it)
      --quick              fast probe (~10-15 s): coarse sweeps, no thermal window
      --deep, --exhaustive wide sweeps: 512 MB cold buffers, 5 s thermal window (several minutes)
      --dtypes <csv>       only tune these dtypes' kernel policies (e.g. f16,q4_0,q8_0)
      --no-thermal         skip the sustained accelerator thermal-derate window
      --verify-only        check an existing profile's fingerprint and re-validate its tuned decode policies
```

`--verify-only` exits with 0 (valid), 2 (stale: the machine or driver changed) or 3 (a tuned policy no longer
beats the default). What the probe measures: [drex/profiler](../../drex/profiler/README.md).

## drex_cli

Chat, one-shot generation, benchmarks and image generation.

```
drex_cli --mode chat|bench|report|llm|t2i|i2i|edit --model <dir|file.gguf> [options]
```

| Mode | What it does |
|---|---|
| `chat` | interactive chat with `/bench`, `/peak`, `/tune`, `/models`, `/hw`, ... ([getting-started.md](../getting-started.md#commands-inside---mode-chat)) |
| `bench` | pre-warmed one-shot benchmark: TTFT, prefill and decode tok/s, ITL avg/p50/p95/min/max, GPU share, placement |
| `report` | measures the machine, then prompts, generation and serving on each device mode, in turns with llama.cpp when `--llama-bin <folder>` is given; writes `report.json` (no user names or folders inside) |
| `llm` | one-shot text or vision-language generation |
| `t2i`, `i2i`, `edit` | Qwen-Image text-to-image, image-to-image (`--image`, `--strength`), multi-image edit |

| Option | Meaning |
|---|---|
| `--model, -m <path>` | GGUF file or HF model / pipeline directory |
| `--profile <json>` | hardware profile (default `drex_hw_profile.json`) |
| `--prompt, -p <text>` | prompt; tokenized natively when the model carries its tokenizer (GGUF), else through Python `transformers` (`--python <exe>`, `--tokenizer <dir_or_id>`) |
| `--tokens <id,id,...>` | raw token ids instead of a prompt |
| `--max-tokens <N>` | new tokens (default: until EOS; bench: 64) |
| `--max-seq <N>` | KV cache capacity (default 2048) |
| `--dtype <fmt>` / `--quant` | runtime weight format (`auto`, `bf16`, `f32`, `q8_0`, `q4_0`, ...) |
| `--pack-b`, `--no-pack-b` | NR-interleaved weight packing on or off (default: from the profile) |
| `--kv-dtype <fmt>` | KV cache precision: `bf16`, `int8`, `fp8`, `q4_0` |
| `--batch <N>` | batch size (default from the profile) |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--repeat-last-n`, `--presence-penalty`, `--frequency-penalty`, `--seed` | sampling (temperature 0 is greedy) |
| `--speculative`, `--no-speculative` | guess tokens from earlier text and check several at once, with the same output (default: on where the CPU runs the model, off in `--mode bench`) |
| `--draft-model <path>` | let a small model with the same vocabulary guess too |
| `--draft-k <K>` | most guesses per step (default: as many as pay off, measured while running) |
| `--hw-cpu`, `--hw-gpu`, `--hw-npu`, `--hw-all`, `--hw <spec>`, `--no-hetero` | devices to use (`--hw cpu+gpu`, ...); `--no-hetero` is CPU only |
| `--tune <mode>` | execution strategy: `auto` (default), `quick`, `deep`, `verify`, `offline`, `off` |
| `--tune-budget <s>` | startup time `auto` and `quick` may spend tuning (default 10) |
| `--prepare-only`, `--prepare-lengths <csv>` | save verified offline choices for these prompt lengths, then exit |
| `--strategy-cache <dir>` | where strategies are stored (default: per-user cache) |
| `--show-strategy`, `--strategy-report <file>` | print the selected strategy; write every candidate and measurement as JSON |
| `--modes <list>`, `--llama-bin <folder>`, `--quick`, `--out <file>` | `--mode report`: device modes (default `cpu,gpu,all`), folder of the llama.cpp programs, 2 rounds with short prompts only, where to write |
| `--dit`, `--dit-config`, `--vae`, `--text-encoder` | Qwen-Image components |
| `--width`, `--height`, `--steps`, `--cfg`, `--neg-prompt`, `--strength`, `--image, -i`, `--out, -o` | Qwen-Image generation |

## drex_serve

OpenAI-compatible HTTP server with continuous batching over a paged KV cache.

```
drex_serve --model <path.gguf|hf_dir> [options]
  --profile <json>     hardware profile (default: drex_hw_profile.json)
  --host <ip>          bind address (default: 0.0.0.0)
  --port <num>         HTTP port (default: 8000)
  --max-batch <N>      concurrent sequences in the continuous batch (default: 8)
  --max-seq <N>        context length per slot (default: 4096)
  --kv-blocks <N>      physical paged-KV blocks (default: 1024)
  --prompt-step-ms <N> about how long running requests wait for a piece of another prompt (default: 200; CPU serving)
  --no-prefix-cache    compute every prompt from the start, also when an earlier one began the same way
  --no-speculative     do not guess tokens from earlier text (guesses never change an answer, only its speed)
  --kv-dtype <fmt>     bf16 | int8 | fp8 | q4_0 (default: bf16)
  --hw <mask>          all | cpu | gpu | npu | cpu+gpu | cuda | rocm (default: all)
  --no-hetero          CPU only
  --tune <mode>        auto | quick | deep | verify | off | offline (default: auto)
  --tune-budget <s>    startup tuning time (default: 10)
  --strategy-cache <d> strategy folder (default: per-user cache)
```

| Endpoint | |
|---|---|
| `GET /health` | server and hardware readiness |
| `GET /v1/models` | OpenAI model list |
| `POST /v1/chat/completions` | OpenAI chat completions, JSON or SSE (`"stream": true`) |
| `POST /v1/completions` | OpenAI text completions, JSON or SSE |
| `GET /metrics` | Prometheus: tok/s, KV blocks, GPU/NPU split |

`scripts/run/serve.sh` builds it on first use and passes the repository's profile.

## drex_servebench

Load generator for the same scheduler, without HTTP. `drex_servebench --help` lists all options. `--strategy-report <file>` writes what the
tuner tried for single requests and for batches.

```
drex_servebench --model <file> --hw cpu --clients 1,4,16 --prompt 128 --gen 64
drex_servebench --model <file> --hw cpu --rate 2 --requests 32 --spread 0.5
drex_servebench --model <file> --hw gpu --clients 1,4,16 --slots off     # without serving slots, for comparison
```
