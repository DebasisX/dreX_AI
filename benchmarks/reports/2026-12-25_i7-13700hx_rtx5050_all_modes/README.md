# i7-13700HX + RTX 5050 Laptop: every device mode against llama.cpp

Measured on 2026-12-25 with `drex_cli --mode report` at commit `eff0c39`, MinGW g++ 15.2 build. The files here are the unchanged output.

**Result:** in 99 cases (3 models x 3 device modes x 11 workloads) dreX is ahead in 88, 11 are ties, none is lost. A difference inside the
spread of the runs, or below 3%, counts as a tie (`python -m python.benchmarks next`, [`win_matrix.json`](../../win_matrix.json)).

**Machine:** 8 fast and 8 slow cores, one channel of DDR5-4800, 16 GB, RTX 5050 Laptop 8 GB, Windows 11, plugged in, "balanced" power mode.

**llama.cpp:** b13333, CUDA build. On the CPU it runs with `-dev none` and with the thread counts and the attention mode that a trial at the
start found fastest for each model; on the GPU with `-ngl 99 -fa 1`.

Qwen was measured a second time, with the same engine: at first the trial had picked poor settings for llama.cpp on the CPU, because it ran
them in one fixed order while the laptop warmed up. The trial runs forwards and backwards since then.

**How to read it:** tokens per second, means of three rounds in which the engines take turns in changing order. `pp` = prompt, `tg` =
generation, `pg` = both, `serve128,64@b4` = 4 clients that each send a prompt of 128 and get 64 tokens (prompt and output tokens counted),
`ttft` = first tokens per second and client. dreX serves through its scheduler, llama.cpp through `llama-batched-bench`; neither
goes through HTTP. Guesses (speculative decoding) are off.


## Qwen2.5-0.5B Q4_0

| | dreX `cpu` | llama.cpp CPU | dreX `gpu` | llama.cpp CUDA | dreX `all` |
|---|---:|---:|---:|---:|---:|
| `pp128` | 2,256 | 1,067 | 23,551 | 17,563 | 24,384 |
| `pp512` | 2,277 | 1,022 | 31,586 | 25,979 | 30,259 |
| `pp2048` | 1,771 | 794 | 32,122 | 21,419 | 30,977 |
| `tg64` | 115.9 | 97.0 | 587 | 406 | 602 |
| `pg512,64` | 719 | 465 | 4,719 | 3,056 | 4,743 |
| `serve128,64` | 314 | 237 | 1,599 | 897 | 1,582 |
| `serve128,64@b4` | 743 | 559 | 5,680 | 3,072 | 5,813 |
| `serve128,64@b8` | 1,136 | 663 | 8,445 | 4,544 | 8,405 |
| `ttft128` | 18.7 | 8.0 | 181.2 | 31.3 | 177.4 |
| `ttft128@b4` | 4.7 | 2.0 | 57.3 | 38.6 | 64.7 |
| `ttft128@b8` | 2.4 | 1.0 | 33.4 | 22.6 | 31.4 |

llama.cpp on the CPU: 16 threads for prompts, 8 for generation, flash attention on.

## Gemma-3-1B Q8_0

| | dreX `cpu` | llama.cpp CPU | dreX `gpu` | llama.cpp CUDA | dreX `all` |
|---|---:|---:|---:|---:|---:|
| `pp128` | 1,199 | 355 | 12,482 | 10,273 | 11,722 |
| `pp512` | 1,246 | 365 | 16,186 | 16,148 | 15,273 |
| `pp2048` | 1,154 | 330 | 17,815 | 13,619 | 16,664 |
| `tg64` | 36.7 | 32.1 | 249 | 163.6 | 252 |
| `pg512,64` | 263 | 162.1 | 1,983 | 1,354 | 1,985 |
| `serve128,64` | 104.5 | 79.2 | 708 | 427 | 668 |
| `serve128,64@b4` | 301 | 206 | 2,542 | 1,720 | 2,556 |
| `serve128,64@b8` | 481 | 266 | 4,499 | 2,297 | 4,441 |
| `ttft128` | 9.7 | 2.4 | 104.2 | 33.7 | 98.2 |
| `ttft128@b4` | 2.4 | 0.7 | 36.0 | 25.5 | 35.0 |
| `ttft128@b8` | 1.2 | 0.3 | 18.5 | 12.5 | 18.0 |

llama.cpp on the CPU: 8 threads for prompts, 6 for generation, flash attention on.

## Llama-3.2-1B F16

| | dreX `cpu` | llama.cpp CPU | dreX `gpu` | llama.cpp CUDA | dreX `all` |
|---|---:|---:|---:|---:|---:|
| `pp128` | 305 | 312 | 12,870 | 9,862 | 12,819 |
| `pp512` | 338 | 320 | 16,039 | 14,153 | 15,376 |
| `pp2048` | 322 | 272 | 15,428 | 10,537 | 14,904 |
| `tg64` | 15.8 | 13.8 | 129.0 | 122.9 | 126.3 |
| `pg512,64` | 103.2 | 85.7 | 1,087 | 1,036 | 1,073 |
| `serve128,64` | 38.8 | 37.0 | 377 | 288 | 376 |
| `serve128,64@b4` | 114.4 | 111.2 | 1,423 | 1,157 | 1,419 |
| `serve128,64@b8` | 188.5 | 176.8 | 2,621 | 2,264 | 2,598 |
| `ttft128` | 1.7 | 1.9 | 72.9 | 12.6 | 86.8 |
| `ttft128@b4` | 0.7 | 0.6 | 25.5 | 26.2 | 29.2 |
| `ttft128@b8` | 0.3 | 0.3 | 15.4 | 14.4 | 16.6 |

llama.cpp on the CPU: 24 threads for prompts, 6 for generation, flash attention on.

## Limits

- One laptop. Its cooling matters: after about ten seconds of full load the CPU loses a fifth of its speed, for every engine alike.
- The ties are mostly Llama F16, where memory speed limits both engines, and Gemma prompts of 512 tokens on the GPU.
- Vulkan is not part of the report above, see the next section.

## Vulkan, later the same day

The same laptop without CUDA, with the Vulkan engine after its rewrite for matrix units. Means of three rounds in turns with llama.cpp b13333, Vulkan
build, whose first pass (it compiles its shaders) is not counted. These numbers come from separate scripts, so they are not in `win_matrix.json`.

**Prompts**, tokens per second (`llama-bench -fa 1`):

| Tokens | Gemma dreX | llama.cpp | | Llama dreX | llama.cpp | | Qwen dreX | llama.cpp | |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 9,544 | 9,299 | +3% | 7,933 | 8,154 | -3% | 15,674 | 13,531 | +16% |
| 512 | 15,227 | 12,506 | +22% | 12,114 | 11,758 | +3% | 25,801 | 21,016 | +23% |
| 1024 | 16,297 | 11,751 | +39% | 13,192 | 11,573 | +14% | 28,769 | 19,321 | +49% |
| 2048 | 15,241 | 11,180 | +36% | 12,095 | 10,491 | +15% | 25,362 | 18,711 | +36% |

**Serving**, total tokens per second (prompts of 128, 64 tokens each, `llama-batched-bench -fa on`):

| Clients | Gemma dreX | llama.cpp | | Llama dreX | llama.cpp | | Qwen dreX | llama.cpp | |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 519 | 506 | +3% | 348 | 336 | +4% | 1,179 | 1,009 | +17% |
| 4 | 1,946 | 1,218 | +60% | 1,301 | 1,115 | +17% | 4,031 | 2,217 | +82% |
| 8 | 3,518 | 2,574 | +37% | 2,473 | 2,143 | +15% | 6,282 | 4,077 | +54% |
| 16 | 4,952 | 3,840 | +29% | 4,374 | 3,558 | +23% | 9,424 | 6,669 | +41% |

Lost: Llama F16 with prompts of 128 tokens. Repeated measurements of that case, and of Gemma at the same length, varied between -7% and +3%. In
an earlier set of rounds for Gemma one round with 8 and 16 clients ran at a third of the speed; ten runs after that did not repeat it.
