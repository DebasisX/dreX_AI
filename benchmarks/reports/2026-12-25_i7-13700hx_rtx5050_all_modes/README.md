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

The same laptop without CUDA, with the Vulkan engine after its rewrite for matrix units. Total tokens per second (prompts of 128, 64 tokens
each), means of three rounds in turns with `llama-batched-bench` of llama.cpp b13333, Vulkan build; its first pass, which compiles its shaders, is not
counted. These numbers come from a separate script, so they are not in `win_matrix.json`.

| Clients | Qwen dreX | llama.cpp | | Gemma dreX | llama.cpp | | Llama dreX | llama.cpp | |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,069 | 1,000 | +7% | 492 | 475 | +4% | 346 | 340 | +2% |
| 2 | 1,904 | 1,573 | +21% | 942 | 855 | +10% | 655 | 631 | +4% |
| 4 | 3,448 | 2,126 | +62% | 1,757 | 1,192 | +47% | 1,193 | 1,106 | +8% |
| 8 | 5,681 | 4,357 | +30% | 2,805 | 2,523 | +11% | 2,114 | 2,168 | -2% |
| 16 | 7,702 | 6,748 | +14% | 3,806 | 3,860 | -1% | 3,387 | 3,554 | -5% |

Lost: Llama F16 with 16 clients. The first token also comes later than with llama.cpp for Gemma and Llama (223 against about 160 ms with 16
clients), because prompts of these two models still run 20 to 25% slower.
