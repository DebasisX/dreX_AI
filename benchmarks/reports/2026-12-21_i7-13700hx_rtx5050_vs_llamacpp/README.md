# i7-13700HX + RTX 5050 Laptop GPU vs llama.cpp (2026-12-21)

dreX at commit `6da167a` (dynamic CUDA IMMA, native FP16, FA2, streaming GEMV, exact screened LM head; the
engine code is unchanged in v5.0.0) against llama.cpp's CUDA and Vulkan builds on the same laptop.
Raw data: [`results.json`](results.json).

**Protocol.** `--hw all`, `--tune auto`, batch size 1; prompts 128–8192, 128 generated tokens; 2 untimed
warm-ups, 3 timed runs and a 3 s cooldown per test. Each dreX number is compared with the faster of
llama.cpp CUDA and llama.cpp Vulkan for that workload. Every model ran fully GPU-resident (all layers + LM
head, CUDA Graph).

**Result: dreX ahead on 45 of 45 workloads by mean throughput, 1.02–1.65×.**

| Model | Wins | dreX / best llama.cpp | `logits_cosine_128` |
|---|---:|---|---:|
| Qwen2.5-0.5B-Instruct Q4_0 | 15/15 | 1.17× (`pg512,128`) – 1.65× (`pp8192`) | 0.9989 |
| Gemma-3-1B-IT Q8_0 | 15/15 | 1.09× (`pp2048`) – 1.43× (`pg2048,128`) | 0.9984 |
| Llama-3.2-1B-Instruct F16 | 15/15 | 1.02× (`tg128`) – 1.31× (`pp4096`) | 0.9997 |

Close results: Llama F16 decode-heavy workloads (`tg128` 1.02×, `pg*,128` 1.03–1.07×) are narrow, and
on Llama `pp1024` (1.03×) the slowest dreX run (14,528 tok/s) is below llama.cpp's mean (14,989 tok/s).
The file stores llama.cpp's mean only, so those wins are by mean, not by every run.

| tok/s (mean) | Qwen2.5-0.5B Q4_0 dreX | llama.cpp | Gemma-3-1B Q8_0 dreX | llama.cpp | Llama-3.2-1B F16 dreX | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| `pp128` | 26,943 | 18,615 | 13,099 | 10,292 | 12,234 | 10,116 |
| `pp512` | 36,961 | 25,683 | 17,469 | 15,635 | 17,075 | 14,377 |
| `pp2048` | 33,942 | 23,922 | 17,304 | 15,848 | 15,695 | 14,477 |
| `pp8192` | 24,979 | 15,114 | 17,413 | 12,648 | 11,975 | 9,832 |
| `tg128` | 728.0 | 451.6 | 242.4 | 178.5 (Vulkan) | 125.5 | 123.6 |
| `pg512,128` | 2,340.8 | 1,993.6 | 1,136.0 | 803.6 (Vulkan) | 586.4 | 563.1 |
| `pg8192,128` | 14,194.7 | 9,162.4 | 7,048.9 | 5,363.0 | 4,391.5 | 4,128.7 |

All 15 workloads per model, with every sample, are in `results.json` (`models.<model>.comparison` and
`.metrics`). This run supersedes the earlier route-selection sweep in
[`../rtx5050_profile_guided/`](../rtx5050_profile_guided/README.md), which predates these CUDA kernels.
