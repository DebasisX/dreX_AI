# tests/kernels/cpu

Tests for [`drex/kernels/cpu`](../../../drex/kernels/cpu/README.md). Binary `drex_test_kernels_cpu` (labels
`kernels`, `core`).

* `test_kernels.cpp`: 22 GGUF formats against reference vectors (`python/tests/fixtures/gen_kernel_vectors.py`;
  skipped without the fixture), fused ops, LM-head argmax, on-load conversion and packing, RoPE against
  transformers 4.x/5.x, RMSNorm, FlashGQA, sampling, every probe-selectable kernel variant against FP64, and
  bitwise batch invariance for M ∈ {1, 2, 3, 4, 5, 8, 17}.
* `test_cpu_ops.cpp`: microkernel/GEMV vs FP64, fused SwiGLU and residual-norm, flash-GQA, quantized kernels
  (K-quants, IQ, AWQ/GPTQ/MXFP4), VNNI-2/4 packing, ISA parsing.
* `test_tile.cpp`: every tile kernel this CPU supports against FP64 for 15 weight formats and awkward shapes, results
  independent of batch size and thread count, fused QKV / gate-up against the separate operators, prompt attention
  against FP64 with contiguous, paged and int8 KV, and 8-wide integer panels against FP64 and single rows.

Run: `build/tests/kernels/cpu/drex_test_kernels_cpu --filter <name>`.
