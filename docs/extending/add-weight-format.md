# Add a weight or quantization format

Already built in: GGUF `Q2_K`–`Q8_0`, `Q4_1`, `Q5_1`, `IQ1_S`–`IQ4_XS`, `F16`, `BF16`, `F32`; safetensors
`BF16`, `F16`, `F32`, `FP8_E4M3`, `INT8_SCALED`, AWQ, GPTQ, MXFP4; on-load `BF16_VNNI2`, `Q8_VNNI4`,
`Q4_VNNI4` and Pack-B. Full matrix: [reference/models-formats-hardware.md](../reference/models-formats-hardware.md).

1. **Enum and size:** add the value to `WeightFormat` and its name in `parse_weight_format`
   (`drex/common/weight_format.hpp`), and its bytes per row in `QuantLinearWeight::row_bytes()`
   (`drex/kernels/cpu/quant_weights.hpp`).
2. **Loader:** for a GGUF type, add it to `GgmlType`, `ggml_block_elements` and `ggml_block_bytes` in
   `drex/loader/gguf.hpp`; map it in `QuantLinearWeight::from_gguf` (`drex/kernels/cpu/quant_weights.hpp`).
   For safetensors, map the dtype and any scale/zero tensors in `drex/loader/safetensors.hpp` and the decoder's
   weight lookup.
3. **Reference dequantizer:** add it to `dequantize_row_impl` (which backs both `dequantize_row_to_bf16` and
   `dequantize_row_to_f32`) and the scalar branch of `dot_f32_quant_row`.
4. **Fast kernels:** per-ISA dot kernels (`dot4_*`, `dot1_*`), wired into `compute_quant_m_by_4_f32`,
   `compute_quant_rows_bf16`, `linear_argmax_quant` and the `fused_*` ops. Search for `GGUF_Q4_0` to find
   every `switch` that must handle the new value.
5. **Accelerators:** add it to each backend that should run it natively; the others fall back to the CPU or
   to on-load conversion.
6. **Tests:** reference vectors in `python/tests/fixtures/gen_kernel_vectors.py` (dequantized by gguf-py)
   and cases in `tests/kernels/cpu/test_kernels.cpp`, including batch invariance for M ∈ {1..17}. For GGUF
   end-to-end, add the format to the exports in `python/models/build_reference_models.py`.
7. **Android:** add it to `isEngineSupportedQuant` in `HuggingFaceClient.kt` if the app should offer it.
