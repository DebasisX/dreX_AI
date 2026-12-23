# drex/kernels/cpu/tile: tile kernels for many rows

Prompts and large batches multiply hundreds of activation rows by the same weights. These kernels keep a
large output tile in registers, so the machine is limited by its multipliers instead of by memory.

| File | Contents |
|---|---|
| `tile_kernel.hpp` | `TileKernel` (tile shape, K pass length, functions), kernel selection, AMX tile state |
| `tile_registry.cpp` | the kernels this CPU can run, best first (CPUID and OS support, at run time) |
| `tile_amx.cpp` | `amx_bf16_32x32`: four AMX output tiles, 32 rows x 32 outputs |
| `tile_avx512.cpp` | `avx512_f32_14x32`: AVX-512 FMA, 14 rows x 32 outputs |
| `tile_avx2.cpp` | placeholder: no AVX2 tile kernel yet, those CPUs keep the row kernels |
| `decode_avx512.inc` | vector decoders for the weight formats, compiled into both x86 files |
| `tile_attention.hpp` | prompt attention as two matrix products, for contiguous, paged and quantized KV |
| `tile_scratch.hpp` | per-thread scratch memory |
| `tile_linear.hpp` | the driver: linear, fused QKV and fused gate/up over blocks of rows and outputs |

**How it works.** Activations are packed once. Weights already stored in the kernel's panel layout
(`BF16_VNNI2`, 16 wide) are used in place. Any other format is decoded 32 outputs at a time into a small panel in the
cache, used for a whole block of rows, and dropped. The cost of decoding is shared by all rows, so Q4_K runs
nearly as fast as BF16.

**Attention.** With 16 or more queries, keys and values are packed once per KV head and every query block multiplies them.
The result has the same bits for any number of queries or threads and for contiguous or paged KV.

**When they run.** `min_rows()` in `tile_linear.hpp`. Below it, the row kernels in `quant_weights.hpp` and
`pack_b.hpp` run. `DREX_TILE_KERNEL=off` or a kernel name overrides the choice.

**Numerics.** K is split at fixed boundaries, so a result does not depend on batch size or thread count within
one kernel. Tile and row kernels round differently: a decode batch of 32 or more sequences can differ in the last
bits from a single sequence. For quantized weights the difference is larger, because the row kernels also quantize
activations to 8 bits and the tile kernels do not.

**AMX state.** A thread that leaves AMX tiles loaded slows the AMX work of every other thread (2.7x measured on a
4-core Xeon). `AmxRelease` releases them at the end of each parallel range.

**Adding a kernel.** One source file per instruction set, with the target set by a pragma in that file and
no inline function shared with other files (the linker keeps only one copy, possibly the wrong one). Return a
`TileKernel` from a factory, list it in `tile_registry.cpp`, and show with `drex_kbench` that it beats the row
kernels before setting its `min_rows()`.

**Depends on:** `drex/common`, the weight formats in `quant_weights.hpp`. **Used by:** the linear
operators in `quant_weights.hpp`. **Tests:** [`test_tile.cpp`](../../../../tests/kernels/cpu/test_tile.cpp).
