# drex/kernels/cpu/tile: tile kernels for many rows

Prompts and large batches multiply hundreds of activation rows by the same weights. These kernels keep a
large output tile in registers, so the machine is limited by its multipliers instead of by memory.

| File | Contents |
|---|---|
| `tile_kernel.hpp` | `TileKernel` (tile shape, K pass length, functions), kernel selection, AMX tile state |
| `tile_registry.cpp` | the kernels this CPU can run, best first (CPUID and OS support, at run time) |
| `tile_amx.cpp` | `amx_bf16_32x32`: four AMX output tiles, 32 rows x 32 outputs |
| `tile_avx512.cpp` | `avx512_f32_14x32`: AVX-512 FMA, 14 rows x 32 outputs |
| `tile_avx2.cpp` | `avx2_f32_6x32`: AVX2 FMA, 6 rows x 16 outputs, twice per panel pair |
| `tile_avxvnni.cpp` | `avxvnni_int8_6x16`: AVX-VNNI integers for 8-bit to 4-bit weights |
| `tile_int8_avx2.cpp` | `avx2_int4_6x16`: the same for 4-bit weights on CPUs without VNNI |
| `tile_avx512vnni.cpp` | `avx512_vnni_int8_12x16`: AVX-512 VNNI integers for quantized weights, and the 16-wide compact kernels |
| `compact_panels.hpp`, `compact_panels.cpp` | packed layout for Q8_0, Q4_0 and the K-quants: description, packing, kernel choice |
| `compact_avx2.inc` | 8-wide compact kernels, compiled into `tile_avxvnni.cpp` and (4-bit only) `tile_int8_avx2.cpp` |
| `int8_panels.inc` | the integer kernel and its on-the-fly panels, compiled into both files above |
| `blocks_avx2.inc` | AVX2 readers for the quantized formats, shared by the float and integer files |
| `decode_avx512.inc` | vector decoders for the weight formats, compiled into `tile_amx.cpp` and `tile_avx512.cpp` |
| `tile_attention.hpp` | attention: two matrix products for prompts, `attention_rows` for a few queries; contiguous, paged and quantized KV |
| `attention_rows.inc` | the kernels of `attention_rows`, compiled for AVX-512 (`decode_avx512.inc`) and AVX2 (`tile_avx2.cpp`) |
| `tile_scratch.hpp` | per-thread scratch memory |
| `tile_linear.hpp` | the driver: linear, fused QKV and fused gate/up over blocks of rows and outputs |

**How it works.** Activations are packed once. Weights already stored in the kernel's panel layout
(`BF16_VNNI2`, 16 wide) are used in place. Any other format is decoded 32 outputs at a time into a small panel in the
cache, used for a whole block of rows, and dropped. The cost of decoding is shared by all rows, so Q4_K runs
nearly as fast as BF16.

**Order of the loops.** A prompt is cut into pieces of about 256 rows that fill half of the second-level cache. Within a piece the
threads share out *all* the weights, so each of them loads the piece once. Handing out ranges of weights first made every thread
load it again for every range, and the shared cache became the limit. Layers too wide for that (the last one of the
feed-forward block) are cut along their columns too; the sums of a piece then wait in memory between the cuts. Neither changes the
order of additions. Working buffers of this size use 2 MB pages.

**Units of work.** Threads share out groups of 16 or 32 outputs. A layer with few outputs has few groups, and a slow core that takes the
last one keeps all others waiting. There the rows of a group are cut too, down to 24, so that every thread has about 32 units; a thread
still works through whole groups as far as its range goes. On 8 fast and 8 slow cores: +28% for 896 outputs x 4864 columns.

**Interleaved activations.** For many rows the integer panel kernels read strips of rows side by side: 12 (Q8_0 and Q4_0) or 8 (K-quants) on AVX-512, 6 on AVX2
(`ActStrip`) instead of separate rows, with the same bits: 8-16% faster on AVX-512 VNNI, 2-6% on AVX-VNNI.

**Tried and not used.** On AVX2: fetching the weights of the next group during the multiplication, and packing the activations of
each column section on its own. No gain once the decoders prefetch the right addresses (`PanelSource::ahead`). AMX-INT8 on the packed weights: a scale for every 32 columns leaves the tiles half empty and needs a float
update per tile, 230 against 900 GMAC/s per core for BF16. Prefetching, longer K passes and other load orders in the BF16 tile loop: no
gain; it runs at 82% of its speed with everything in the first-level cache.

**Integer weights on AVX2.** Integer instructions do far more work per cycle than AVX2 floats. The kernels `avx2_avx_vnni`
and `avx2_int4` therefore keep quantized weights as bytes: 16 rows at a time are decoded into byte panels, activations are
quantized to 8 bits, and each block of 32 values (16 for Q6_K) is summed in integers. This beats both the float kernel and
weights packed beforehand as `Q4_VNNI4`, so prompts use the original weights and need no second copy. The same kernel runs
8-wide `Q8_VNNI4` / `Q4_VNNI4` weights (`eval_int8_panels` in `pack_b.hpp`) for any number of rows.

Integer totals become floats without a conversion instruction: the bits of 1.5 * 2^23 are added as an integer and subtracted as a float
(`to_float`). Both steps are exact, and they use a port that the multiplications leave free: 9% faster, same bits.

**Compact panels.** `Q8_0_PANELS`, `Q4_0_PANELS`, `Q4_K_PANELS`, `Q5_K_PANELS` and `Q6_K_PANELS` hold the bits of the file for 16
rows (AVX-512) or 8 rows (AVX2) in one stream: the same size for Q8_0 and Q4_0, about 3% more for Q4_K and Q5_K, whose 6-bit
scales become bytes. The same kernels run one row and any batch with identical bits, so they also serve 2 to 31 rows (short
prompts, decode batches, speculative checks), where the row kernels gain nothing from extra rows: 3 to 5 times faster for Q8_0
and Q4_0 at 4 to 16 rows. The prompt kernels read the layout too; AMX overtakes the integer kernels at about 32 rows.
`PreparedWeights` (`drex/execution`) packs while the model loads and keeps the file layout only where it is clearly faster.
For one token the AVX-512 kernel reads two panels in turn, the AVX2 kernel one. Both prefetch 2 KB ahead: further ahead, or a
whole K-quant block at once, was slower.

With more than 12 rows the AVX2 kernels put the weight bits together once per cache pass instead of once per 6 rows, which
matters most for Q6_K.

To measure what a smaller CPU would do, `DREX_TILE_KERNEL=avx2_avx_vnni` (or `avx2_...`) limits these kernels as well.

**Attention.** With 16 or more queries, keys and values are packed once per KV head and every query block multiplies them.
The result has the same bits for any number of queries or threads and for contiguous or paged KV.

**Attention for a few queries.** Single tokens, prompts under 16 tokens and decode batches use `attention_rows`: all heads that
share a KV head read its keys once, then its values once. bf16 is split into even and odd values, which takes one shift and one
mask instead of a widening shuffle; queries, keys, values and sums all use that order. A head with keys of its own computes
straight from the cache. Tokens are added in order and every query on its own, so the bits do not depend on the batch, the
threads or the KV store. Fetching the next tile during the computation was tried and gave nothing on average.

**When they run.** `min_rows()` in `tile_linear.hpp`; from fewer rows (`min_prompt_rows()`, 6 for most formats) while the model
computes only prompts and says so with `PromptScope`. Speculative checks do not: they need the bits of single tokens. Below it, the row kernels in `quant_weights.hpp` and
`pack_b.hpp` run. `DREX_TILE_KERNEL=off` or a kernel name overrides the choice
(`amx_bf16_32x32`, `avx512_vnni`, `avx512_f32_14x32`, `avx2_avx_vnni`, `avx2_int4`, `avx2_f32_6x32`).

**Numerics.** K is split at fixed boundaries, so a result does not depend on batch size or thread count within
one kernel. Tile and row kernels round differently: a decode batch of 32 or more sequences can differ in the last
bits from a single sequence. For quantized weights the difference is larger, because the row kernels also quantize
activations to 8 bits and the float and AMX tile kernels do not.

**AMX state.** A thread that leaves AMX tiles loaded slows the AMX work of every other thread (2.7x measured on a
4-core Xeon). `AmxRelease` releases them at the end of each parallel range.

**Adding a kernel.** One source file per instruction set, with the target set by a pragma in that file and
no inline function shared with other files (the linker keeps only one copy, possibly the wrong one). Do not put
intrinsics in a lambda inside a template: gcc compiles it without the target. Return a
`TileKernel` from a factory, list it in `tile_registry.cpp`, and show with `drex_kbench` that it beats the row
kernels before setting its `min_rows()`.

**Depends on:** `drex/common`, the weight formats in `quant_weights.hpp`. **Used by:** the linear
operators in `quant_weights.hpp`. **Tests:** [`test_tile.cpp`](../../../../tests/kernels/cpu/test_tile.cpp).
