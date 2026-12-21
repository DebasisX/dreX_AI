# scripts/codegen: generated sources

Part of [scripts/](../README.md). These write source files that are committed; run one again only when its
input changes, then commit the output.

| Script | Writes | From |
|---|---|---|
| `compile_vulkan_shaders.py` | `drex/kernels/gpu/vulkan/vulkan_spirv.hpp` | GLSL in `drex/kernels/gpu/vulkan/shaders/` (needs `glslangValidator` or `glslc`) |
| `gen_iq_grids.py` | `drex/kernels/cpu/iq_grids_ext.hpp` | the IQ quantization grids (llama.cpp reference tables) |
| `gen_unicode_tables.py` | `drex/loader/tokenizer/unicode_tables.hpp` | Unicode category data for the pre-tokenizer |

Each generated file names its generator in its first lines.
