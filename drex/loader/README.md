# drex/loader: model files, tokenizers and images

**Pipeline role:** load time. Maps checkpoint files into memory without copying, parses their metadata into a
`ModelConfig`, and provides the tokenizer.

| File | Contents |
|---|---|
| `gguf.hpp` | `GgufArchive`: GGUF v2/v3 header, metadata, tensor descriptors, ggml block types |
| `safetensors.hpp` | `SafetensorsArchive`: HF safetensors headers (single and sharded) |
| `image_io.hpp` | image read/write for the vision and image-generation pipelines |
| [`tokenizer/`](tokenizer/README.md) | byte-level BPE and SentencePiece tokenizer, pre-tokenizer, Unicode tables |

**Inputs:** `.gguf` files or HF directories (`config.json` + `*.safetensors`). **Outputs:** tensor views into the
mapping, metadata, token ids. **Depends on:** common (`MmapFile`, JSON, `WeightFormat`). **Used by:** models,
kernels/cpu (GGUF block layouts), execution.

**Extend:** a new ggml type goes into `GgmlType` and the block size tables in `gguf.hpp` (see
[docs/extending/add-weight-format.md](../../docs/extending/add-weight-format.md)). **Tests:**
[`tests/loader/`](../../tests/loader/) (tokenizer against llama.cpp reference vocabularies, pre-tokenizer fuzzing,
chat templates, streaming UTF-8); loaders are covered end to end by `tests/models/`.

## Zero-Copy Loaders (`drex/loader/`)

- **`mmap_file.hpp` (`MmapFile`):** Maps `.gguf` and `.safetensors` files directly into virtual memory (`mmap` on POSIX, `CreateFileMapping` + `MapViewOfFile` on Windows) with optional `prefetch_mmap` (`madvise(MADV_WILLNEED)`).
- **`gguf.hpp` (`GgufArchive`):** Parses GGUF v2/v3 headers, metadata key-value pairs (tokenizer vocab, merges, model type, BOS/EOS, RoPE parameters), and tensor descriptors.
- **`safetensors.hpp` (`SafetensorsArchive`) & `json_lite.hpp`:** Parses HuggingFace `.safetensors` JSON headers and `config.json` (configs saved by transformers 4.x with `rope_scaling` and by 5.x with `rope_parameters` both load, and give identical RoPE tables).
- **`bpe_tokenizer.hpp` (`BpeTokenizer`):** Shared Byte-Level BPE (Qwen 2–3.8, Llama 3–4, DeepSeek, Phi-4) + SentencePiece (`▁` + `<0xXX>`) (Gemma 1–3, Mistral, Phi-3) tokenizer with multi-family stop tokens (`<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`, `</s>`) and `StreamDecoder` UTF-8 buffering.

---
