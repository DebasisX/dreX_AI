# python: SDK, model tools, tests and benchmarks

Everything Python in the repository, as one importable package tree (run from the repository root:
`python -m python.benchmarks ...`, `from python.drex import DrexRuntime`).

| Folder | Role in the pipeline |
|---|---|
| [`drex/`](drex/README.md) | the SDK: `ctypes` binding of the C ABI (the execution stage's public interface) |
| [`models/`](models/README.md) | model preparation and validation: synthetic checkpoints, HF reference fixtures, GGUF export and quantization, end-to-end validation against HuggingFace |
| [`tests/`](tests/README.md) | Python-side tests (shared library, server, CUDA cache), fixture generators and the device-profile runner |
| [`benchmarks/`](benchmarks/README.md) | the benchmark harness and the LaTeX/PDF report generator |

Dependencies: the SDK needs only the standard library and a built shared library. The fixture generators and
`models/validate.py` need `torch`, `transformers`, `gguf`, `safetensors`, `tokenizers`, `regex`, `numpy`
(`pip install torch transformers gguf safetensors tokenizers regex numpy`).
