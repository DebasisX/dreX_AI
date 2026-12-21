#!/usr/bin/env bash
# Fetch llama.cpp's reference tokenizer vocabularies (+ expected token ids) used by drex_test_loader.
# Files are MIT-licensed test data from https://github.com/ggml-org/llama.cpp/tree/master/models
set -euo pipefail
DEST="${1:-$(cd "$(dirname "$0")/../../.." && pwd)/tests/fixtures/tokenizer/vocab}"
REF="${LLAMA_CPP_REF:-master}"
BASE="https://raw.githubusercontent.com/ggml-org/llama.cpp/${REF}/models"
mkdir -p "$DEST"
for v in llama-bpe llama-spm phi-3 qwen2 qwen35 deepseek-llm gpt-2; do
  for ext in "" .inp .out; do
    f="ggml-vocab-${v}.gguf${ext}"
    [ -s "$DEST/$f" ] && continue
    echo "fetching $f"
    curl -fsSL --retry 3 -o "$DEST/$f.part" "$BASE/$f" && mv "$DEST/$f.part" "$DEST/$f"
  done
done
echo "vocabularies in $DEST"
