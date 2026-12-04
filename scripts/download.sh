#!/bin/bash
# Fetch the models and the engine binaries into ./models and ./engine.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p models engine
LLAMA_BUILD=b12720
LLAMA_ASSET="llama-${LLAMA_BUILD}-bin-ubuntu-x64.tar.gz"
OLLAMA_VERSION=v0.40.18
TAG=q4_k_m

fetch() {
  local url="$1" dest="$2"
  if [ -s "$dest" ]; then
    echo "skip $(basename "$dest")"
    return
  fi
  echo "fetch $(basename "$dest")"
  curl -sSL --retry 5 --retry-delay 3 -C - -o "$dest" "$url"
}

fetch "https://github.com/ggml-org/llama.cpp/releases/download/b${LLAMA_BUILD}/${LLAMA_ASSET}" engine/llama.tar.gz
if [ ! -d engine/llama-${LLAMA_BUILD} ]; then
  tar xzf engine/llama.tar.gz -C engine/
fi

fetch "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf" models/Qwen3.5-2B-Q4_K_M.gguf
fetch "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q8_0.gguf" models/Qwen3.5-2B-Q8_0.gguf

fetch "https://github.com/ollama/ollama/releases/download/${OLLAMA_VERSION}/ollama-linux-amd64.tar.zst" engine/ollama.tar.zst
if [ ! -d engine/ollama ]; then
  command -v zstd >/dev/null || {
    echo "ollama archive needs zstd; install it or ship the binary next to the archive" >&2
    exit 1
  }
  mkdir -p engine/ollama
  tar --zstd -xf engine/ollama.tar.zst -C engine/ollama
fi

echo "ready"
