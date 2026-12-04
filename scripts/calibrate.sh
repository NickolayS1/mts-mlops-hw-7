#!/bin/bash
# Reference throughput of the model outside the HTTP stack.
# Run before and after the grid so the conditions of the session are documented.
set -uo pipefail
cd "$(dirname "$0")/.."
LABEL=${1:-run}
mkdir -p results
OUT="results/calibration_${LABEL}.txt"
./engine/llama-b12720/llama-bench -m models/Qwen3.5-2B-Q4_K_M.gguf -t 8 -p 64 -n 32 > "$OUT" 2>&1
wait
grep -E 'pp64 |tg32 ' "$OUT" | sed 's/|/ /g' | awk '{print $1, $2, $(NF-1), $NF}'
