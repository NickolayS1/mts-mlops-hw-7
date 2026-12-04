#!/bin/bash
# Run the whole grid and rebuild every report artifact.
# A row is measured in block order: one repetition across every cell, then the
# next repetition. A burst of load from another tenant then lands on all cells of
# the row instead of on one of them, and the cells stay comparable.
set -uo pipefail
cd "$(dirname "$0")/.."

REPS=${REPS:-5}
ROWS=${ROWS:-"llama-q4km llama-q4km-kv8 ollama-q4km llama-q8km"}
GRID="base long_in long_out conc_2 conc_3"

mkdir -p results/raw/logs

complete() {
  local file="results/raw/$1__$2.json"
  [ -s "$file" ] || return 1
  python3 - "$file" "$REPS" <<'PY'
import json, sys
record = json.load(open(sys.argv[1]))
sys.exit(0 if record.get("reps", 0) >= int(sys.argv[2]) else 1)
PY
}

for row in $ROWS; do
  missing=""
  for cell in $GRID; do
    complete "$row" "$cell" || missing="${missing:+$missing,}$cell"
  done
  if [ -n "$missing" ]; then
    echo "[$(date +%H:%M:%S)] interleaved $row: $missing"
    python3 -m bench.run --row "$row" --cells "$missing" --reps "$REPS" --interleave
  else
    echo "[$(date +%H:%M:%S)] skip grid $row"
  fi
  for cell in long_in_cached base_control; do
    if complete "$row" "$cell"; then
      echo "[$(date +%H:%M:%S)] skip $row / $cell"
      continue
    fi
    echo "[$(date +%H:%M:%S)] run  $row / $cell"
    python3 -m bench.run --row "$row" --cells "$cell" --reps "$REPS"
  done
done

for row in $ROWS; do
  if [ -s "results/raw/${row}__memory.json" ]; then
    echo "[$(date +%H:%M:%S)] skip memory $row"
    continue
  fi
  echo "[$(date +%H:%M:%S)] memory $row"
  python3 -m bench.memory --row "$row"
done

python3 -m bench.cross --rounds "${CROSS_ROUNDS:-11}"
python3 -m bench.env
python3 -m bench.table
python3 -m bench.facts > results/facts.txt
python3 -m bench.verify
