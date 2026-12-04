"""Compare the stack configurations while they are measured in the same window.

The grid measures one row at a time, so a slow period on the shared host lands on
a whole row and the rows stop being comparable. Here the base cell is measured
round by round across every configuration, which puts each of them under the same
host conditions.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .config import PROMPT_DIR, RAW_DIR, ROWS, SHORT_PROMPT, WARMUP_PROMPT, row_by_name
from .engines import process_tree
from .load import ForeignLoad, foreign_share
from .run import build_engine, read_prompt, run_concurrently

WARMUP_TOKENS = 32
N_PREDICT = 128
MAX_FOREIGN = 20.0
QUIET_TIMEOUT_S = 300.0


def measure_once(row, round_index: int, out_dir: Path) -> dict:
    """Measure one base request on one configuration."""
    log_path = out_dir / "logs" / f"{row.name}__cross.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    engine = build_engine(row, log_path)
    with engine:
        version = engine.version()
        warmup = read_prompt(WARMUP_PROMPT)
        with ForeignLoad(engine.pid, process_tree(engine.pid)) as load:
            engine.complete(warmup, WARMUP_TOKENS, False, nonce="warmup")
            load.take()
            while True:
                share = foreign_share(process_tree(engine.pid), window_s=2.0)
                if share <= MAX_FOREIGN:
                    break
                print(f"    ждём тихого окна: чужая нагрузка {share:.1f}%", flush=True)
            load.set_pids(process_tree(engine.pid))
            load.take()
            batch = run_concurrently(
                engine, read_prompt(SHORT_PROMPT), N_PREDICT, False, 1,
                nonce=f"cross-{round_index}",
            )
            foreign = load.take()
            if foreign["mean"] > MAX_FOREIGN:
                print(f"    окно загрязнено: чужая нагрузка {foreign['mean']:.1f}%, "
                      f"круг помечен", flush=True)
    return {
        "row": row.name,
        "row_title": row.title,
        "engine": row.engine,
        "engine_version": version,
        "model": row.model,
        "server_args": list(row.server_args),
        "cell": "cross",
        "round": round_index,
        "requests": [asdict(sample) for sample in batch],
        "foreign_load": foreign,
    }


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--warmup", type=int, default=1,
                        help="discarded rounds that absorb the cold first pass")
    parser.add_argument("--out", default=str(RAW_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(ROWS)
    collected: dict[str, list[dict]] = {row.name: [] for row in rows}

    for index in range(args.warmup):
        for row in rows:
            print(f"[{datetime.now():%H:%M:%S}] прогрев {index + 1} / {row.name}",
                  flush=True)
            measure_once(row, -1 - index, out_dir)

    for round_index in range(args.rounds):
        order = rows if round_index % 2 == 0 else list(reversed(rows))
        for row in order:
            print(f"[{datetime.now():%H:%M:%S}] круг {round_index + 1} / {row.name}", flush=True)
            collected[row.name].append(measure_once(row, round_index, out_dir))

    for row in rows:
        entries = collected[row.name]
        requests = [sample for entry in entries for sample in entry["requests"]]
        payload = {
            "row": row.name,
            "row_title": row.title,
            "engine": row.engine,
            "engine_version": entries[0]["engine_version"],
            "model": row.model,
            "server_args": entries[0]["server_args"],
            "cell": "cross",
            "concurrency": 1,
            "n_predict": N_PREDICT,
            "prompt_tokens": max(sample["prompt_tokens"] for sample in requests),
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "reps": len(entries),
            "rss": {"after_kb": {}},
            "samples": [
                {"rep": entry["round"], "requests": entry["requests"],
                 "foreign_load": entry["foreign_load"]}
                for entry in entries
            ],
        }
        path = out_dir / f"{row.name}__cross.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1))

    print(f"\n{'ряд':18s} {'TTFT мед.':>10s} {'полная мед.':>12s} {'декод ток/с':>12s}")
    for row in rows:
        samples = [s for entry in collected[row.name] for s in entry["requests"]]
        ttft = statistics.median(s["ttft_s"] for s in samples)
        total = statistics.median(s["total_s"] for s in samples)
        decode = statistics.median(
            (s["output_tokens"] - 1) / (s["total_s"] - s["ttft_s"]) for s in samples
        )
        print(f"{row.name:18s} {ttft:10.2f} {total:12.2f} {decode:12.1f}")


if __name__ == "__main__":
    main()
