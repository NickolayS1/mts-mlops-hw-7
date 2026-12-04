"""Measure process memory at short and long context on a single server process.

Run separately from the latency grid: the comparison only makes sense when both
readings come from the same process, because loading the weights dominates RSS.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import (
    CTX_TOTAL,
    LONG_PROMPT,
    MODELS,
    PROMPT_DIR,
    RAW_DIR,
    SHORT_PROMPT,
    SLOTS,
    WARMUP_PROMPT,
    row_by_name,
)
from .engines import read_rss_kb
from .run import build_engine

WARMUP_TOKENS = 32


def snapshot(engine) -> dict[str, int]:
    """Read the memory counters of the serving stack."""
    return read_rss_kb(engine.pid)


def delta_mb(after: dict[str, int], before: dict[str, int]) -> float:
    """Return the RSS change between two snapshots in mebibytes."""
    return (after["VmRSS"] - before["VmRSS"]) / 1024


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", required=True)
    parser.add_argument("--out", default=str(RAW_DIR))
    args = parser.parse_args()

    row = row_by_name(args.row)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "logs" / f"{row.name}__memory.log"
    log_path.parent.mkdir(exist_ok=True)

    short = (PROMPT_DIR / SHORT_PROMPT).read_text()
    long = (PROMPT_DIR / LONG_PROMPT).read_text()
    warmup = (PROMPT_DIR / WARMUP_PROMPT).read_text()

    engine = build_engine(row, log_path)
    with engine:
        version = engine.version()
        engine.complete(warmup, WARMUP_TOKENS, False)
        idle = snapshot(engine)
        short_sample = engine.complete(short, 128, False)
        after_short = snapshot(engine)
        long_sample = engine.complete(long, 128, False)
        after_long = snapshot(engine)

    payload = {
        "row": row.name,
        "row_title": row.title,
        "engine": row.engine,
        "engine_version": version,
        "model": row.model,
        "model_bytes": (MODELS / row.model).stat().st_size,
        "server_args": list(row.server_args),
        "n_ctx_total": CTX_TOTAL,
        "n_slots": SLOTS,
        "snapshots": {
            "idle": idle,
            "short": after_short,
            "long": after_long,
        },
        "delta_short_mb": delta_mb(after_short, idle),
        "delta_long_mb": delta_mb(after_long, after_short),
        "short_prompt_tokens": short_sample.prompt_tokens,
        "long_prompt_tokens": long_sample.prompt_tokens,
    }
    path = out_dir / f"{row.name}__memory.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    print(f"idle={idle['VmRSS'] / 1024:.0f}MB short={after_short['VmRSS'] / 1024:.0f}MB "
          f"long={after_long['VmRSS'] / 1024:.0f}MB "
          f"delta_long={payload['delta_long_mb']:.0f}MB -> {path}")


if __name__ == "__main__":
    main()
