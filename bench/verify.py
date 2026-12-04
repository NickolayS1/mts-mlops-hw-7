"""Cross-check the raw measurements against relations the physics requires.

The point is to catch a table that looks plausible but does not add up: client
wall-clock and engine-internal timings are measured by independent paths, so they
have to agree.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from .config import RAW_DIR
from .table import load_records

TOLERANCE_S = 0.35
FLOOR = 0.6


def check_client_matches_engine(records: list[dict]) -> list[str]:
    """Client wall-clock must equal queue wait plus prefill plus decode.

    The engine counters start when the request reaches a slot, so a request that
    waits for a free slot spends that time outside them. Counting the wait as
    TTFT minus server prefill makes both paths comparable.
    """
    problems = []
    for record in records:
        for rep in record["samples"]:
            for sample in rep["requests"]:
                prompt_s = (sample.get("server_prompt_ms") or 0.0) / 1000
                predict_s = (sample.get("server_predict_ms") or 0.0) / 1000
                if predict_s <= 0:
                    continue
                queue_s = max(sample["ttft_s"] - prompt_s, 0.0)
                expected = prompt_s + predict_s + queue_s
                gap = sample["total_s"] - expected
                if abs(gap) > TOLERANCE_S:
                    problems.append(
                        f"{record['row']}/{record['cell']} rep{rep['rep']}: "
                        f"client {sample['total_s']:.2f}s vs engine {expected:.2f}s "
                        f"(prefill {prompt_s:.2f}s, queue {queue_s:.2f}s, "
                        f"decode {predict_s:.2f}s, gap {gap:+.2f}s)"
                    )
    return problems


def check_output_length(records: list[dict]) -> list[str]:
    """Every request must return the requested number of tokens."""
    problems = []
    for record in records:
        for rep in record["samples"]:
            for sample in rep["requests"]:
                if sample["output_tokens"] != record["n_predict"]:
                    problems.append(
                        f"{record['row']}/{record['cell']} rep{rep['rep']}: "
                        f"{sample['output_tokens']} tokens instead of {record['n_predict']}"
                    )
    return problems


def check_prefill_was_repeated(records: list[dict]) -> list[str]:
    """Without the cache no repetition may skip a long prefill.

    Only long prompts are checked: on a short prompt the prefill is a fraction of
    a second and TTFT is dominated by slot scheduling, so a cheap repetition
    there says nothing about the cache.
    """
    problems = []
    for record in records:
        if record["cache_prompt"] or record["prompt_tokens"] < 1000:
            continue
        ttfts = [
            sample["ttft_s"]
            for rep in record["samples"]
            for sample in rep["requests"]
        ]
        if len(ttfts) < 2:
            continue
        cheapest = min(ttfts) / statistics.median(ttfts)
        if cheapest < 0.5:
            problems.append(
                f"{record['row']}/{record['cell']}: cheapest repetition prefills in "
                f"{min(ttfts):.1f}s against a {statistics.median(ttfts):.1f}s median, "
                f"so part of the prompt was reused"
            )
    return problems


def check_cache_pays_off(records: list[dict]) -> list[str]:
    """With the cache on the second repetition must skip the prefill."""
    problems = []
    for record in records:
        if record["cell"] != "long_in_cached":
            continue
        first = [r["ttft_s"] for r in record["samples"][0]["requests"]]
        rest = [s["ttft_s"] for rep in record["samples"][1:] for s in rep["requests"]]
        if first and rest and min(rest) > min(first) * 0.5:
            problems.append(
                f"{record['row']}/long_in_cached: warm TTFT {min(rest):.2f}s is not "
                f"below cold TTFT {min(first):.2f}s, cache did not take effect"
            )
    return problems


def check_concurrency_scales(records: list[dict]) -> list[str]:
    """Batching must not wreck aggregate throughput on a saturated machine.

    On four physical cores there is no spare capacity, so two slots can add
    nothing and on the larger model can even lose to one: the two requests take
    turns. A drop beyond FLOOR means the simultaneous start is not working.
    """
    by_row: dict[str, dict[str, float]] = {}
    for record in records:
        if record["cell"] not in {"base", "conc_2", "conc_3"}:
            continue
        rates = []
        for rep in record["samples"]:
            requests = rep["requests"]
            if not requests:
                continue
            tokens = sum(s["output_tokens"] for s in requests)
            span = (max(s["finished_at"] for s in requests)
                    - min(s["started_at"] for s in requests))
            if span > 0:
                rates.append(tokens / span)
        if not rates:
            continue
        # Each repetition is its own burst: a window across the whole cell would
        # measure the pauses between repetitions as well.
        by_row.setdefault(record["row"], {})[record["cell"]] = statistics.median(rates)
    problems = []
    for row, rates in by_row.items():
        if "base" not in rates:
            continue
        for cell in ("conc_2", "conc_3"):
            if cell not in rates:
                continue
            ratio = rates[cell] / rates["base"]
            if ratio < FLOOR:
                problems.append(
                    f"{row}/{cell}: aggregate {rates[cell]:.1f} tok/s is "
                    f"{ratio:.2f} of single-request {rates['base']:.1f} tok/s"
                )
    return problems


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=str(RAW_DIR))
    args = parser.parse_args()

    records = load_records(Path(args.raw))
    checks = [
        ("клиентские замеры совпадают с таймингами движка", check_client_matches_engine),
        ("длина выхода равна запрошенной", check_output_length),
        ("без кеша префилл повторяется каждый раз", check_prefill_was_repeated),
        ("с кешем второй повтор пропускает префилл", check_cache_pays_off),
        ("батчинг не обрушивает суммарную пропускную способность", check_concurrency_scales),
    ]
    failed = 0
    for title, check in checks:
        problems = check(records)
        status = "ok" if not problems else f"{len(problems)} проблем"
        print(f"[{status:>12s}] {title}")
        for problem in problems:
            print(f"               {problem}")
        failed += len(problems)
    print(f"\nзаписей: {len(records)}, проблем: {failed}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
