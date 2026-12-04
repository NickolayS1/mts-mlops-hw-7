"""Aggregate raw measurements into the report tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from .config import CELL_TITLES, CELLS, RAW_DIR, RESULTS, ROWS

NA = "—"


def percentile(values: list[float], q: float) -> float:
    """Return the q-th percentile by linear interpolation between ranks."""
    if not values:
        raise ValueError("empty sample")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q / 100.0
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def load_records(raw_dir: Path) -> list[dict]:
    """Load the raw cell records of the grid, skipping memory and cross records."""
    known = {cell.name for cell in CELLS}
    records = []
    for path in sorted(raw_dir.glob("*__*.json")):
        record = json.loads(path.read_text())
        if record.get("cell") in known:
            records.append(record)
    return records


def request_metrics(sample: dict) -> dict:
    """Derive per-request latency figures from one raw sample."""
    tokens = max(sample["output_tokens"], 1)
    decode_span = max(sample["total_s"] - sample["ttft_s"], 1e-9)
    return {
        "ttft": sample["ttft_s"],
        "total": sample["total_s"],
        "tpot": decode_span / max(tokens - 1, 1),
        "tokens": sample["output_tokens"],
        "tok_s": tokens / sample["total_s"],
        "prompt_tokens": sample["prompt_tokens"],
    }


def flatten(record: dict) -> list[dict]:
    """Return per-request metrics with the repetition index attached."""
    rows = []
    for rep in record["samples"]:
        for sample in rep["requests"]:
            metrics = request_metrics(sample)
            metrics["rep"] = rep["rep"]
            metrics["server_prompt_ms"] = sample.get("server_prompt_ms")
            metrics["server_predict_ms"] = sample.get("server_predict_ms")
            rows.append(metrics)
    return rows


# Two-sided 95% Student t quantiles by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
       7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 14: 2.145, 15: 2.131, 19: 2.093}


def half_width(values: list[float]) -> float:
    """Return the 95% confidence half-width of the mean."""
    if len(values) < 2:
        return 0.0
    quantile = T95.get(len(values) - 1, 1.96)
    return quantile * statistics.stdev(values) / math.sqrt(len(values))


def aggregate_window(record: dict) -> list[dict]:
    """Return the wall-clock window and token volume of every repetition."""
    windows = []
    for rep in record["samples"]:
        starts = [r["started_at"] for r in rep["requests"]]
        ends = [r["finished_at"] for r in rep["requests"]]
        tokens = sum(r["output_tokens"] for r in rep["requests"])
        span = max(ends) - min(starts)
        windows.append({"rep": rep["rep"], "span_s": span, "tokens": tokens,
                        "tok_s": tokens / span if span else 0.0})
    return windows


def summarize(record: dict) -> dict:
    """Summarise one cell: central tendency, spread, percentiles, throughput."""
    requests = flatten(record)
    ttfts = [r["ttft"] for r in requests]
    tpots = [r["tpot"] for r in requests]
    totals = [r["total"] for r in requests]
    rates = [r["tok_s"] for r in requests]
    windows = aggregate_window(record)
    cold = [r for r in requests if r["rep"] == 0]
    warm = [r for r in requests if r["rep"] > 0]
    return {
        "row": record["row"],
        "row_title": record["row_title"],
        "cell": record["cell"],
        "cell_title": CELL_TITLES.get(record["cell"], record["cell"]),
        "engine": record["engine"],
        "engine_version": record["engine_version"],
        "model": record["model"],
        "concurrency": record["concurrency"],
        "n_predict": record["n_predict"],
        "prompt_tokens": record["prompt_tokens"],
        "output_tokens": statistics.median([r["tokens"] for r in requests]),
        "n_requests": len(requests),
        "reps": record["reps"],
        "ttft_mean": statistics.fmean(ttfts),
        "ttft_median": statistics.median(ttfts),
        "ttft_min": min(ttfts),
        "ttft_max": max(ttfts),
        "tpot_mean": statistics.fmean(tpots),
        "tpot_median": statistics.median(tpots),
        "total_mean": statistics.fmean(totals),
        "total_median": statistics.median(totals),
        "total_min": min(totals),
        "total_max": max(totals),
        "tok_s_mean": statistics.fmean(rates),
        "tok_s_median": statistics.median(rates),
        "total_p50": percentile(totals, 50),
        "total_p95": percentile(totals, 95),
        "ttft_p50": percentile(ttfts, 50),
        "ttft_p95": percentile(ttfts, 95),
        "throughput_mean": statistics.fmean([w["tok_s"] for w in windows]),
        "throughput_median": statistics.median([w["tok_s"] for w in windows]),
        "cold_ttft": statistics.median([r["ttft"] for r in cold]) if cold else None,
        "warm_ttft": statistics.median([r["ttft"] for r in warm]) if warm else None,
        "cold_total": statistics.median([r["total"] for r in cold]) if cold else None,
        "warm_total": statistics.median([r["total"] for r in warm]) if warm else None,
        "rss_after_mb": record["rss"]["after_kb"].get("VmRSS", 0) / 1024,
        "rss_hwm_mb": record["rss"]["after_kb"].get("VmHWM", 0) / 1024,
    }


def fmt(value: float | None, digits: int = 3) -> str:
    """Format a number or a dash."""
    if value is None:
        return NA
    return f"{value:.{digits}f}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    """Render a markdown table."""
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render(summaries: list[dict], order_rows: list[str], order_cells: list[str]) -> str:
    """Render the full markdown report body."""
    by_key = {(s["row"], s["cell"]): s for s in summaries}
    blocks: list[str] = []

    for row_name in order_rows:
        rows = [by_key[(row_name, cell)] for cell in order_cells if (row_name, cell) in by_key]
        if not rows:
            continue
        blocks.append(f"### {rows[0]['row_title']}\n")
        header = ["ячейка", "вход, ток", "выход, ток", "пар.", "TTFT сред.", "TTFT мед.",
                  "TPOT сред.", "TPOT мед.", "полная сред.", "полная мед.",
                  "полная min-max", "ток/с запроса сред.", "ток/с запроса мед.", "n"]
        table_rows = []
        for s in rows:
            table_rows.append([
                s["cell_title"],
                str(s["prompt_tokens"]),
                f"{s['output_tokens']:.0f}",
                str(s["concurrency"]),
                fmt(s["ttft_mean"]), fmt(s["ttft_median"]),
                fmt(s["tpot_mean"]), fmt(s["tpot_median"]),
                fmt(s["total_mean"]), fmt(s["total_median"]),
                f"{s['total_min']:.2f}-{s['total_max']:.2f}",
                fmt(s["tok_s_mean"], 1), fmt(s["tok_s_median"], 1),
                str(s["n_requests"]),
            ])
        blocks.append(md_table(header, table_rows))
        concurrency_rows = [s for s in rows if s["concurrency"] > 1]
        if concurrency_rows:
            header2 = ["ячейка", "пар.", "полная p50", "полная p95", "TTFT p50", "TTFT p95",
                       "сумм. ток/с сред.", "сумм. ток/с мед.", "n"]
            rows2 = [[
                s["cell_title"], str(s["concurrency"]),
                fmt(s["total_p50"]), fmt(s["total_p95"]),
                fmt(s["ttft_p50"]), fmt(s["ttft_p95"]),
                fmt(s["throughput_mean"], 1), fmt(s["throughput_median"], 1),
                str(s["n_requests"]),
            ] for s in concurrency_rows]
            blocks.append("\n" + md_table(header2, rows2))
            base_row = next((s for s in rows if s["cell"] == "base"), None)
            if base_row:
                blocks.append(
                    f"\nДля сравнения, база при одном запросе: "
                    f"сумм. ток/с мед. {base_row['throughput_median']:.1f}."
                )
        header3 = ["ячейка", "TTFT 1-й повтор", "TTFT повторы 2+", "полная 1-й", "полная 2+"]
        rows3 = [[
            s["cell_title"], fmt(s["cold_ttft"]), fmt(s["warm_ttft"]),
            fmt(s["cold_total"]), fmt(s["warm_total"]),
        ] for s in rows]
        blocks.append("\n" + md_table(header3, rows3))
        rss = [f"{s['cell_title']}: {s['rss_after_mb']:.0f} МБ" for s in rows]
        blocks.append("\nRSS процесса после ячейки, МБ: " + "; ".join(rss)
                      + ". Это RSS после ячейки в той же сессии; с замером памяти из "
                        "`bench.memory` эти числа не сравнивать — там отдельный "
                        "процесс и другие условия.")
        if any(s["cell"] == "long_in_cached" for s in rows):
            blocks.append("\nЯчейка «длинный вход, кеш» смешивает холодный и тёплые "
                          "повторы: в колонках медиан стоит медиана по всем пяти, "
                          "а разведены они в блоке «1-й повтор / повторы 2+».")
        base = next((s for s in rows if s["cell"] == "base"), None)
        control = next((s for s in rows if s["cell"] == "base_control"), None)
        if base and control:
            drift = control["total_median"] / base["total_median"] - 1
            blocks.append(f"\nДрейф: базовая точка в начале {base['total_median']:.2f} с, "
                          f"в конце {control['total_median']:.2f} с "
                          f"({drift * 100:+.0f}%).")
        blocks.append("")
    return "\n".join(blocks)


def write_csv(summaries: list[dict], path: Path) -> None:
    """Write one row per cell with every derived statistic."""
    fields = list(summaries[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(summary)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=str(RAW_DIR))
    parser.add_argument("--out", default=str(RESULTS / "table.md"))
    parser.add_argument("--csv", default=str(RESULTS / "table.csv"))
    args = parser.parse_args()

    records = load_records(Path(args.raw))
    summaries = [summarize(record) for record in records]
    row_order = [row.name for row in ROWS if any(s["row"] == row.name for s in summaries)]
    cell_order = [cell.name for cell in CELLS]
    body = render(summaries, row_order, cell_order)
    Path(args.out).write_text(body + "\n")
    write_csv(summaries, Path(args.csv))
    print(f"rows: {len(summaries)}  -> {args.out}, {args.csv}")


if __name__ == "__main__":
    main()
