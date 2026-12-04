"""Print the comparisons the written analysis quotes, straight from the raw data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import MODELS, RAW_DIR, ROWS, CELL_TITLES
from .table import load_records, summarize


def ratio(a: float, b: float) -> str:
    """Format a ratio against its baseline."""
    if not b:
        return "—"
    return f"{a / b:.2f}x"


def by_key(summaries: list[dict]) -> dict[tuple[str, str], dict]:
    """Index summaries by row and cell."""
    return {(s["row"], s["cell"]): s for s in summaries}


def cross_stats(raw_dir: Path) -> dict[str, dict[str, float]]:
    """Median figures of the interleaved cross-configuration run.

    The grid measures one row at a time, so a slow period on the shared host lands
    on a whole row. This run alternates the configurations, which makes the rows
    comparable with each other.
    """
    import statistics

    stats: dict[str, dict[str, float]] = {}
    for path in sorted(raw_dir.glob("*__cross.json")):
        record = json.loads(path.read_text())
        samples = [s for rep in record["samples"] for s in rep["requests"]]
        if not samples:
            continue
        stats[record["row"]] = {
            "ttft": statistics.median(s["ttft_s"] for s in samples),
            "total": statistics.median(s["total_s"] for s in samples),
            "tpot": statistics.median(
                (s["total_s"] - s["ttft_s"]) / max(s["output_tokens"] - 1, 1)
                for s in samples
            ),
            "tok_s": statistics.median(
                s["output_tokens"] / s["total_s"] for s in samples
            ),
            "n": len(samples),
        }
    return stats


def paired_cross(raw_dir: Path) -> dict[tuple[str, str], dict]:
    """Paired difference of the full latency between two configurations.

    A round is a block that holds every configuration, so comparing inside a round
    removes the drift of the host: a slow patch lifts both numbers and cancels out.
    The estimate is the median of those differences, because with a handful of
    rounds a single disturbed one moves the mean far more than the median, and
    the sign count says how often the order held at all.
    """
    import statistics

    rounds: dict[str, dict[int, float]] = {}
    rounds_ttft: dict[str, dict[int, float]] = {}
    for path in sorted(raw_dir.glob("*__cross.json")):
        record = json.loads(path.read_text())
        per_round, per_round_ttft = {}, {}
        for rep in record["samples"]:
            requests = rep["requests"]
            if requests:
                per_round[rep["rep"]] = statistics.median(
                    s["total_s"] for s in requests)
                per_round_ttft[rep["rep"]] = statistics.median(
                    s["ttft_s"] for s in requests)
        rounds[record["row"]] = per_round
        rounds_ttft[record["row"]] = per_round_ttft

    pairs = [
        ("llama-q4km", "ollama-q4km", "llama-server минус Ollama"),
        ("llama-q4km", "llama-q4km-kv8", "KV f16 минус q8_0"),
        ("llama-q4km", "llama-q8km", "Q4_K_M минус Q8_0"),
    ]
    out: dict[tuple[str, str], dict] = {}
    for left, right, label in pairs:
        shared = sorted(set(rounds.get(left, {})) & set(rounds.get(right, {})))
        diffs = [rounds[left][k] - rounds[right][k] for k in shared]
        ratios = [rounds[left][k] / rounds[right][k] for k in shared
                  if rounds[right][k]]
        if len(diffs) < 2:
            continue
        base = statistics.median(rounds[right][k] for k in shared)
        median = statistics.median(diffs)
        # The first round is the only one where a configuration runs on a cold
        # process and cold page cache; drop it from the headline figure and keep
        # the full sample so the exclusion stays visible.
        warm = [k for k in shared if k != shared[0]]
        warm_diffs = [rounds[left][k] - rounds[right][k] for k in warm]
        out[(left, right)] = {
            "label": label,
            "diffs": diffs,
            "median": median,
            "ratio": statistics.median(ratios) if ratios else 1.0,
            "relative": median / base * 100 if base else 0.0,
            "wins": sum(1 for d in diffs if d < 0),
            "low": min(diffs),
            "high": max(diffs),
            "rounds": len(diffs),
            "ttft_diffs": [rounds_ttft[left][k] - rounds_ttft[right][k]
                           for k in shared],
            "ttft_wins": sum(1 for k in shared
                             if rounds_ttft[left][k] < rounds_ttft[right][k]),
            "warm_median": statistics.median(warm_diffs) if warm_diffs else float("nan"),
            "warm_wins": sum(1 for d in warm_diffs if d < 0),
            "warm_rounds": len(warm_diffs),
            "warm_ratio": statistics.median(
                [rounds[left][k] / rounds[right][k] for k in warm
                 if rounds[right][k]]) if warm else 1.0,
        }
    return out


def paired_concurrency(raw_dir: Path, row: str) -> dict[str, float]:
    """Multiplier of aggregate throughput per repetition, base against slots.

    The cells of a row are measured inside the same repetition, so the ratio is
    taken repetition by repetition; a ratio of the medians would mix whatever
    mode the host was in when each median fell.
    """
    import statistics

    def rates(cell: str) -> list[float]:
        path = raw_dir / f"{row}__{cell}.json"
        if not path.exists():
            return []
        record = json.loads(path.read_text())
        out = []
        for rep in record["samples"]:
            requests = rep["requests"]
            if not requests:
                continue
            span = (max(r["finished_at"] for r in requests)
                    - min(r["started_at"] for r in requests))
            if span > 0:
                out.append(sum(r["output_tokens"] for r in requests) / span)
        return out

    base = rates("base")
    slots = {cell: rates(cell) for cell in ("conc_2", "conc_3")}
    if not base or len(base) < 3:
        return {}

    # A first repetition far below the rest is the engine warming up, not a
    # slower burst: Ollama lands at 3.9 while its own median is 11.8, which
    # would turn every ratio into a 3.5x gain. Drop it on a stated rule.
    keep = list(range(len(base)))
    rest = sorted(base[1:])
    if rest and base[0] < 0.5 * statistics.median(rest):
        keep = keep[1:]

    result = {}
    for cell, key in (("conc_2", "x2"), ("conc_3", "x3")):
        if len(slots[cell]) != len(base):
            continue
        ratios = [slots[cell][i] / base[i] for i in keep if base[i]]
        if ratios:
            result[key] = statistics.median(ratios)
    result["rounds"] = len(keep)
    return result


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=str(RAW_DIR))
    args = parser.parse_args()

    summaries = [summarize(record) for record in load_records(Path(args.raw))]
    index = by_key(summaries)
    rows = [row.name for row in ROWS if any(s["row"] == row.name for s in summaries)]
    model_bytes = {row.name: (MODELS / row.model).stat().st_size for row in ROWS}

    print("=" * 78)
    print("ОСЬ 1: длина входа (короткий против длинного, кеш выключен)")
    for row in rows:
        base = index.get((row, "base"))
        long_in = index.get((row, "long_in"))
        if not base or not long_in:
            continue
        print(f"\n  {row}")
        print(f"    префилл: {base['prompt_tokens']} -> {long_in['prompt_tokens']} токенов "
              f"= {ratio(long_in['prompt_tokens'], base['prompt_tokens'])}")
        print(f"    TTFT медиана: {base['ttft_median']:.3f}s -> {long_in['ttft_median']:.3f}s "
              f"= {ratio(long_in['ttft_median'], base['ttft_median'])}")
        print(f"    TPOT медиана: {base['tpot_median']:.4f}s -> {long_in['tpot_median']:.4f}s "
              f"= {ratio(long_in['tpot_median'], base['tpot_median'])}")
        print(f"    полная медиана: {base['total_median']:.3f}s -> {long_in['total_median']:.3f}s")

    print("\n" + "=" * 78)
    print("ОСЬ 2: длина генерации (128 против 512)")
    for row in rows:
        base = index.get((row, "base"))
        long_out = index.get((row, "long_out"))
        if not base or not long_out:
            continue
        print(f"\n  {row}")
        print(f"    выход: {base['output_tokens']:.0f} -> {long_out['output_tokens']:.0f} токенов")
        print(f"    TPOT медиана: {base['tpot_median']:.4f}s -> {long_out['tpot_median']:.4f}s "
              f"= {ratio(long_out['tpot_median'], base['tpot_median'])}")
        print(f"    полная медиана: {base['total_median']:.3f}s -> {long_out['total_median']:.3f}s "
              f"= {ratio(long_out['total_median'], base['total_median'])}")
        print(f"    выходных ток/с медиана: {base['tok_s_median']:.2f} -> {long_out['tok_s_median']:.2f}")

    print("\n" + "=" * 78)
    print("ОСЬ 3: конкурентность")
    for row in rows:
        base = index.get((row, "base"))
        if not base:
            continue
        print(f"\n  {row}")
        print(f"    {'':22s} {'запросов':>9s} {'полная med, с':>14s} {'сумм. мед.':>11s} "
              f"{'p95, с':>8s}")
        for cell in ("base", "conc_2", "conc_3"):
            summary = index.get((row, cell))
            if not summary:
                continue
            print(f"    {CELL_TITLES[cell]:22s} {summary['n_requests']:9d} "
                  f"{summary['total_median']:14.3f} {summary['throughput_median']:12.2f} "
                  f"{summary['total_p95']:8.3f}")
        conc_2 = index.get((row, "conc_2"))
        conc_3 = index.get((row, "conc_3"))
        paired = paired_concurrency(Path(args.raw), row)
        if paired:
            print(f"    ускорение парно по повторам ({paired['rounds']} из 5): "
                  f"x2 = {paired['x2']:.2f}, x3 = {paired['x3']:.2f}")
        if conc_2 and conc_3:
            print(f"    ускорение сумм. пропускной способности (по медианам): "
                  f"x2 = {ratio(conc_2['throughput_median'], base['throughput_median'])}, "
                  f"x3 = {ratio(conc_3['throughput_median'], base['throughput_median'])}")
            print(f"    рост задержки: "
                  f"x2 = {ratio(conc_2['total_median'], base['total_median'])}, "
                  f"x3 = {ratio(conc_3['total_median'], base['total_median'])}")

    print("\n" + "=" * 78)
    print("КЕШ ПРОМПТА: первый повтор длинного входа против остальных")
    for row in rows:
        cached = index.get((row, "long_in_cached"))
        nocache = index.get((row, "long_in"))
        if not cached:
            continue
        print(f"\n  {row} (кеш включён)")
        print(f"    1-й повтор TTFT: {cached['cold_ttft']:.3f}s   "
              f"повторы 2+: {cached['warm_ttft']:.3f}s   "
              f"выигрыш {ratio(cached['cold_ttft'], cached['warm_ttft'])}")
        print(f"    полная: {cached['cold_total']:.3f}s -> {cached['warm_total']:.3f}s")
        if nocache:
            print(f"    для сравнения, без кеша: TTFT {nocache['ttft_median']:.3f}s, "
                  f"полная {nocache['total_median']:.3f}s")

    cross = cross_stats(Path(args.raw))
    if cross:
        print("\n" + "=" * 78)
        print("ПЕРЕКРЁСТНЫЙ ЗАМЕР: конфигурации, чередованные по кругам")
        for row, values in cross.items():
            print(f"  {row:16s} TTFT {values['ttft']:6.3f}s  полная {values['total']:6.3f}s  "
                  f"TPOT {values['tpot']:.4f}s  {values['tok_s']:5.2f} ток/с  n={values['n']}")

        print("\n" + "=" * 78)
        print("ПАРНОЕ СРАВНЕНИЕ КОНФИГУРАЦИЙ: разница внутри одного круга")
        print("  (медленный участок хоста поднимает оба числа и сокращается)")
        paired = paired_cross(Path(args.raw))
        if not paired:
            print("  нет данных, сначала запустите bench.cross")
        for entry in paired.values():
            print(f"\n  {entry['label']}")
            print(f"    разница по кругам: "
                  f"{', '.join(f'{d:+.2f}' for d in entry['diffs'])} с")
            print(f"    медиана разницы {entry['median']:+.3f} с "
                  f"({entry['relative']:+.1f}%), размах {entry['low']:+.2f}..{entry['high']:+.2f} с")
            print(f"    медиана отношения левая/правая {entry['ratio']:.3f}")
            print(f"    левая конфигурация быстрее в {entry['wins']} кругах "
                  f"из {entry['rounds']}")
            print(f"    по TTFT: медиана разницы "
                  f"{__import__('statistics').median(entry['ttft_diffs']):+.3f} с, "
                  f"левая раньше в {entry['ttft_wins']} кругах "
                  f"из {entry['rounds']}")
            print(f"    без первого круга (прогрев): медиана {entry['warm_median']:+.3f} с, "
                  f"отношение {entry['warm_ratio']:.3f}, левая быстрее в "
                  f"{entry['warm_wins']} из {entry['warm_rounds']}")

    print("\n" + "=" * 78)
    print("ВТОРОЙ РЯД: движки на одних и тех же весах")
    llama = cross.get("llama-q4km") or index.get(("llama-q4km", "base"))
    ollama = cross.get("ollama-q4km") or index.get(("ollama-q4km", "base"))
    if llama and ollama:
        print(f"  база: llama-server {llama['total']:.3f}s ({llama['tok_s']:.2f} ток/с) "
              f"против Ollama {ollama['total']:.3f}s ({ollama['tok_s']:.2f} ток/с)")
        print(f"    TPOT: {llama['tpot']:.4f}s против {ollama['tpot']:.4f}s")
        print(f"    TTFT: {llama['ttft']:.3f}s против {ollama['ttft']:.3f}s")

    print("\n" + "=" * 78)
    print("РЯД KV-КЕША: f16 против q8_0")
    f16 = cross.get("llama-q4km") or index.get(("llama-q4km", "base"))
    kv8 = cross.get("llama-q4km-kv8") or index.get(("llama-q4km-kv8", "base"))
    if f16 and kv8:
        print(f"  база: f16 {f16['total']:.3f}s ({f16['tok_s']:.2f} ток/с запроса) "
              f"против q8_0 {kv8['total']:.3f}s ({kv8['tok_s']:.2f} ток/с запроса)")
        print(f"    TPOT {f16['tpot']:.4f}s против {kv8['tpot']:.4f}s "
              f"({ratio(kv8['tpot'], f16['tpot'])})")
        print(f"    TTFT {f16['ttft']:.3f}s против {kv8['ttft']:.3f}s "
              f"({ratio(kv8['ttft'], f16['ttft'])})")

    print("\n" + "=" * 78)
    print("БОНУС: битность весов Q4_K_M против Q8_0")
    q4 = cross.get("llama-q4km") or index.get(("llama-q4km", "base"))
    q8 = cross.get("llama-q8km") or index.get(("llama-q8km", "base"))
    if q4 and q8:
        print(f"  база: Q4_K_M {q4['total']:.3f}s ({q4['tok_s']:.2f} ток/с) "
              f"против Q8_0 {q8['total']:.3f}s ({q8['tok_s']:.2f} ток/с)")
        print(f"    TPOT {q4['tpot']:.4f}s против {q8['tpot']:.4f}s "
              f"({ratio(q8['tpot'], q4['tpot'])})")
        print(f"    веса {model_bytes['llama-q4km'] / 2**30:.2f}GB против "
              f"{model_bytes['llama-q8km'] / 2**30:.2f}GB "
              f"({ratio(model_bytes['llama-q8km'], model_bytes['llama-q4km'])})")


if __name__ == "__main__":
    main()
