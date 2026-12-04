"""Render the figures the report quotes from the raw measurements.

Every figure is built from ``results/raw``: nothing is transcribed by hand, so a
re-run of the grid redraws the same pictures from the new numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import RAW_DIR, ROWS, RESULTS  # noqa: E402
from .table import half_width, percentile  # noqa: E402

FIG_DIR = RESULTS / "figures"

ROW_LABELS = {
    "llama-q4km": "llama-server Q4_K_M KV f16",
    "llama-q4km-kv8": "llama-server Q4_K_M KV q8_0",
    "ollama-q4km": "Ollama Q4_K_M",
    "llama-q8km": "llama-server Q8_0 KV f16",
}
CELL_LABELS = {
    "base": "база",
    "long_in": "длинный вход",
    "long_out": "длинная генерация",
    "conc_2": "2 параллельно",
    "conc_3": "3 параллельно",
    "long_in_cached": "длинный вход, кеш",
    "base_control": "база в конце",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 130,
})


def steady_requests(record: dict) -> list[dict]:
    """Drop the cold repetition when the cell is measuring the prompt cache.

    The first repetition pays the full prefill and the rest reuse it, so the two
    belong to different distributions and one interval over both describes
    neither.
    """
    if record.get("cell") != "long_in_cached":
        return requests(record)
    warm = [sample for rep in record["samples"] if rep["rep"] > 0
            for sample in rep["requests"]]
    return warm or requests(record)


def requests(record: dict) -> list[dict]:
    """Flatten a record into its individual requests."""
    return [sample for rep in record["samples"] for sample in rep["requests"]]


def load_cell(row: str, cell: str) -> dict | None:
    """Read one cell record if the grid produced it."""
    path = RAW_DIR / f"{row}__{cell}.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    return record if record.get("cell") == cell else None


def load_cross() -> dict[str, dict]:
    """Read the interleaved cross-configuration records."""
    found = {}
    for path in sorted(RAW_DIR.glob("*__cross.json")):
        record = json.loads(path.read_text())
        found[record["row"]] = record
    return found


def figure_axes(record: dict) -> Path:
    """TTFT, TPOT and total latency across the grid cells with 95% intervals."""
    cells = [c for c in CELL_LABELS if load_cell("llama-q4km", c)]
    records = {c: load_cell("llama-q4km", c) for c in cells}
    metrics = [
        ("ttft_s", "TTFT, с", 1.0),
        ("tpot_s", "TPOT, мс", 1000.0),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    positions = range(len(cells))
    for axis, (key, title, scale) in zip(axes, metrics):
        medians, errors = [], []
        for cell in cells:
            samples = steady_requests(records[cell])
            if key == "tpot_s":
                values = [
                    (s["total_s"] - s["ttft_s"]) / max(s["output_tokens"] - 1, 1) * scale
                    for s in samples
                ]
            else:
                values = [s[key] * scale for s in samples]
            medians.append(statistics.median(values))
            errors.append(half_width(values))
        axis.bar(positions, medians, yerr=errors, capsize=4,
                 color="#3d6fb4", ecolor="#333333", width=0.62)
        axis.set_title(title)
        axis.set_xticks(list(positions))
        axis.set_xticklabels([CELL_LABELS[c] for c in cells], rotation=38, ha="right")
        axis.set_ylabel(title.split(",")[0])
        for x, value, err in zip(positions, medians, errors):
            axis.annotate(f"{value:.2f}", (x, value + err), ha="center", va="bottom",
                          fontsize=9, fontweight="bold")
    fig.suptitle("Оси сетки: llama-server, Q4_K_M, KV f16. Усы — 95% интервал среднего. Ячейка кеша — только тёплые повторы")
    fig.tight_layout()
    out = FIG_DIR / "axes.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def repetition_throughput(record: dict) -> float:
    """Median aggregate throughput over the repetitions of one cell.

    Each repetition is a separate burst, so its window is the span of that burst
    alone. Taking the span across the whole cell would divide the tokens of every
    repetition by the pauses between them.
    """
    rates = []
    for rep in record["samples"]:
        samples = rep["requests"]
        if not samples:
            continue
        span = max(s["finished_at"] for s in samples) - min(s["started_at"] for s in samples)
        if span > 0:
            rates.append(sum(s["output_tokens"] for s in samples) / span)
    return statistics.median(rates) if rates else 0.0


def figure_concurrency() -> Path:
    """Latency percentiles against aggregate throughput as slots grow."""
    cells = ["base", "conc_2", "conc_3"]
    labels = {"base": "1", "conc_2": "2", "conc_3": "3"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = [1, 2, 3]
    p50, p95, agg = [], [], []
    for cell in cells:
        record = load_cell("llama-q4km", cell)
        samples = requests(record)
        totals = [s["total_s"] for s in samples]
        p50.append(percentile(totals, 50))
        p95.append(percentile(totals, 95))
        agg.append(repetition_throughput(record))
    axes[0].plot(xs, p50, "o-", label="p50", color="#3d6fb4")
    axes[0].plot(xs, p95, "s--", label="p95", color="#b4453d")
    axes[0].set_title("Задержка запроса, с")
    axes[0].set_xlabel("одновременных запросов")
    axes[0].set_xticks(xs)
    axes[0].legend()
    axes[1].plot(xs, agg, "o-", color="#2f7d4f")
    axes[1].set_title("Суммарная пропускная способность, ток/с")
    axes[1].set_xlabel("одновременных запросов")
    axes[1].set_xticks(xs)
    for x, value in zip(xs, agg):
        axes[1].annotate(f"{value:.1f}", (x, value), ha="center", va="bottom")
    fig.suptitle("Конкурентность: слоты делят одни и те же четыре ядра.\nУровни — медианы по повтору; парные множители из текста с ними не совпадают из-за смены режима хоста")
    fig.tight_layout()
    out = FIG_DIR / "concurrency.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_cache() -> Path:
    """Cold against warm repetitions of the long prompt."""
    cached = load_cell("llama-q4km", "long_in_cached")
    plain = load_cell("llama-q4km", "long_in")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for axis, key, title in (
        (axes[0], "ttft_s", "TTFT, с"),
        (axes[1], "total_s", "Полная задержка, с"),
    ):
        cold = requests(cached)[:1]
        warm = [s for rep in cached["samples"][1:] for s in rep["requests"]]
        cold_v = statistics.median([s[key] for s in cold])
        warm_v = statistics.median([s[key] for s in warm])
        plain_v = statistics.median([s[key] for s in requests(plain)])
        axis.bar([0, 1, 2], [cold_v, warm_v, plain_v],
                 color=["#b4453d", "#2f7d4f", "#9a9a9a"], width=0.6)
        axis.set_xticks([0, 1, 2])
        axis.set_xticklabels(["кеш, 1-й", "кеш, 2+", "без кеша"], rotation=20, ha="right")
        axis.set_title(title)
        for x, value in enumerate([cold_v, warm_v, plain_v]):
            axis.annotate(f"{value:.2f}", (x, value), ha="center", va="bottom", fontsize=9)
    fig.suptitle("Кеш промпта: длинный вход, 2236 токенов")
    fig.tight_layout()
    out = FIG_DIR / "cache.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_cross() -> Path:
    """Configurations measured in the same window, with their spread."""
    cross = load_cross()
    order = [row.name for row in ROWS if row.name in cross]
    if not order:
        raise SystemExit("нет файлов __cross.json, сначала запустите bench.cross")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for axis, key, title, scale in (
        (axes[0], "ttft", "TTFT, с", 1.0),
        (axes[1], "tpot", "TPOT, мс", 1000.0),
        (axes[2], "decode", "Декод, ток/с", 1.0),
    ):
        medians, errors = [], []
        for row in order:
            samples = requests(cross[row])
            if key == "decode":
                values = [(s["output_tokens"] - 1) / (s["total_s"] - s["ttft_s"])
                          for s in samples]
            elif key == "tpot":
                values = [(s["total_s"] - s["ttft_s"])
                          / max(s["output_tokens"] - 1, 1) * scale for s in samples]
            else:
                values = [s["ttft_s"] * scale for s in samples]
            medians.append(statistics.median(values))
            errors.append(half_width(values))
        positions = range(len(order))
        axis.bar(positions, medians, yerr=errors, capsize=4,
                 color="#3d6fb4", ecolor="#333333", width=0.6)
        axis.set_title(title)
        axis.set_xticks(list(positions))
        axis.set_xticklabels([ROW_LABELS.get(r, r) for r in order],
                             rotation=32, ha="right", fontsize=8)
        for x, value, err in zip(positions, medians, errors):
            axis.annotate(f"{value:.2f}", (x, value + err), ha="center",
                          va="bottom", fontsize=8)
    fig.suptitle("Конфигурации в одном окне: чередованный замер по кругам")
    fig.tight_layout()
    out = FIG_DIR / "cross.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_memory() -> Path:
    """Resident memory at idle, short and long context."""

    def read(row: str) -> dict | None:
        path = RAW_DIR / f"{row}__memory.json"
        return json.loads(path.read_text()) if path.exists() else None

    rows = [row.name for row in ROWS if read(row.name)]
    if not rows:
        raise SystemExit("нет файлов __memory.json")
    fig, axis = plt.subplots(figsize=(10, 4.6))
    width = 0.26
    stages = [("idle", "простой", "#9a9a9a"),
              ("short", "короткий вход", "#3d6fb4"),
              ("long", "длинный вход", "#2f7d4f")]
    for index, (stage, label, colour) in enumerate(stages):
        heights = []
        for row in rows:
            heights.append(read(row)["snapshots"][stage]["VmRSS"] / 1024)
        offsets = [i + (index - 1) * width for i in range(len(rows))]
        axis.bar(offsets, heights, width=width, label=label, color=colour)
        for x, value in zip(offsets, heights):
            axis.annotate(f"{value:.0f}", (x, value), ha="center", va="bottom", fontsize=7)
    axis.set_xticks(range(len(rows)))
    axis.set_xticklabels([ROW_LABELS.get(r, r) for r in rows], rotation=18, ha="right",
                         fontsize=9)
    axis.set_ylabel("RSS, МБ")
    axis.set_title("Память процесса: веса загружаются один раз, KV объясняет меньше трети прироста")
    axis.set_ylim(0, max(read(r)["snapshots"]["long"]["VmRSS"] / 1024 for r in rows) * 1.35)
    axis.legend(loc="upper left", framealpha=0.9)
    fig.tight_layout()
    out = FIG_DIR / "memory.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_resolution(records: list[dict]) -> Path:
    """Relative 95% half-width of the total latency, the noise floor of the grid."""
    labels, widths = [], []
    for record in records:
        if record["cell"] not in CELL_LABELS:
            continue
        samples = steady_requests(record)
        if len(samples) < 2:
            continue
        totals = [s["total_s"] for s in samples]
        labels.append(f"{record['row'].replace('llama-', '').replace('ollama-', 'oll-')}"
                      f"/{CELL_LABELS[record['cell']]}")
        widths.append(half_width(totals) / statistics.median(totals) * 100)
    order = sorted(range(len(widths)), key=lambda i: widths[i])
    fig, axis = plt.subplots(figsize=(13, 5.2))
    axis.bar(range(len(widths)), [widths[i] for i in order], color="#b4453d", width=0.7)
    axis.set_xticks(range(len(widths)))
    axis.set_xticklabels([labels[i] for i in order], rotation=60, ha="right", fontsize=8)
    axis.set_ylabel("относительная полуширина, %")
    axis.axhline(statistics.median(widths), color="#333333", linestyle="--",
                 label=f"медиана {statistics.median(widths):.0f}%")
    axis.set_title("Разрешение метрики: различия полной задержки меньше этой полосы — шум")
    axis.legend()
    fig.tight_layout()
    out = FIG_DIR / "resolution.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_reference() -> Path:
    """Reference throughput outside the HTTP stack, before and after the grid."""
    points = []
    for label in ("before", "after"):
        path = RESULTS / f"calibration_{label}.txt"
        if not path.exists():
            continue
        for line in path.read_text(errors="replace").splitlines():
            if "tg32" in line:
                parts = [p.strip() for p in line.strip().strip("|").split("|")]
                points.append((label, float(parts[-1].split("±")[0])))
    if not points:
        raise SystemExit("нет calibration_before/after")
    names = {"before": "до прогона", "after": "после прогона"}
    fig, axis = plt.subplots(figsize=(6.5, 3.8))
    axis.bar([names.get(p[0], p[0]) for p in points], [p[1] for p in points],
             color=["#3d6fb4", "#2f7d4f"], width=0.5)
    for x, (_, value) in enumerate(points):
        axis.annotate(f"{value:.2f}", (x, value), ha="center", va="bottom")
    axis.set_ylabel("llama-bench tg32, ток/с")
    axis.set_title("llama-bench tg32 до и после: стабилен, но меряет не то, что сервер")
    fig.tight_layout()
    out = FIG_DIR / "calibration.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=str(RAW_DIR))
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    records = [json.loads(p.read_text()) for p in sorted(Path(args.raw).glob("*.json"))]
    base = load_cell("llama-q4km", "base")
    written = [
        figure_axes(base),
        figure_concurrency(),
        figure_cache(),
        figure_cross(),
        figure_memory(),
        figure_resolution([r for r in records if r.get("cell") in CELL_LABELS]),
        figure_reference(),
    ]
    for path in written:
        print(f"написал {path}")


if __name__ == "__main__":
    main()
