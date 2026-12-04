"""Run grid cells against one serving stack and store raw measurements."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .config import (
    CELLS,
    CTX_TOTAL,
    MODELS,
    PROMPT_DIR,
    RAW_DIR,
    ROWS,
    SLOTS,
    WARMUP_PROMPT,
    Cell,
    Row,
    cell_by_name,
    row_by_name,
)
from .engines import LlamaServerEngine, OllamaEngine, Sample, process_tree, read_rss_kb
from .load import ForeignLoad, foreign_share

WARMUP_TOKENS = 32
PAUSE_BETWEEN_REPS_S = 0.3


def build_engine(row: Row, log_path: Path):
    """Create the engine for a stack configuration."""
    model = MODELS / row.model
    if row.engine == "llama-server":
        return LlamaServerEngine(model, row.server_args, log_path)
    if row.engine == "ollama":
        return OllamaEngine(model, log_path, num_ctx=CTX_TOTAL // SLOTS, num_thread=8)
    raise ValueError(f"unknown engine: {row.engine}")


def read_prompt(name: str) -> str:
    """Load a frozen prompt text."""
    return (PROMPT_DIR / name).read_text()


def run_concurrently(engine, prompt: str, n_predict: int, cache: bool, count: int,
                     nonce: str = ""):
    """Fire `count` requests that start at the same moment."""
    barrier = threading.Barrier(count)
    results: list[Sample] = [None] * count  # type: ignore[list-item]

    def worker(index: int) -> None:
        barrier.wait()
        results[index] = engine.complete(prompt, n_predict, cache, nonce=nonce)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def row_tag(cell: Cell) -> str:
    """Return a short label that makes a repetition distinct from the others."""
    return cell.name


def wait_for_quiet(engine, threshold: float, timeout_s: float) -> bool:
    """Block until foreign CPU load drops under a threshold.

    Waiting before the measurement is cheaper than measuring a busy window and
    throwing it away, and it keeps the window itself clean.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        share = foreign_share(process_tree(engine.pid))
        if share <= threshold:
            return True
        time.sleep(2.0)
    return False


def measure_cell(engine, cell: Cell, reps: int, max_foreign: float,
                 max_attempts: int, quiet_timeout: float) -> dict:
    """Measure one cell and return the raw record.

    A repetition whose window overlaps heavy work from other tenants is repeated
    instead of being averaged in, because the host is shared.
    """
    prompt = read_prompt(cell.prompt)
    warmup = read_prompt(WARMUP_PROMPT)
    with ForeignLoad(engine.pid, process_tree(engine.pid)) as load:
        engine.complete(warmup, WARMUP_TOKENS, False, nonce=f"warmup-{cell.name}")
        load.take()
        rss_before = read_rss_kb(engine.pid)
        measured = []
        prompt_tokens = 0
        attempts = 0
        while len(measured) < reps and attempts < max_attempts:
            attempts += 1
            wait_for_quiet(engine, max_foreign, quiet_timeout)
            load.set_pids(process_tree(engine.pid))
            load.take()
            batch = run_concurrently(
                engine, prompt, cell.n_predict, cell.cache_prompt, cell.concurrency,
                nonce=f"{row_tag(cell)}-{len(measured)}-{attempts}",
            )
            prompt_tokens = max(prompt_tokens, max(b.prompt_tokens for b in batch))
            foreign = load.take()
            dirty = foreign["mean"] > max_foreign
            if dirty and len(measured) < reps:
                print(f"      повтор {len(measured) + 1} отброшен: чужая нагрузка "
                      f"{foreign['mean']:.1f}% (пик {foreign['max']:.1f}%)", flush=True)
                continue
            measured.append(
                {
                    "rep": len(measured),
                    "requests": [asdict(sample) for sample in batch],
                    "foreign_load": foreign,
                }
            )
            time.sleep(PAUSE_BETWEEN_REPS_S)
    rss_after = read_rss_kb(engine.pid)
    return {
        "prompt_tokens": prompt_tokens,
        "rss": {"before_kb": rss_before, "after_kb": rss_after},
        "reps": measured,
        "attempts": attempts,
    }


def run_cell(row: Row, cell: Cell, reps: int, out_dir: Path,
             max_foreign: float, max_attempts: int, quiet_timeout: float) -> Path:
    """Measure one cell of one row, writing a JSON record."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"{row.name}__{cell.name}.log"
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    engine = build_engine(row, log_path)
    with engine:
        version = engine.version()
        record = measure_cell(engine, cell, reps, max_foreign, max_attempts,
                              quiet_timeout)
        server_log = log_path.read_text(errors="replace")
    interesting = [
        line
        for line in server_log.splitlines()
        if any(marker in line for marker in ("n_ctx", "KV", "kv cache", "n_slots", "type_k", "type_v"))
    ]
    payload = {
        "row": row.name,
        "row_title": row.title,
        "cell": cell.name,
        "engine": row.engine,
        "engine_version": version,
        "model": row.model,
        "model_bytes": (MODELS / row.model).stat().st_size,
        "server_args": list(row.server_args),
        "prompt_file": cell.prompt,
        "prompt_tokens": record["prompt_tokens"],
        "n_predict": cell.n_predict,
        "concurrency": cell.concurrency,
        "cache_prompt": cell.cache_prompt,
        "started_at": started,
        "reps": len(record["reps"]),
        "attempts": record["attempts"],
        "rss": record["rss"],
        "samples": record["reps"],
        "server_log": interesting,
    }
    out_path = out_dir / f"{row.name}__{cell.name}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    return out_path


def measure_rep(engine, cell: Cell, index: int) -> tuple[list, dict, int]:
    """Run one repetition of a cell and return its samples and foreign load."""
    prompt = read_prompt(cell.prompt)
    with ForeignLoad(engine.pid, process_tree(engine.pid)) as load:
        batch = run_concurrently(
            engine, prompt, cell.n_predict, cell.cache_prompt, cell.concurrency,
            nonce=f"{row_tag(cell)}-{index}",
        )
        foreign = load.take()
    prompt_tokens = max(sample.prompt_tokens for sample in batch)
    return batch, foreign, prompt_tokens


def run_row_interleaved(row: Row, cells: list[Cell], reps: int, out_dir: Path,
                        max_foreign: float, max_attempts: int,
                        quiet_timeout: float) -> list[Path]:
    """Measure a whole row in block order: one repetition across every cell.

    Interleaving spreads a burst of foreign load over all cells of the row instead
    of concentrating it in whichever cell happened to be running at the time, so
    the cells stay comparable with each other.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"{row.name}__interleaved.log"
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    state = {
        cell.name: {"reps": [], "attempts": 0, "prompt_tokens": 0, "rss": {}}
        for cell in cells
    }
    engine = build_engine(row, log_path)
    with engine:
        version = engine.version()
        warmup = read_prompt(WARMUP_PROMPT)
        engine.complete(warmup, WARMUP_TOKENS, False, nonce="warmup")
        for rep_index in range(reps):
            for cell in cells:
                entry = state[cell.name]
                while len(entry["reps"]) <= rep_index and entry["attempts"] < max_attempts:
                    entry["attempts"] += 1
                    wait_for_quiet(engine, max_foreign, quiet_timeout)
                    before = read_rss_kb(engine.pid)
                    batch, foreign, prompt_tokens = measure_rep(engine, cell, rep_index)
                    if foreign["mean"] > max_foreign and len(entry["reps"]) <= rep_index:
                        print(f"      {cell.name} повтор {rep_index + 1} отброшен: "
                              f"{foreign['mean']:.1f}%", flush=True)
                        continue
                    entry["prompt_tokens"] = max(entry["prompt_tokens"], prompt_tokens)
                    entry["rss"] = {"before_kb": before, "after_kb": read_rss_kb(engine.pid)}
                    entry["reps"].append({
                        "rep": rep_index,
                        "requests": [asdict(sample) for sample in batch],
                        "foreign_load": foreign,
                    })
                time.sleep(PAUSE_BETWEEN_REPS_S)
        server_log = log_path.read_text(errors="replace")
    interesting = [
        line
        for line in server_log.splitlines()
        if any(marker in line for marker in ("n_ctx", "KV", "kv cache", "n_slots", "type_k", "type_v"))
    ]
    written = []
    for cell in cells:
        entry = state[cell.name]
        payload = {
            "row": row.name,
            "row_title": row.title,
            "cell": cell.name,
            "engine": row.engine,
            "engine_version": version,
            "model": row.model,
            "model_bytes": (MODELS / row.model).stat().st_size,
            "server_args": list(row.server_args),
            "prompt_file": cell.prompt,
            "prompt_tokens": entry["prompt_tokens"],
            "n_predict": cell.n_predict,
            "concurrency": cell.concurrency,
            "cache_prompt": cell.cache_prompt,
            "started_at": started,
            "reps": len(entry["reps"]),
            "attempts": entry["attempts"],
            "rss": entry["rss"],
            "samples": entry["reps"],
            "server_log": interesting,
            "interleaved": True,
            "session": os.environ.get("HW7_SESSION", ""),
        }
        out_path = out_dir / f"{row.name}__{cell.name}.json"
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
        written.append(out_path)
    return written


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", required=True, help="stack configuration name")
    parser.add_argument("--cells", default="", help="comma separated cell names, empty means all")
    parser.add_argument("--session", default="", help="label attached to the record for traceability")
    parser.add_argument("--reps", type=int, default=5, help="repeats per cell")
    parser.add_argument("--interleave", action="store_true",
                        help="measure the given cells in block order on one server")
    parser.add_argument("--out", default=str(RAW_DIR), help="raw output directory")
    parser.add_argument("--max-foreign", type=float, default=20.0,
                        help="discard a repetition when foreign CPU load exceeds this percent")
    parser.add_argument("--quiet-timeout", type=float, default=900.0,
                        help="how long to wait for a quiet window before measuring anyway")
    parser.add_argument("--max-attempts", type=int, default=12,
                        help="give up on a cell after this many repetitions")
    args = parser.parse_args()

    row = row_by_name(args.row)
    cells = (
        [cell_by_name(name) for name in args.cells.split(",") if name]
        if args.cells
        else list(CELLS)
    )
    if args.session:
        os.environ["HW7_SESSION"] = args.session
    if args.interleave and len(cells) > 1:
        print(f"[{datetime.now():%H:%M:%S}] {row.name} / interleaved", flush=True)
        written = run_row_interleaved(row, cells, args.reps, Path(args.out),
                                      args.max_foreign, args.max_attempts,
                                      args.quiet_timeout)
        for path in written:
            print(f"[{datetime.now():%H:%M:%S}] wrote {path}", flush=True)
        return
    for cell in cells:
        print(f"[{datetime.now():%H:%M:%S}] {row.name} / {cell.name}", flush=True)
        path = run_cell(row, cell, args.reps, Path(args.out),
                        args.max_foreign, args.max_attempts, args.quiet_timeout)
        print(f"[{datetime.now():%H:%M:%S}] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
