"""The measurement grid: cells, stack configurations and launch parameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
PROMPT_DIR = ROOT / "prompts"
RAW_DIR = ROOT / "results" / "raw"
RESULTS = ROOT / "results"

SHORT_PROMPT = "short.txt"
LONG_PROMPT = "long.txt"
WARMUP_PROMPT = "warmup.txt"

MODEL_Q4 = "Qwen3.5-2B-Q4_K_M.gguf"
MODEL_Q8 = "Qwen3.5-2B-Q8_0.gguf"

CTX_TOTAL = 12288
SLOTS = 3
THREADS = 8

LLAMA_COMMON = (
    "-c", str(CTX_TOTAL),
    "-np", str(SLOTS),
    "-t", str(THREADS),
    "-b", "2048",
    "-ub", "512",
    "-fa", "on",
)


@dataclass(frozen=True)
class Cell:
    """One point of the grid.

    Every cell differs from the base point in exactly one knob, so a difference
    in the results belongs to that knob alone.
    """

    name: str
    prompt: str
    n_predict: int
    concurrency: int = 1
    cache_prompt: bool = True
    role: str = "axis"


@dataclass(frozen=True)
class Row:
    """One configuration of the serving stack, measured over the whole grid."""

    name: str
    engine: str
    model: str
    server_args: tuple[str, ...]
    title: str


CELLS: tuple[Cell, ...] = (
    Cell("base", SHORT_PROMPT, 128, cache_prompt=False, role="base"),
    Cell("long_in", LONG_PROMPT, 128, cache_prompt=False),
    Cell("long_out", SHORT_PROMPT, 512, cache_prompt=False),
    Cell("conc_2", SHORT_PROMPT, 128, concurrency=2, cache_prompt=False),
    Cell("conc_3", SHORT_PROMPT, 128, concurrency=3, cache_prompt=False),
    Cell("long_in_cached", LONG_PROMPT, 128, cache_prompt=True, role="cache"),
    Cell("base_control", SHORT_PROMPT, 128, cache_prompt=False, role="control"),
)

ROWS: tuple[Row, ...] = (
    Row("llama-q4km", "llama-server", MODEL_Q4, LLAMA_COMMON,
        "llama-server, Q4_K_M, KV f16"),
    Row("llama-q4km-kv8", "llama-server", MODEL_Q4,
        LLAMA_COMMON + ("-ctk", "q8_0", "-ctv", "q8_0"),
        "llama-server, Q4_K_M, KV q8_0"),
    Row("ollama-q4km", "ollama", MODEL_Q4, (),
        "Ollama, Q4_K_M"),
    Row("llama-q8km", "llama-server", MODEL_Q8, LLAMA_COMMON,
        "llama-server, Q8_0, KV f16"),
)

CELL_TITLES = {
    "base": "база",
    "long_in": "длинный вход",
    "long_out": "длинная генерация",
    "conc_2": "2 параллельно",
    "conc_3": "3 параллельно",
    "long_in_cached": "длинный вход, кеш промпта",
    "base_control": "база, повтор в конце",
}


def cell_by_name(name: str) -> Cell:
    """Look up a grid cell by name."""
    for cell in CELLS:
        if cell.name == name:
            return cell
    raise KeyError(f"unknown cell: {name}")


def row_by_name(name: str) -> Row:
    """Look up a stack configuration by name."""
    for row in ROWS:
        if row.name == name:
            return row
    raise KeyError(f"unknown row: {name}")
