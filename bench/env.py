"""Record the hardware and toolchain the measurements were taken on."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

from .config import ROWS, MODELS, PROMPT_DIR, RAW_DIR, RESULTS
from .engines import LLAMA_SERVER, OLLAMA_BIN


def sha256(path: Path) -> str:
    """Return the hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cpu_model() -> str:
    """Return the CPU model name reported by procfs."""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def mem_total_gib() -> float:
    """Return installed memory in gibibytes."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal"):
            return int(line.split()[1]) / 1024 / 1024
    return 0.0


def tool_version(command: list[str], pattern: str = "") -> str:
    """Return the version line a tool prints, or the first line matching a pattern."""
    if not Path(command[0]).exists():
        return "not installed"
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    text = ((result.stdout or "") + (result.stderr or "")).strip()
    if pattern:
        for line in text.splitlines():
            if pattern in line:
                return line.split(pattern, 1)[1].strip()
    return text.splitlines()[0] if text else "unknown"


def prompt_lengths() -> dict[str, tuple[int, int]]:
    """Read the measured prompt lengths out of the raw records.

    Ollama cannot switch the prompt cache off, so its prompts carry a one-line
    cache buster and are a few tokens longer. Both ends are reported rather than
    the maximum, so the difference stays visible.
    """
    seen: dict[str, list[int]] = {}
    for path in sorted(RAW_DIR.glob("*__*.json")):
        record = json.loads(path.read_text())
        if "prompt_file" not in record:
            continue
        key = "short" if record["prompt_file"] == "short.txt" else "long"
        seen.setdefault(key, []).append(record["prompt_tokens"])
    return {key: (min(values), max(values)) for key, values in seen.items()}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(RESULTS / "environment.md"))
    args = parser.parse_args()

    prompt_meta = prompt_lengths()

    lines = ["# Условия измерений", "", "## Железо", ""]
    lines += [
        f"- CPU: {cpu_model()}",
        f"- Потоков доступно: {len(os.sched_getaffinity(0))}",
        f"- RAM: {mem_total_gib():.1f} ГиБ",
        f"- ОС: {platform.platform()}",
        f"- Ядро: {platform.release()}",
        f"- Python: {platform.python_version()}",
        "",
        "## Движки",
        "",
        f"- llama.cpp: {tool_version([str(LLAMA_SERVER), '--version'])}",
        f"- Ollama: {tool_version([str(OLLAMA_BIN), '--version'], 'client version is')}",
        "- версия llama.cpp взята у бинарника: в сырых записях `results/raw` поле "
        "`engine_version` у него пустое, потому что сервер не печатает версию "
        "в рабочий лог, а тогдашний код искал её там. Для новых прогонов исправлено",
        "",
        "## Файлы моделей",
        "",
        "| файл | размер, ГиБ | sha256 |",
        "|---|---|---|",
    ]
    for model in sorted(MODELS.glob("*.gguf")):
        lines.append(f"| {model.name} | {model.stat().st_size / 2**30:.2f} | `{sha256(model)}` |")
    lines += ["", "## Параметры запуска", ""]
    for row in ROWS:
        flags = " ".join(row.server_args) if row.server_args else \
            "задаются Ollama (num_ctx 4096 на слот, num_thread 8, NUM_PARALLEL 3, FLASH_ATTENTION 1)"
        lines.append(f"- `{row.name}` ({row.engine}): {flags}")
    lines.append("- общие для всех: контекст 12288 на сервер, 4096 на слот, "
                 "3 слота, 8 потоков, Flash Attention включён")

    if prompt_meta:
        lines += [
            "",
            "## Промпты",
            "",
            f"- короткий: {prompt_meta['short'][0]}–{prompt_meta['short'][1]} токенов",
            f"- длинный: {prompt_meta['long'][0]}–{prompt_meta['long'][1]} токенов",
            "- токены посчитаны самим движком (`prompt_n` в ответе)",
            "- верхняя граница — ряд Ollama: у него в промпт добавлена строка "
            "обхода кеша, потому что выключить кеш флагом нельзя",
        ]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
