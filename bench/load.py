"""Sample how much CPU goes to processes outside the engine being measured.

The host runs other containers, so a cell measured while something else hogs the
cores is not comparable with the rest of the grid. Every repetition records the
share of CPU that went to foreign processes, and the analysis can drop or re-run
the affected ones.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path


def _jiffies(pid: int) -> int:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return 0
    return int(fields[11]) + int(fields[12])


def _busy_jiffies() -> int:
    fields = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    idle = fields[3] + fields[4]
    return sum(fields) - idle


class ForeignLoad:
    """Track the CPU share of everything except the measured process tree."""

    def __init__(self, root_pid: int, own_pids: list[int], interval: float = 0.25):
        self.root_pid = root_pid
        self.own_pids = list(own_pids)
        self.interval = interval
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def set_pids(self, pids: list[int]) -> None:
        """Update the set of processes that belong to the measurement."""
        self.own_pids = list(pids)

    def _own_jiffies(self) -> int:
        return sum(_jiffies(pid) for pid in self.own_pids)

    def _run(self) -> None:
        last_total = _busy_jiffies()
        last_own = self._own_jiffies()
        last_time = time.perf_counter()
        while not self._stop.wait(self.interval):
            now = time.perf_counter()
            total = _busy_jiffies()
            own = self._own_jiffies()
            elapsed = max(now - last_time, 1e-6)
            capacity = elapsed * 100 * len(_cpu_ids())
            foreign = (total - last_total) - (own - last_own)
            self.samples.append(max(foreign, 0) / capacity * 100)
            last_total, last_own, last_time = total, own, now

    def __enter__(self) -> "ForeignLoad":
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def take(self) -> dict[str, float]:
        """Drain the samples collected so far and return their summary."""
        samples, self.samples = self.samples, []
        if not samples:
            return {"mean": 0.0, "max": 0.0, "n": 0}
        return {
            "mean": sum(samples) / len(samples),
            "max": max(samples),
            "n": len(samples),
        }


def _cpu_ids() -> list[int]:
    ids = []
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and line[3:4].isdigit():
            ids.append(int(line[3:].split()[0]))
    return ids


def foreign_share(own_pids: list[int], window_s: float = 2.0) -> float:
    """Return the percentage of all cores that ran work outside `own_pids`."""
    ids = _cpu_ids()
    first_total = _busy_jiffies()
    first_own = sum(_jiffies(pid) for pid in own_pids)
    started = time.perf_counter()
    time.sleep(window_s)
    elapsed = max(time.perf_counter() - started, 1e-6)
    total = _busy_jiffies() - first_total
    own = sum(_jiffies(pid) for pid in own_pids) - first_own
    capacity = elapsed * 100 * len(ids)
    return max(total - own, 0) / capacity * 100
