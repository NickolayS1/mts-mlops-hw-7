"""Tests for the derived figures: interval width and throughput windows."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench.facts import paired_cross

try:
    from bench.figures import half_width, repetition_throughput, steady_requests
except ImportError:  # matplotlib не установлен, проверки графиков пропускаются
    half_width = repetition_throughput = steady_requests = None


def build_rep(index: int, requests: list[dict]) -> dict:
    return {"rep": index, "requests": requests}


def build_request(start: float, total: float, tokens: int = 128) -> dict:
    return {
        "ttft_s": 1.0,
        "total_s": total,
        "output_tokens": tokens,
        "started_at": start,
        "finished_at": start + total,
    }


@unittest.skipIf(half_width is None, "matplotlib не установлен")
class HalfWidthTest(unittest.TestCase):
    def test_single_value_has_no_interval(self) -> None:
        self.assertEqual(half_width([5.0]), 0.0)

    def test_tight_sample_gives_a_narrow_interval(self) -> None:
        self.assertLess(half_width([16.0, 16.5, 17.0, 16.2, 16.8]), 1.0)

    def test_wide_sample_gives_a_wide_interval(self) -> None:
        self.assertGreater(half_width([8.8, 16.9, 16.6, 12.5, 16.3]), 3.0)


@unittest.skipIf(steady_requests is None, "matplotlib не установлен")
class SteadyRequestsTest(unittest.TestCase):
    def test_cold_repetition_is_dropped_for_the_cache_cell(self) -> None:
        record = {
            "cell": "long_in_cached",
            "samples": [
                build_rep(0, [build_request(0.0, 20.0)]),
                build_rep(1, [build_request(0.0, 11.0)]),
            ],
        }
        kept = steady_requests(record)
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(kept[0]["total_s"], 11.0)

    def test_other_cells_keep_every_repetition(self) -> None:
        record = {
            "cell": "long_in",
            "samples": [
                build_rep(0, [build_request(0.0, 20.0)]),
                build_rep(1, [build_request(0.0, 11.0)]),
            ],
        }
        self.assertEqual(len(steady_requests(record)), 2)


@unittest.skipIf(repetition_throughput is None, "matplotlib не установлен")
class RepetitionThroughputTest(unittest.TestCase):
    def test_window_is_the_burst_not_the_gap_between_bursts(self) -> None:
        record = {
            "samples": [
                build_rep(0, [build_request(0.0, 16.0, tokens=128)]),
                build_rep(1, [build_request(1000.0, 16.0, tokens=128)]),
            ]
        }
        self.assertAlmostEqual(repetition_throughput(record), 8.0)

    def test_two_parallel_requests_share_one_window(self) -> None:
        record = {
            "samples": [
                build_rep(0, [build_request(0.0, 16.0), build_request(0.0, 16.0)]),
            ]
        }
        self.assertAlmostEqual(repetition_throughput(record), 16.0)

    def test_empty_record_reports_zero(self) -> None:
        self.assertEqual(repetition_throughput({"samples": []}), 0.0)


class PairedCrossTest(unittest.TestCase):
    def build_cross(self, folder, row, totals):
        payload = {"row": row, "samples": [
            {"rep": index, "requests": [
                {"total_s": value, "ttft_s": 1.0, "output_tokens": 128,
                 "started_at": 0.0, "finished_at": value}
            ]}
            for index, value in enumerate(totals)
        ]}
        (folder / f"{row}__cross.json").write_text(json.dumps(payload))

    def test_difference_is_taken_inside_a_round(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.build_cross(folder, "llama-q4km", [10.0, 20.0, 30.0])
            self.build_cross(folder, "llama-q8km", [12.0, 24.0, 36.0])
            paired = paired_cross(folder)
        entry = paired[("llama-q4km", "llama-q8km")]
        self.assertAlmostEqual(entry["median"], -4.0)
        self.assertEqual(entry["wins"], 3)
        self.assertEqual(entry["rounds"], 3)

    def test_equal_configurations_give_a_zero_difference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.build_cross(folder, "llama-q4km", [10.0, 20.0, 30.0])
            self.build_cross(folder, "ollama-q4km", [10.0, 20.0, 30.0])
            paired = paired_cross(folder)
        self.assertAlmostEqual(paired[("llama-q4km", "ollama-q4km")]["median"], 0.0)
        self.assertEqual(paired[("llama-q4km", "ollama-q4km")]["wins"], 0)


if __name__ == "__main__":
    unittest.main()
