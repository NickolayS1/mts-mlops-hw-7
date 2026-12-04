"""Tests for the aggregation that turns raw samples into the report table."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench.table import (
    aggregate_window,
    load_records,
    percentile,
    request_metrics,
    summarize,
)


class PercentileTest(unittest.TestCase):
    def test_single_value(self) -> None:
        self.assertEqual(percentile([7.0], 95), 7.0)

    def test_median_of_even_sample_interpolates(self) -> None:
        self.assertAlmostEqual(percentile([1.0, 2.0, 3.0, 4.0], 50), 2.5)

    def test_p95_of_ten_points_sits_near_the_top(self) -> None:
        values = [float(i) for i in range(1, 11)]
        self.assertAlmostEqual(percentile(values, 95), 9.55)

    def test_empty_sample_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 50)


class RequestMetricsTest(unittest.TestCase):
    def test_tpot_excludes_the_first_token(self) -> None:
        sample = {"ttft_s": 1.0, "total_s": 5.0, "output_tokens": 5, "prompt_tokens": 100}
        metrics = request_metrics(sample)
        self.assertAlmostEqual(metrics["tpot"], 4.0 / 4)

    def test_single_token_does_not_divide_by_zero(self) -> None:
        sample = {"ttft_s": 1.0, "total_s": 2.0, "output_tokens": 1, "prompt_tokens": 10}
        metrics = request_metrics(sample)
        self.assertAlmostEqual(metrics["tpot"], 1.0)

    def test_throughput_matches_tokens_over_wall_clock(self) -> None:
        sample = {"ttft_s": 0.5, "total_s": 4.0, "output_tokens": 128, "prompt_tokens": 95}
        self.assertAlmostEqual(request_metrics(sample)["tok_s"], 32.0)

    def test_latency_identity_holds(self) -> None:
        sample = {"ttft_s": 2.0, "total_s": 14.0, "output_tokens": 128, "prompt_tokens": 95}
        metrics = request_metrics(sample)
        reconstructed = metrics["ttft"] + metrics["tpot"] * (sample["output_tokens"] - 1)
        self.assertAlmostEqual(reconstructed, metrics["total"], places=6)


class WindowTest(unittest.TestCase):
    def make_request(self, start: float, end: float, tokens: int) -> dict:
        return {"started_at": start, "finished_at": end, "output_tokens": tokens,
                "ttft_s": 0.1, "total_s": end - start, "prompt_tokens": 95}

    def test_throughput_uses_the_shared_window(self) -> None:
        record = {"samples": [{"rep": 0, "requests": [
            self.make_request(0.0, 10.0, 128),
            self.make_request(0.0, 10.0, 128),
        ]}]}
        window = aggregate_window(record)[0]
        self.assertAlmostEqual(window["span_s"], 10.0)
        self.assertAlmostEqual(window["tok_s"], 25.6)

    def test_staggered_requests_measure_the_union_of_intervals(self) -> None:
        record = {"samples": [{"rep": 0, "requests": [
            self.make_request(0.0, 5.0, 100),
            self.make_request(3.0, 9.0, 100),
        ]}]}
        window = aggregate_window(record)[0]
        self.assertAlmostEqual(window["span_s"], 9.0)


class SummarizeTest(unittest.TestCase):
    def build_record(self) -> dict:
        requests = []
        for rep, ttft in enumerate((10.0, 1.0, 1.0)):
            requests.append({"rep": rep, "requests": [{
                "ttft_s": ttft,
                "total_s": ttft + 9.0,
                "output_tokens": 128,
                "prompt_tokens": 95,
                "started_at": float(rep),
                "finished_at": float(rep) + ttft + 9.0,
                "server_prompt_ms": 900.0,
                "server_predict_ms": 8000.0,
            }]})
        return {
            "row": "llama-q4km",
            "row_title": "llama-server, Q4_K_M, KV f16",
            "cell": "long_in",
            "engine": "llama-server",
            "engine_version": "1.0.0-dev",
            "model": "m.gguf",
            "concurrency": 1,
            "n_predict": 128,
            "prompt_tokens": 2236,
            "reps": 3,
            "rss": {"after_kb": {"VmRSS": 2171000, "VmHWM": 2171000}},
            "samples": requests,
        }

    def test_cold_and_warm_repetitions_are_separated(self) -> None:
        summary = summarize(self.build_record())
        self.assertAlmostEqual(summary["cold_ttft"], 10.0)
        self.assertAlmostEqual(summary["warm_ttft"], 1.0)

    def test_median_ignores_the_single_cold_outlier(self) -> None:
        summary = summarize(self.build_record())
        self.assertAlmostEqual(summary["ttft_median"], 1.0)
        self.assertAlmostEqual(summary["ttft_mean"], 4.0)

    def test_every_request_is_counted(self) -> None:
        summary = summarize(self.build_record())
        self.assertEqual(summary["n_requests"], 3)

    def test_rss_is_reported_in_mebibytes(self) -> None:
        summary = summarize(self.build_record())
        self.assertAlmostEqual(summary["rss_after_mb"], 2171000 / 1024)


class LoadRecordsTest(unittest.TestCase):
    def test_memory_snapshot_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "row__base.json").write_text(json.dumps({"cell": "base", "samples": []}))
            (root / "row__memory.json").write_text(json.dumps({"snapshots": []}))
            records = load_records(root)
        self.assertEqual([record["cell"] for record in records], ["base"])


if __name__ == "__main__":
    unittest.main()
