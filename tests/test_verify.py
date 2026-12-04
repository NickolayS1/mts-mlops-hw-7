"""Tests for the consistency checks that guard the raw measurements."""

from __future__ import annotations

import unittest

from bench.verify import check_concurrency_scales


def burst(start: float, count: int, span: float, tokens: int = 128) -> list[dict]:
    """Build `count` requests that start together and finish after `span`."""
    return [
        {
            "ttft_s": 1.0,
            "total_s": span,
            "output_tokens": tokens,
            "prompt_tokens": 95,
            "started_at": start,
            "finished_at": start + span,
        }
        for _ in range(count)
    ]


def record(cell: str, bursts: list[list[dict]]) -> dict:
    return {
        "row": "r",
        "cell": cell,
        "samples": [{"rep": index, "requests": requests}
                    for index, requests in enumerate(bursts)],
    }


class ConcurrencyScalesTest(unittest.TestCase):
    def test_batching_that_adds_nothing_is_not_flagged(self) -> None:
        records = [
            record("base", [burst(0.0, 1, 16.0)]),
            record("conc_3", [burst(0.0, 3, 36.0)]),
        ]
        self.assertEqual(check_concurrency_scales(records), [])

    def test_batching_that_wrecks_throughput_is_flagged(self) -> None:
        records = [
            record("base", [burst(0.0, 1, 16.0)]),
            record("conc_3", [burst(0.0, 3, 120.0)]),
        ]
        self.assertTrue(check_concurrency_scales(records))

    def test_repetitions_far_apart_do_not_fake_a_slow_burst(self) -> None:
        """An interleaved cell repeats over hours; the window must stay per burst."""
        records = [
            record("base", [burst(0.0, 1, 16.0), burst(3600.0, 1, 16.0)]),
            record("conc_3", [burst(0.0, 3, 36.0), burst(3600.0, 3, 36.0)]),
        ]
        self.assertEqual(check_concurrency_scales(records), [])


if __name__ == "__main__":
    unittest.main()
