import unittest

from intrusion_detection.core.latency import LatencyStats


class LatencyStatsTest(unittest.TestCase):
    def test_percentiles_and_bounded_window(self):
        stats = LatencyStats(max_samples=4)
        for value in (100, 1, 2, 3, 4):
            stats.record(copy_ms=value)
        sample = stats.snapshot()["copy_ms"]
        self.assertEqual(sample, {"count": 4, "p50_ms": 2.5, "p95_ms": 4, "max_ms": 4})

    def test_invalid_samples_and_snapshot_isolation(self):
        stats = LatencyStats()
        stats.record(a=-1, b=float("nan"), c=float("inf"), d=0)
        self.assertEqual(set(stats.snapshot()), {"d"})
        sample = stats.snapshot()
        sample["d"]["max_ms"] = 99
        self.assertEqual(stats.snapshot()["d"]["max_ms"], 0)
