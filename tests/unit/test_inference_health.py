"""P0 fault handling without cameras, CUDA or a physical PLC."""

import threading
import time
import unittest

import numpy as np

from intrusion_detection.vision.inference import SharedDetector


class FakePlc:
    def __init__(self):
        self.word = None

    def set_word(self, word, metadata=None):
        self.word = word


class InferenceHealthTest(unittest.TestCase):
    def setUp(self):
        self.engine = SharedDetector()
        self.addCleanup(self.engine.shutdown)
        self.plc = FakePlc()
        self.engine.set_plc(self.plc)
        self.engine.configure_monitoring([{}, {}], timeout_s=10.0)

    def hit(self, pane=0, seq=1, captured=None, generation=None, occupied=False):
        captured = time.perf_counter() if captured is None else captured
        generation = self.engine._generation if generation is None else generation
        job = (pane, None, 0.5, captured, seq, captured, None, None, None, {}, generation)
        return (pane, [], occupied, int(occupied), job, [], [], 1, 2, False, seq)

    def test_start_unknown_stops_only_configured_zones(self):
        self.assertEqual(self.plc.word, 3)
        self.assertTrue(self.engine.occupancy[0]["fault"])

    def test_recovery_requires_distinct_empty_frames(self):
        hit = self.hit(seq=1)
        self.engine._commit_occupancy([hit])
        self.assertEqual(self.plc.word, 3)
        self.engine._commit_occupancy([hit])
        self.assertEqual(self.plc.word, 3)
        self.engine._commit_occupancy([self.hit(seq=2)])
        self.assertEqual(self.plc.word, 2)

    def test_stale_result_cannot_clear_stop(self):
        self.engine._commit_occupancy([self.hit(seq=1, captured=time.perf_counter() - 20)])
        self.engine._commit_occupancy([self.hit(seq=2, captured=time.perf_counter() - 20)])
        self.assertEqual(self.plc.word, 3)
        self.assertEqual(self.engine.occupancy[0]["empty"], 0)

    def test_no_new_results_stops_even_without_ui(self):
        self.engine._commit_occupancy([self.hit(seq=1)])
        self.engine._commit_occupancy([self.hit(seq=2)])
        self.assertEqual(self.plc.word, 2)
        self.engine._check_freshness(time.perf_counter() + 11)
        self.assertEqual(self.plc.word, 3)

    def test_same_sequence_does_not_refresh_health(self):
        self.engine._commit_occupancy([self.hit(seq=1)])
        previous = self.engine._monitored[0]["last_valid"]
        self.engine._commit_occupancy([self.hit(seq=1, captured=previous + 1)])
        self.assertEqual(self.engine._monitored[0]["last_valid"], previous)

    def test_stop_rejects_inflight_old_generation(self):
        old_hit = self.hit(seq=2)
        self.engine.invalidate_sources()
        self.engine._commit_occupancy([old_hit])
        self.assertEqual(self.plc.word, 3)
        self.assertEqual(self.engine.occupancy[0]["empty"], 0)

    def test_bypass_is_explicit_and_unbypass_waits_for_new_data(self):
        self.engine.set_bypass(0, True)
        self.assertEqual(self.plc.word, 2)
        self.engine._check_freshness(time.perf_counter() + 11)
        self.assertEqual(self.plc.word, 2)
        self.engine.set_bypass(0, False)
        self.assertEqual(self.plc.word, 3)

    def test_exception_stops_without_empty_debounce_or_entry_event(self):
        self.engine._commit_occupancy([self.hit(seq=1)])
        self.engine._commit_occupancy([self.hit(seq=2)])
        self.assertEqual(self.plc.word, 2)
        called = threading.Event()

        class BrokenDetector:
            def predict(self, frames, conf=0.5):
                called.set()
                raise RuntimeError("test inference failure")

        self.engine.set_detector(BrokenDetector(), "engine")
        self.engine.submit(0, np.zeros((8, 8, 3), dtype=np.uint8), 0.5,
                           sequence=3, captured_at=time.perf_counter())
        self.assertTrue(called.wait(2))
        deadline = time.perf_counter() + 2
        while time.perf_counter() < deadline:
            with self.engine._lock:
                fault = self.engine.occupancy[0].get("fault", "")
            if "RuntimeError" in fault:
                break
            time.sleep(0.005)
        self.assertIn("RuntimeError", fault)
        self.assertEqual(self.plc.word, 3)
        self.assertEqual(self.engine.occupancy[0]["empty"], 0)
        self.assertEqual(self.engine.take_notes(), [])

    def test_short_batch_stops_instead_of_padding_empty(self):
        class ShortDetector:
            def predict(self, frames, conf=0.5):
                return []

        self.engine.set_detector(ShortDetector(), "engine")
        self.engine.submit(0, np.zeros((8, 8, 3), dtype=np.uint8), 0.5,
                           sequence=1, captured_at=time.perf_counter())
        deadline = time.perf_counter() + 2
        fault = ""
        while time.perf_counter() < deadline:
            with self.engine._lock:
                fault = self.engine.occupancy[0].get("fault", "")
            if "ValueError" in fault:
                break
            time.sleep(0.005)
        self.assertIn("ValueError", fault)
        self.assertEqual(self.plc.word, 3)
        result, _ = self.engine.snapshot(0)
        self.assertFalse(result["valid"])
        self.assertTrue(result["alert"])

    def test_invalid_timeout_is_rejected(self):
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.engine.configure_monitoring([{}], timeout_s=timeout)


if __name__ == "__main__":
    unittest.main()
