import threading
import time
import unittest

import numpy as np

from intrusion_detection.core.runtime_config import camera_defaults
from intrusion_detection.vision.inference import SharedDetector


class Stream:
    def __init__(self):
        self.seq = 1
        self.frame = np.full((8, 8, 3), 11, dtype=np.uint8)

    def latest(self):
        return self.seq, self.frame, time.perf_counter()


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.engine = SharedDetector()
        self.addCleanup(self.engine.shutdown)
        self.stream = Stream()
        self.cam = camera_defaults()
        self.cam["detect_fps"] = 10

    def register(self):
        self.engine.configure_sources({0: self.stream}, [self.cam], [[]], [[]])

    def test_rate_limit_duplicate_and_latest(self):
        self.register()
        with self.engine._lock:
            first = self.engine._schedule_locked(10.0)
            self.assertEqual(len(first), 1)
            entry = self.engine._sources[0]
            entry["sequence"] = 1
            entry["next_at"] = 10.1
            self.assertEqual(self.engine._schedule_locked(10.2), {})
            self.stream.seq = 9
            self.assertEqual(self.engine._schedule_locked(10.05), {})
            jobs = self.engine._schedule_locked(10.11)
            self.assertEqual(next(iter(jobs.values()))[3], 9)

    def test_backend_without_ui_keeps_exact_inferred_frame(self):
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        class Detector:
            def predict(self, frames, conf=0.5):
                entered.set()
                release.wait(2)
                return [[[1, 1, 6, 6, 0.9]] for _ in frames]

        self.engine.configure_monitoring([self.cam])
        self.register()
        self.engine.set_detector(Detector(), "engine")
        self.assertTrue(entered.wait(2))
        self.stream.frame = np.full((8, 8, 3), 99, dtype=np.uint8)
        # No new sequence: backend must not infer it a second time.
        release.set()
        deadline = time.perf_counter() + 2
        result = None
        while time.perf_counter() < deadline:
            result, _ = self.engine.snapshot(0)
            if result and result.get("source_frame") is not None:
                break
            time.sleep(0.005)
        self.assertIsNotNone(result.get("source_frame"))
        self.assertEqual(result["sequence"], 1)
        self.assertTrue(np.all(result["source_frame"] == 11))
        metrics = self.engine.latency.snapshot()
        self.assertEqual(metrics["copy_frame_ms"]["count"], 1)
        self.assertEqual(metrics["frame_to_decision_ms"]["count"], 1)
        self.assertGreaterEqual(metrics["frame_to_decision_ms"]["max_ms"],
                                metrics["frame_age_ms"]["max_ms"])
        self.assertGreaterEqual(result["decision_at"], result["captured_at"])
        revision = self.engine.snapshot(0)[1]
        time.sleep(0.12)
        self.assertEqual(self.engine.snapshot(0)[1], revision)

    def test_shared_stream_is_one_job_with_independent_fps(self):
        slow = dict(self.cam, detect_fps=1, confidence=0.8)
        self.engine.configure_sources({0: self.stream, 1: self.stream},
                                      [self.cam, slow], [[], []], [[], []])
        with self.engine._lock:
            jobs = self.engine._schedule_locked(10)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(set(next(iter(jobs.values()))[8]), {0, 1})
            self.engine._sources[1]["next_at"] = 11
            jobs = self.engine._schedule_locked(10.2)
            self.assertEqual(set(next(iter(jobs.values()))[8]), {0})

    def test_source_stop_disarms_scheduler(self):
        self.register()
        self.engine.invalidate_sources()
        with self.engine._lock:
            self.assertEqual(self.engine._schedule_locked(time.perf_counter()), {})
