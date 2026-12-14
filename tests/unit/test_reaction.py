"""Correlated STOP request timing using a fake PLC transport only."""
import threading
import time
import unittest
from unittest.mock import patch

from intrusion_detection.alerts.plc import PlcLink
from intrusion_detection.vision.inference import SharedDetector

CFG = {"enabled": True, "host": "unused", "port": 0, "device": "D", "address": 1, "watchdog_ms": 10}


def wait(predicate):
    deadline = time.perf_counter() + 2
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(.002)
    return False


class ReactionTest(unittest.TestCase):
    def test_five_frames_and_watchdog(self):
        writes = []
        class Client:
            def __init__(self, *args): pass
            def write_words(self, device, address, words, **kwargs): writes.append(words[0])
            def close(self): pass
        with patch('intrusion_detection.alerts.plc.SlmpClient', Client):
            plc = PlcLink(CFG)
            engine = SharedDetector()
            try:
                engine.set_plc(plc)
                self.assertTrue(wait(lambda: bool(writes)))
                first = time.perf_counter()
                for seq in range(1, 6):
                    captured = first if seq == 1 else time.perf_counter()
                    job = (0, None, .5, captured, seq, captured, None, None, None, {}, engine._generation)
                    engine._commit_occupancy([(0, [], True, 1, job, [], [], 5, 1, False, seq)])
                samples = []
                self.assertTrue(wait(lambda: bool(samples.extend(plc.take_reaction_samples()) or samples)))
                self.assertEqual(len(samples), 1)
                self.assertEqual(samples[0]['sequence'], 1)
                self.assertEqual(samples[0]['revision'], 1)
                self.assertEqual(samples[0]['captured_at'], first)
                self.assertGreaterEqual(samples[0]['total_ms'], samples[0]['debounce_ms'])
                self.assertTrue(wait(lambda: writes.count(1) > 1))
                self.assertEqual(plc.take_reaction_samples(), [])
            finally:
                engine.shutdown(); plc.shutdown()

    def test_superseded_and_failed_not_sampled(self):
        entered, release = threading.Event(), threading.Event()
        class Client:
            def __init__(self, *args): pass
            def write_words(self, device, address, words, **kwargs):
                if words[0] == 1:
                    entered.set(); release.wait(1)
                if words[0] == 2:
                    raise OSError('offline')
            def close(self): pass
        with patch('intrusion_detection.alerts.plc.SlmpClient', Client):
            plc = PlcLink(CFG)
            try:
                t = time.perf_counter()
                trace = {0: dict(sequence=1, captured_at=t, first_detect_at=t, decision_at=t)}
                plc.set_word(1, metadata=trace)
                self.assertTrue(entered.wait(1))
                plc.set_word(2)
                release.set()
                self.assertTrue(wait(lambda: bool(plc.snapshot()[2])))
                self.assertEqual(plc.take_reaction_samples(), [])
            finally:
                release.set(); plc.shutdown()

    def test_empty_and_fault_reset_episode(self):
        engine = SharedDetector()
        try:
            def hit(seq, occupied):
                t = time.perf_counter()
                job = (0, None, .5, t, seq, t, None, None, None, {}, engine._generation)
                engine._commit_occupancy([(0, [], occupied, int(occupied), job, [], [], 5, 2, False, seq)])
            hit(1, True)
            hit(2, False)
            self.assertIn(0, engine._episodes)
            hit(3, False)
            self.assertEqual(engine._episodes, {})
            hit(4, True)
            with engine._lock:
                engine._fault_locked(0, 'test')
            self.assertEqual(engine._episodes, {})
        finally:
            engine.shutdown()
