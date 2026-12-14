"""Regression tests for reaction trace lifecycle, using fake transport only."""
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from intrusion_detection.alerts.plc import PlcLink
from intrusion_detection.vision.inference import SharedDetector

CFG = {"enabled": True, "host": "unused", "port": 0, "device": "D", "address": 1, "watchdog_ms": 0}


def trace(sequence=1):
    t = time.perf_counter()
    return dict(sequence=sequence, captured_at=t, first_detect_at=t, decision_at=t)


def wait(predicate):
    deadline = time.perf_counter() + 2
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(.002)
    return False


class ReactionRegressionTest(unittest.TestCase):
    def collect(self, plc, count):
        samples = []
        self.assertTrue(wait(lambda: (samples.extend(plc.take_reaction_samples()) or len(samples) >= count)))
        return samples

    def test_first_stop_after_failed_initial_write_and_retry(self):
        failed = threading.Event()
        attempts = []
        class Client:
            def __init__(self, *args): pass
            def close(self): pass
            def write_words(self, device, address, words, **kwargs):
                attempts.append(words[0])
                if len(attempts) <= 2:
                    failed.set()
                    raise OSError('temporary failure')
        with patch('intrusion_detection.alerts.plc.SlmpClient', Client):
            plc = PlcLink(CFG)
            try:
                self.assertTrue(failed.wait(1))
                item = trace()
                plc.set_word(1, {0: item})
                samples = self.collect(plc, 1)
                self.assertEqual(len(samples), 1)
                self.assertEqual(samples[0]['sequence'], 1)
                self.assertGreaterEqual(samples[0]['queue_ms'], 400)
                self.assertGreaterEqual(samples[0]['total_ms'], 900)
                self.assertGreaterEqual(attempts.count(1), 2)
            finally:
                plc.shutdown()

    def test_other_camera_changes_during_stop_write(self):
        entered, release = threading.Event(), threading.Event()
        class Client:
            def __init__(self, *args): pass
            def close(self): pass
            def write_words(self, device, address, words, **kwargs):
                if words[0] == 1:
                    entered.set(); release.wait(2)
        with patch('intrusion_detection.alerts.plc.SlmpClient', Client):
            plc = PlcLink(CFG)
            try:
                plc.set_word(1, {0: trace(11)})
                self.assertTrue(entered.wait(1))
                plc.set_word(3, {1: trace(22)})
                release.set()
                samples = self.collect(plc, 2)
                self.assertEqual(sorted((s['pane'], s['sequence']) for s in samples), [(0, 11), (1, 22)])
                self.assertTrue(wait(lambda: plc.snapshot()[1] is not None and not plc._pending))
                self.assertEqual(plc.take_reaction_samples(), [])
            finally:
                release.set(); plc.shutdown()

    def test_multiple_requests_before_first_write_keep_original_enqueue(self):
        # Delay starting the worker so both requests are merged into one write.
        with patch.object(threading.Thread, 'start'):
            plc = PlcLink(CFG)
        first, second = trace(11), trace(22)
        plc.set_word(1, {0: first})
        enqueued = plc._trace[0]['enqueued_at']
        plc.set_word(3, {1: second})
        class Client:
            def __init__(self, *args): pass
            def close(self): pass
            def write_words(self, *args, **kwargs): pass
        with patch('intrusion_detection.alerts.plc.SlmpClient', Client):
            plc.thread.start()
            try:
                samples = sorted(self.collect(plc, 2), key=lambda s: s['pane'])
                self.assertEqual([s['revision'] for s in samples], [2, 2])
                self.assertEqual([s['request_revision'] for s in samples], [1, 2])
                self.assertEqual(samples[0]['enqueued_at'], enqueued)
                for sample in samples:
                    parts = ('first_detect_ms', 'debounce_ms', 'decision_to_enqueue_ms', 'queue_ms', 'transaction_ms')
                    self.assertAlmostEqual(sum(sample[k] for k in parts), sample['total_ms'], places=5)
            finally:
                plc.shutdown()

    def test_old_ack_cannot_consume_new_episode_same_bit(self):
        entered, release = threading.Event(), threading.Event()
        calls = []
        class Client:
            def __init__(self, *args): pass
            def close(self): pass
            def write_words(self, device, address, words, **kwargs):
                calls.append(words[0])
                if words[0] == 1 and not entered.is_set():
                    entered.set(); release.wait(2)
        with patch('intrusion_detection.alerts.plc.SlmpClient', Client):
            plc = PlcLink(CFG)
            try:
                plc.set_word(1, {0: trace(1)})
                self.assertTrue(entered.wait(1))
                plc.set_word(0)
                plc.set_word(1, {0: trace(2)})
                release.set()
                samples = self.collect(plc, 1)
                self.assertEqual([s['sequence'] for s in samples], [2])
                self.assertEqual(samples[0]['revision'], 3)
                self.assertEqual(calls.count(1), 2)
            finally:
                release.set(); plc.shutdown()

    def test_empty_frame_preserves_debounce_episode_and_pending_stop(self):
        entered, release = threading.Event(), threading.Event()
        class Client:
            def __init__(self, *args): pass
            def close(self): pass
            def write_words(self, device, address, words, **kwargs):
                if words[0] == 1:
                    entered.set(); release.wait(2)
        with patch('intrusion_detection.alerts.plc.SlmpClient', Client):
            plc, engine = PlcLink(CFG), SharedDetector()
            engine.set_plc(plc)
            try:
                def hit(seq, occupied):
                    t = time.perf_counter()
                    job = (0, None, .5, t, seq, t, None, None, None, {}, engine._generation)
                    engine._commit_occupancy([(0, [], occupied, int(occupied), job, [], [], 3, 2, False, seq)])
                for seq, occupied in enumerate([True, True, False, True], 1):
                    hit(seq, occupied)
                self.assertTrue(engine.occupancy[0]['alert'])
                self.assertTrue(entered.wait(1))
                hit(5, False)
                self.assertTrue(engine.occupancy[0]['alert'])
                release.set()
                sample = self.collect(plc, 1)[0]
                self.assertEqual(sample['sequence'], 1)
                hit(6, False)
                self.assertFalse(engine.occupancy[0]['alert'])
                self.assertEqual(engine._episodes, {})
            finally:
                release.set(); engine.shutdown(); plc.shutdown()

    def test_log_open_failure_retains_samples_and_retry_writes_once(self):
        plc = PlcLink(dict(CFG, enabled=False))
        try:
            sample = trace()
            with plc._lock:
                plc._samples.append(sample)
            with tempfile.TemporaryDirectory() as root:
                path = Path(root) / 'reaction.jsonl'
                with patch.object(Path, 'open', side_effect=PermissionError('locked')):
                    with self.assertRaises(OSError):
                        plc.write_reaction_samples(path)
                self.assertEqual(list(plc._samples), [sample])
                self.assertEqual(plc.write_reaction_samples(path), [sample])
                self.assertEqual(plc.write_reaction_samples(path), [])
                self.assertEqual([json.loads(s) for s in path.read_text().splitlines()], [sample])
        finally:
            plc.shutdown()

    def test_partial_log_append_is_rolled_back_before_retry(self):
        plc = PlcLink(dict(CFG, enabled=False))
        try:
            sample = trace()
            plc._samples.append(sample)
            with tempfile.TemporaryDirectory() as root:
                path = Path(root) / 'reaction.jsonl'
                path.write_bytes(b'{"existing":true}\n')
                real_open = Path.open
                class BrokenAppend:
                    def __enter__(self):
                        self.file = real_open(path, 'a+b')
                        return self
                    def __exit__(self, *args): self.file.close()
                    def tell(self): return self.file.tell()
                    def seek(self, offset): return self.file.seek(offset)
                    def truncate(self): return self.file.truncate()
                    def write(self, payload):
                        self.file.write(payload[:10]); self.file.flush()
                        raise OSError('disk error')
                with patch.object(Path, 'open', return_value=BrokenAppend()):
                    with self.assertRaises(OSError):
                        plc.write_reaction_samples(path)
                self.assertEqual(path.read_bytes(), b'{"existing":true}\n')
                self.assertEqual(list(plc._samples), [sample])
                plc.write_reaction_samples(path)
                rows = [json.loads(s) for s in path.read_text().splitlines()]
                self.assertEqual(rows, [{'existing': True}, sample])
        finally:
            plc.shutdown()
