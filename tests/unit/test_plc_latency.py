import threading
import time
import unittest
from unittest.mock import patch

from intrusion_detection.alerts.plc import PlcLink


CONFIG = {
    "enabled": True, "host": "unused", "port": 0,
    "device": "D", "address": 100, "watchdog_ms": 10,
}


def wait_for(predicate):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.001)
    return False


class PlcLatencyTest(unittest.TestCase):
    def test_inflight_change_and_watchdog_do_not_duplicate_samples(self):
        entered = threading.Event()
        release = threading.Event()
        writes = []

        class Client:
            def __init__(self, *args):
                pass

            def write_words(self, device, address, words, **kwargs):
                writes.append(words[0])
                if words[0] == 1:
                    entered.set()
                    release.wait(2)

            def close(self):
                pass

        with patch("intrusion_detection.alerts.plc.SlmpClient", Client):
            link = PlcLink(CONFIG)
            try:
                self.assertTrue(wait_for(lambda: bool(writes)))
                self.assertEqual(link.latency_snapshot()["metrics"], {})
                link.set_word(1)
                self.assertTrue(entered.wait(1))
                link.set_word(2)
                release.set()
                self.assertTrue(wait_for(lambda: link.latency_snapshot()["last_revision"] == 2))
                self.assertTrue(wait_for(lambda: writes.count(2) >= 2))
                snapshot = link.latency_snapshot()
                self.assertEqual(snapshot["last_word"], 2)
                for metric in ("queue_ms", "transaction_ms", "command_ms"):
                    self.assertEqual(snapshot["metrics"][metric]["count"], 2)
                    self.assertGreaterEqual(snapshot["metrics"][metric]["max_ms"], 0)
                self.assertEqual(writes[:3], [0, 1, 2])
            finally:
                release.set()
                link.shutdown()

    def test_failed_write_is_not_sampled_and_retry_is(self):
        failed = threading.Event()
        writes = []

        class Client:
            def __init__(self, *args):
                pass

            def write_words(self, device, address, words, **kwargs):
                writes.append(words[0])
                if words[0] == 1 and writes.count(1) == 1:
                    failed.set()
                    raise OSError("failed")

            def close(self):
                pass

        with patch("intrusion_detection.alerts.plc.SlmpClient", Client):
            link = PlcLink(CONFIG)
            try:
                self.assertTrue(wait_for(lambda: bool(writes)))
                link.set_word(1)
                self.assertTrue(failed.wait(1))
                self.assertEqual(link.latency_snapshot()["metrics"], {})
                self.assertTrue(wait_for(lambda: link.latency_snapshot()["last_revision"] == 1))
                self.assertEqual(link.latency_snapshot()["metrics"]["command_ms"]["count"], 1)
            finally:
                link.shutdown()

    def test_samples_are_bounded(self):
        class Client:
            def __init__(self, *args):
                pass

            def write_words(self, device, address, words, **kwargs):
                pass

            def close(self):
                pass

        with patch("intrusion_detection.alerts.plc.SlmpClient", Client):
            link = PlcLink({**CONFIG, "watchdog_ms": 0})
            try:
                for revision in range(1, 261):
                    link.set_word(revision)
                    self.assertTrue(wait_for(lambda: link.latency_snapshot()["last_revision"] == revision))
                snapshot = link.latency_snapshot()
                self.assertEqual(snapshot["last_word"], 260)
                for summary in snapshot["metrics"].values():
                    self.assertEqual(summary["count"], 256)
                    self.assertLessEqual(summary["p50_ms"], summary["p95_ms"])
                    self.assertLessEqual(summary["p95_ms"], summary["max_ms"])
            finally:
                link.shutdown()
