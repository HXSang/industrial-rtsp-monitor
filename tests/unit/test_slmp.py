import struct
import threading
import unittest
from unittest.mock import patch

from intrusion_detection.alerts.plc import PlcLink, occupancy_word
from intrusion_detection.alerts.slmp import parse_response, write_words_frame


class OccupancyWordTest(unittest.TestCase):
    def test_bits_and_bypass(self):
        states = [{"alert": True} for _ in range(8)]
        cameras = [{"bypass": False} for _ in range(8)]
        cameras[2]["bypass"] = True
        states[0]["alert"] = False
        word = occupancy_word(states, cameras)
        self.assertEqual(word & 1, 0)
        self.assertEqual(word & (1 << 1), 2)
        self.assertEqual(word & (1 << 2), 0)


class PlcPendingTest(unittest.TestCase):
    def test_idle_worker_wakes_for_update_and_shutdown(self):
        initial_write = threading.Event()
        release = threading.Event()
        updated_write = threading.Event()
        waiting = threading.Event()
        writes = []

        class WakeEvent:
            def __init__(self):
                self.event = threading.Event()

            def set(self):
                self.event.set()

            def clear(self):
                self.event.clear()

            def wait(self, timeout=None):
                waiting.set()
                return self.event.wait(timeout)

        class FakeClient:
            def __init__(self, *args):
                pass

            def write_words(self, device, address, words, **kwargs):
                writes.append(words[0])
                if len(writes) == 1:
                    initial_write.set()
                    release.wait(2)
                else:
                    updated_write.set()

            def close(self):
                pass

        config = {
            "enabled": True, "host": "unused", "port": 0,
            "device": "D", "address": 100, "watchdog_ms": 0,
        }
        with patch("intrusion_detection.alerts.plc.SlmpClient", FakeClient):
            link = PlcLink(config)
            try:
                self.assertTrue(initial_write.wait(1))
                link._wake = WakeEvent()
                release.set()
                self.assertTrue(waiting.wait(1), "worker did not enter idle wait")
                waiting.clear()
                link.set_word(1)
                self.assertTrue(updated_write.wait(1), "update did not wake worker")
                self.assertEqual(writes[:2], [0, 1])
                self.assertTrue(waiting.wait(1), "worker did not return to idle wait")
            finally:
                release.set()
                link.shutdown()
            self.assertFalse(link.thread.is_alive(), "shutdown did not wake worker")

    def test_updates_during_write_remain_pending(self):
        for updates in ((1,), (1, 0)):
            with self.subTest(updates=updates):
                entered = threading.Event()
                release = threading.Event()
                second_write = threading.Event()
                writes = []

                class FakeClient:
                    def __init__(self, *args):
                        pass

                    def write_words(self, device, address, words, **kwargs):
                        writes.append(words[0])
                        if len(writes) == 1:
                            entered.set()
                            release.wait(2)
                        else:
                            second_write.set()

                    def close(self):
                        pass

                config = {
                    "enabled": True, "host": "unused", "port": 0,
                    "device": "D", "address": 100, "watchdog_ms": 0,
                }
                with patch("intrusion_detection.alerts.plc.SlmpClient", FakeClient):
                    link = PlcLink(config)
                    try:
                        self.assertTrue(entered.wait(1), "initial write did not start")
                        for word in updates:
                            link.set_word(word)
                        release.set()
                        self.assertTrue(second_write.wait(1), "updated word was not written")
                        self.assertEqual(writes[:2], [0, updates[-1]])
                    finally:
                        release.set()
                        link.shutdown()
                        self.assertFalse(link.thread.is_alive())


class SlmpFrameTest(unittest.TestCase):
    def test_write_one_word_d100(self):
        frame = write_words_frame("D", 100, [0x00A5])
        self.assertEqual(frame[0], 0x50)
        self.assertEqual(frame[1], 0x00)
        length = struct.unpack_from("<H", frame, 7)[0]
        self.assertEqual(9 + length, len(frame))
        self.assertEqual(frame[11], 0x01)
        self.assertEqual(frame[12], 0x14)
        self.assertEqual(frame[-2], 0xA5)
        self.assertEqual(frame[-1], 0x00)

    def test_ok_response(self):
        # D000 + net/pc/io/st + length 2 + end 0000
        raw = bytes([0xD0, 0x00, 0, 0xFF, 0xFF, 0x03, 0x00, 0x02, 0x00, 0x00, 0x00])
        self.assertEqual(parse_response(raw), 0)


if __name__ == "__main__":
    unittest.main()
