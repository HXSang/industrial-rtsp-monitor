import time
import unittest

import numpy as np

from intrusion_detection.vision.inference import SharedDetector, boxes_from_output, to_normalized


class _Det:
    def __init__(self, xyxy, confidence):
        self.xyxy = np.array(xyxy, dtype=np.float32)
        self.confidence = np.array(confidence, dtype=np.float32)


class InferenceParseTest(unittest.TestCase):
    def test_threshold_and_normalize(self):
        boxes = boxes_from_output(_Det([[10, 20, 110, 220], [1, 1, 2, 2]], [0.9, 0.1]), 0.5)
        self.assertEqual(len(boxes), 1)
        norm = to_normalized(boxes, 200, 400)
        self.assertAlmostEqual(norm[0][0], 0.05)
        self.assertAlmostEqual(norm[0][3], 0.55)

    def test_drops_non_person_class(self):
        class _Box:
            xyxy = np.array([[1, 1, 2, 2], [3, 3, 4, 4]], dtype=np.float32)
            conf = np.array([0.9, 0.9], dtype=np.float32)
            cls = np.array([2, 0], dtype=np.float32)

        class _Out:
            boxes = _Box()

        boxes = boxes_from_output(_Out(), 0.5)
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(boxes[0][0], 3.0)


class SharedDetectorTest(unittest.TestCase):
    def test_submit_stores_result_for_that_key(self):
        class Dummy:
            def predict(self, images, threshold=0.0):
                class Out:
                    xyxy = np.zeros((0, 4), dtype=np.float32)
                    confidence = np.zeros((0,), dtype=np.float32)
                return [Out() for _ in images]

        engine = SharedDetector()
        engine.set_detector(Dummy(), "rfdetr")
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        engine.submit(0, frame, 0.5, sequence=3, captured_at=0.0, full_frame=frame, full_size=(8, 8))
        deadline = time.monotonic() + 2
        result = None
        while time.monotonic() < deadline:
            result, _ = engine.snapshot(0)
            if result is not None:
                break
            time.sleep(0.01)
        engine.shutdown()
        self.assertIsNotNone(result)
        self.assertEqual(result["sequence"], 3)


if __name__ == "__main__":
    unittest.main()
