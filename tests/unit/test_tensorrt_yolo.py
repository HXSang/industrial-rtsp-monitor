import unittest
from unittest.mock import Mock, patch

import numpy as np

from intrusion_detection.vision.tensorrt_yolo import TensorRTYOLO, decode_person, letterbox


class TensorRTYOLODecodeTest(unittest.TestCase):
    def test_trace_is_opt_in_and_captures_only_one_batch(self):
        detector = TensorRTYOLO.__new__(TensorRTYOLO)
        detector._closed = False
        detector._trace_enabled = False
        detector._trace_calls = 0
        detector._trace_complete = False
        detector._trace = None
        detector._predict_impl = Mock(return_value=[[]])
        with patch('torch.profiler.profile') as profile:
            self.assertEqual(detector.predict([], .5), [[]])
            profile.assert_not_called()
            detector._trace_enabled = True
            for _ in range(80):
                self.assertEqual(detector.predict([], .5), [[]])
            profile.assert_called_once()
            profile.return_value.__enter__.assert_called_once()
            profile.return_value.__exit__.assert_called_once()
            self.assertTrue(detector._trace_complete)

    def test_letterbox_keeps_aspect(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        canvas, scale, pad_x, pad_y = letterbox(image, 640)
        self.assertEqual(canvas.shape, (640, 640, 3))
        self.assertAlmostEqual(scale, 640 / 200)
        self.assertEqual(pad_x, 0)

    def test_decode_person_only(self):
        pred = np.zeros((84, 4), dtype=np.float32)
        pred[0, 0] = 320
        pred[1, 0] = 320
        pred[2, 0] = 40
        pred[3, 0] = 40
        pred[4, 0] = 0.9
        pred[5, 0] = 0.95
        boxes = decode_person(pred, 1.0, 0, 0, 640, 640, 0.5)
        self.assertEqual(len(boxes), 1)
        self.assertGreater(boxes[0][4], 0.8)


if __name__ == "__main__":
    unittest.main()
