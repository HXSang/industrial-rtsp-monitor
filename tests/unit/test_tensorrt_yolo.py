import unittest

import numpy as np

from intrusion_detection.vision.tensorrt_yolo import decode_person, letterbox


class TensorRTYOLODecodeTest(unittest.TestCase):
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
