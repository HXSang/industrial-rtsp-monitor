import unittest
from pathlib import Path

from intrusion_detection.vision.model_registry import detect_kind


class ModelRegistryTest(unittest.TestCase):
    def test_detect_kind_from_suffix(self):
        self.assertEqual(detect_kind(Path("program/best.pth")), "rfdetr")
        self.assertEqual(detect_kind(Path("weights/person.pt")), "yolo")
        self.assertEqual(detect_kind(Path("export.onnx")), "onnx")
        self.assertEqual(detect_kind(Path("yolo11s.engine")), "engine")


if __name__ == "__main__":
    unittest.main()
