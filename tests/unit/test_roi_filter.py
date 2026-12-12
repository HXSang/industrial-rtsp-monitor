import unittest

import numpy as np

from intrusion_detection.zones.roi import (
    boxes_in_roi, crop_roi, remap_boxes, roi_bounds, update_occupancy,
)


class RoiFilterTest(unittest.TestCase):
    def test_center_inside_only(self):
        roi = [[[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]]
        inside = [0.3, 0.3, 0.5, 0.5, 0.9]
        outside = [0.0, 0.0, 0.1, 0.1, 0.9]
        kept = boxes_in_roi([inside, outside], roi)
        self.assertEqual(kept, [inside])

    def test_ignored_excludes(self):
        roi = [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]]
        ignored = [[[0.0, 0.0], [0.4, 0.0], [0.4, 0.4], [0.0, 0.4]]]
        box = [0.05, 0.05, 0.2, 0.2, 0.9]
        self.assertEqual(boxes_in_roi([box], roi, ignored), [])

    def test_no_roi_keeps_nothing(self):
        box = [0.1, 0.1, 0.2, 0.2, 0.9]
        self.assertEqual(boxes_in_roi([box], []), [])

    def test_crop_and_remap(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        roi = [[[0.25, 0.0], [0.75, 0.0], [0.75, 1.0], [0.25, 1.0]]]
        crop, origin, full = crop_roi(frame, roi, pad=0.0)
        self.assertEqual(origin, (50, 0))
        self.assertEqual(full, (200, 100))
        mapped = remap_boxes([[10, 10, 20, 20, 0.9]], origin, crop.shape[1::-1], full)
        self.assertAlmostEqual(mapped[0][0], 60 / 200)

    def test_occupancy_needs_person_frames(self):
        state = {"in": 0, "empty": 0, "alert": False}
        update_occupancy(state, True, 3, 2)
        self.assertFalse(state["alert"])
        update_occupancy(state, True, 3, 2)
        self.assertFalse(state["alert"])
        update_occupancy(state, True, 3, 2)
        self.assertTrue(state["alert"])

    def test_occupancy_empty_frames_before_clear(self):
        state = {"in": 3, "empty": 0, "alert": True}
        update_occupancy(state, False, 3, 2)
        self.assertTrue(state["alert"])
        self.assertEqual(state["in"], 3)
        update_occupancy(state, False, 3, 2)
        self.assertFalse(state["alert"])
        self.assertEqual(state["in"], 0)


if __name__ == "__main__":
    unittest.main()
