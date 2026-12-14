"""Postprocess without pre-NMS top-k; CPU tensors, no camera or PLC."""
import unittest

import torch

from intrusion_detection.gpu_pipeline.nms_batch import decode_person_batch


class NmsBatchTest(unittest.TestCase):
    def test_more_than_fifty_candidates_survive(self):
        pred = torch.zeros((1, 5, 60))
        pred[0, 0] = torch.arange(60) * 10 + 5
        pred[0, 1] = 5
        pred[0, 2:4] = 2
        pred[0, 4] = .9
        result = decode_person_batch(pred, [(1, 0, 0, 1000, 100)], .5)
        self.assertEqual(len(result[0]), 60)

    def test_confidence_nms_and_remap(self):
        pred = torch.tensor([[[20., 20., 60.], [20., 20., 60.],
                              [8., 8., 8.], [8., 8., 8.], [.9, .8, .1]]])
        result = decode_person_batch(pred, [(2, 4, 4, 100, 100)], .5)
        self.assertEqual(len(result[0]), 1)
        self.assertEqual(result[0][0][:4], [6., 6., 10., 10.])
        self.assertAlmostEqual(result[0][0][4], .9, places=5)

    def test_batch_keeps_overlapping_boxes_in_separate_images(self):
        pred = torch.tensor([[[10.], [10.], [4.], [4.], [.9]]]).repeat(2, 1, 1)
        meta = [(1, 0, 0, 100, 100)] * 2
        result = decode_person_batch(pred, meta, .5)
        self.assertEqual([len(boxes) for boxes in result], [1, 1])
        pred[:, 4] = .1
        self.assertEqual(decode_person_batch(pred, meta, .5), [[], []])
        self.assertEqual(decode_person_batch(pred[:1], meta[:1], .5), [[]])
