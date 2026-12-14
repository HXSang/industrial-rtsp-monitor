"""Postprocess without pre-NMS top-k; CPU tensors, no camera or PLC."""
import unittest

import torch

from intrusion_detection.gpu_pipeline.nms_batch import decode_person_batch


class NmsBatchTest(unittest.TestCase):
    def test_stage_timings_preserve_output_and_reset_empty_batch(self):
        stages = ("scores", "xyxy", "filter", "nms", "gather", "meta",
                  "remap", "pack", "d2h", "python")
        for n in (1, 2):
            for score in (.1, .9):
                pred = torch.tensor([[[10.], [10.], [4.], [4.], [score]]]).repeat(n, 1, 1)
                meta = [(1, 0, 0, 100, 100)] * n
                expected = decode_person_batch(pred, meta, .5)
                timings = {}
                actual = decode_person_batch(pred, meta, .5, timings=timings)
                self.assertEqual(actual, expected)
                self.assertEqual(timings['post_images'], n)
                self.assertEqual(timings['post_candidates'], n)
                self.assertEqual(timings['post_filtered'], n if score > .5 else 0)
                self.assertEqual(timings['post_kept'], sum(map(len, actual)))
                for stage in stages:
                    self.assertGreaterEqual(timings[f'post_{stage}_ms'], 0)
                self.assertEqual(decode_person_batch(pred[:0], [], .5, timings=timings), [])
                self.assertTrue(all(value == 0 for value in timings.values()))

    def test_mixed_metadata_clipping_fp16_and_input_unchanged(self):
        for dtype in (torch.float16, torch.float32):
            for n in (1, 3):
                with self.subTest(dtype=dtype, batch=n):
                    pred = torch.tensor([
                        [20., 20., -10., 100., 60.],
                        [20., 20., -10., 100., 60.],
                        [8., 8., 4., 8., 8.],
                        [8., 8., 4., 8., 8.],
                        [.9, .8, .7, .6, .1],
                    ], dtype=dtype).unsqueeze(0).repeat(n, 1, 1)
                    meta = [(2., 4., 4., 30., 40.)]
                    if n == 3:
                        pred[1, 4] = .1
                        meta += [(1., 0., 0., 100., 100.),
                                 (.5, 2., 6., 50., 60.)]
                    original = pred.clone()
                    result = decode_person_batch(pred, meta, .5)
                    torch.testing.assert_close(pred, original, rtol=0, atol=0)
                    expected_coords = [[6., 6., 10., 10.], [0., 0., 0., 0.],
                                       [30., 40., 30., 40.]]
                    self.assertEqual([box[:4] for box in result[0]], expected_coords)
                    self.assertEqual([box[4] for box in result[0]],
                                     pred[0, 4, [0, 2, 3]].float().tolist())
                    if n == 3:
                        self.assertEqual(result[1], [])
                        self.assertEqual([box[:4] for box in result[2]],
                                         [[28., 20., 44., 36.], [0., 0., 0., 0.],
                                          [50., 60., 50., 60.]])

    def test_confidence_boundary_is_inclusive(self):
        pred = torch.tensor([[[10.], [10.], [4.], [4.], [.5]]])
        self.assertEqual(len(decode_person_batch(pred, [(1, 0, 0, 100, 100)], .5)[0]), 1)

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
