"""TensorRT pack tu RGB CUDA, khong numpy H2D. Tai su dung TensorRTYOLO, khong sua file goc."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from intrusion_detection.gpu_pipeline.nms_batch import decode_person_batch
from intrusion_detection.vision.tensorrt_yolo import IMGSZ, TensorRTYOLO


class VramYOLO(TensorRTYOLO):
    def pack_rgb_cuda(self, tensors):
        n = min(len(tensors), self.batch)
        self.input.fill_(114.0 / 255.0)
        meta = []
        with torch.cuda.stream(self.stream):
            for i, rgb in enumerate(tensors[:n]):
                if rgb is None:
                    meta.append((1.0, 0, 0, IMGSZ, IMGSZ))
                    continue
                h, w = int(rgb.shape[0]), int(rgb.shape[1])
                scale = min(IMGSZ / w, IMGSZ / h)
                new_w = max(1, int(round(w * scale)))
                new_h = max(1, int(round(h * scale)))
                pad_x = (IMGSZ - new_w) // 2
                pad_y = (IMGSZ - new_h) // 2
                t = rgb
                if t.dtype != torch.float32:
                    t = t.float()
                t = t.permute(2, 0, 1).unsqueeze(0)
                t = F.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False)
                self.input[i, :, pad_y:pad_y + new_h, pad_x:pad_x + new_w] = (t / 255.0).to(self.input.dtype)
                meta.append((scale, pad_x, pad_y, w, h))
        return n, meta

    def predict_rgb_cuda(self, tensors, conf=0.5):
        if self._closed:
            return [[] for _ in tensors]
        t0 = time.perf_counter()
        with torch.cuda.stream(self.stream):
            n, meta = self.pack_rgb_cuda(tensors)
        t1 = time.perf_counter()
        self.context.execute_async_v3(int(self.stream.cuda_stream))
        self.stream.synchronize()
        t2 = time.perf_counter()
        out = decode_person_batch(self.output[:n], meta, conf)
        t3 = time.perf_counter()
        self.last_times = {
            "pack_ms": (t1 - t0) * 1000,
            "trt_ms": (t2 - t1) * 1000,
            "nms_ms": (t3 - t2) * 1000,
        }
        return out
