"""Run a static-batch TensorRT YOLO engine (person class only)."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
import torch
import torch.nn.functional as F
from torchvision.ops import nms

from intrusion_detection.gpu_pipeline.nms_batch import decode_person_batch


PERSON_CLASS = 0
IMGSZ = 640
BATCH = 8

_TRT_TO_TORCH = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.INT32: torch.int32,
    trt.DataType.INT8: torch.int8,
    trt.DataType.BOOL: torch.bool,
}


def trt_payload(path):
    data = Path(path).read_bytes()
    if data.startswith(b"ftrt"):
        return data
    if len(data) >= 8:
        n = int.from_bytes(data[:4], "little")
        if 8 < n < 1_000_000 and data[4:5] == b"{" and data[4 + n:4 + n + 4] == b"ftrt":
            return data[4 + n:]
    return data


def letterbox(image, size=IMGSZ):
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    new_w, new_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def decode_person(pred, scale, pad_x, pad_y, width, height, conf, iou=0.45):
    """CPU fallback / tests: pred (84, K) numpy."""
    tensor = torch.from_numpy(np.asarray(pred, dtype=np.float32)).unsqueeze(0)
    return decode_person_gpu(tensor, [(scale, pad_x, pad_y, width, height)], conf, iou)[0]


def decode_person_gpu(pred, meta, conf, iou=0.45):
    """pred: (n, 84, 8400) CUDA. Lọc + NMS trên GPU, chỉ copy box còn lại về CPU."""
    xywh = pred[:, :4].float()
    person = pred[:, 4 + PERSON_CLASS].float()
    results = []
    for i, (scale, pad_x, pad_y, width, height) in enumerate(meta):
        scores = person[i]
        keep = scores >= conf
        if not bool(keep.any()):
            results.append([])
            continue
        box = xywh[i][:, keep]
        sc = scores[keep]
        x, y, w, h = box[0], box[1], box[2], box[3]
        xyxy = torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dim=1)
        idx = nms(xyxy, sc, iou)
        xyxy = xyxy[idx]
        sc = sc[idx]
        xyxy[:, 0] = ((xyxy[:, 0] - pad_x) / scale).clamp(0, width)
        xyxy[:, 1] = ((xyxy[:, 1] - pad_y) / scale).clamp(0, height)
        xyxy[:, 2] = ((xyxy[:, 2] - pad_x) / scale).clamp(0, width)
        xyxy[:, 3] = ((xyxy[:, 3] - pad_y) / scale).clamp(0, height)
        packed = torch.cat([xyxy, sc.unsqueeze(1)], dim=1).detach().cpu().numpy()
        results.append(packed.tolist())
    return results


class TensorRTYOLO:
    def __init__(self, path):
        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(trt_payload(path))
        if engine is None:
            raise RuntimeError(f"Không nạp được TensorRT engine: {path}")
        self.engine = engine
        self.context = engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self._timing_events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        self.buffers = {}
        self._closed = False
        input_name = None
        output_name = None
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            shape = tuple(int(x) for x in engine.get_tensor_shape(name))
            dtype = _TRT_TO_TORCH.get(engine.get_tensor_dtype(name), torch.float16)
            buf = torch.empty(shape, dtype=dtype, device="cuda")
            self.buffers[name] = buf
            self.context.set_tensor_address(name, int(buf.data_ptr()))
            mode = engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT and input_name is None:
                input_name = name
            if mode == trt.TensorIOMode.OUTPUT and (output_name is None or name == "output0"):
                output_name = name
        if input_name is None or output_name is None:
            raise RuntimeError("Engine thiếu tensor images/output0")
        self.input_name = input_name
        self.output_name = output_name
        self.input = self.buffers[input_name]
        self.output = self.buffers[output_name]
        self.batch = int(self.input.shape[0])
        self._geom = None
        self._geom_filled = None
        self._host = None
        self.last_times = {"pack_ms": 0.0, "trt_ms": 0.0, "nms_ms": 0.0}
        # Opt-in, bounded trace on the AI thread; never enabled in normal runs.
        self._trace_enabled = os.environ.get("VAITE_CUDA_TRACE") == "1"
        self._trace_calls = 0
        self._trace = None
        self._trace_complete = False

    def _pack_gpu_per_frame(self, frames):
        n = len(frames)
        meta = []
        with torch.cuda.stream(self.stream):
            self.input.fill_(114.0 / 255.0)
            self._geom_filled = None
            for i, frame in enumerate(frames):
                h, w = frame.shape[:2]
                scale = min(IMGSZ / w, IMGSZ / h)
                new_w = max(1, int(round(w * scale)))
                new_h = max(1, int(round(h * scale)))
                pad_x = (IMGSZ - new_w) // 2
                pad_y = (IMGSZ - new_h) // 2
                t = torch.from_numpy(np.ascontiguousarray(frame))
                t = t.to(device="cuda", non_blocking=True)
                t = t[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).float()
                t = F.interpolate(
                    t, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=True
                )
                self.input[i, :, pad_y:pad_y + new_h, pad_x:pad_x + new_w] = (t / 255.0).to(self.input.dtype)
                meta.append((scale, pad_x, pad_y, w, h))
        return n, meta

    def _pack_gpu(self, frames):
        """BGR uint8 CPU → letterbox / RGB / /255 / FP16 trên GPU, ghi thẳng vào self.input."""
        if len(frames) > self.batch:
            raise ValueError(f"Batch {len(frames)} vượt engine batch {self.batch}")
        n = len(frames)
        if n == 0:
            return 0, []
        h, w = frames[0].shape[:2]
        if any(frame.shape[0] != h or frame.shape[1] != w for frame in frames):
            return self._pack_gpu_per_frame(frames)
        scale = min(IMGSZ / w, IMGSZ / h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        pad_x = (IMGSZ - new_w) // 2
        pad_y = (IMGSZ - new_h) // 2
        if self._geom != (h, w):
            self._geom = (h, w)
            self._geom_filled = None
            self._host = torch.empty((self.batch, h, w, 3), dtype=torch.uint8).pin_memory()
        for i in range(n):
            self._host[i].numpy()[:] = np.ascontiguousarray(frames[i])
        with torch.cuda.stream(self.stream):
            if self._geom_filled != (h, w):
                self.input.fill_(114.0 / 255.0)
                self._geom_filled = (h, w)
            x = self._host[:n].to("cuda", non_blocking=True)
            x = x[:, :, :, [2, 1, 0]].permute(0, 3, 1, 2).float()
            x = F.interpolate(
                x, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=True
            )
            self.input[:n, :, pad_y:pad_y + new_h, pad_x:pad_x + new_w] = (x / 255.0).to(self.input.dtype)
        return n, [(scale, pad_x, pad_y, w, h)] * n

    def predict(self, frames, conf=0.5, verbose=False):
        if not self._trace_enabled or self._closed:
            return self._predict_impl(frames, conf, verbose)
        self._trace_calls += 1
        if self._trace_calls != 61:
            return self._predict_impl(frames, conf, verbose)
        self._trace = torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ])
        print("[CUDA TRACE] capturing one AI batch; profiling adds overhead", flush=True)
        with self._trace:
            try:
                return self._predict_impl(frames, conf, verbose)
            finally:
                self._trace_complete = True
                # Export is deferred until close, outside the detection loop.

    def _predict_impl(self, frames, conf=0.5, verbose=False):
        del verbose
        if self._closed:
            return [[] for _ in frames]
        t0 = time.perf_counter()
        ev_start, ev_pack, ev_trt = self._timing_events
        ev_start.record(self.stream)
        n, meta = self._pack_gpu(frames)
        ev_pack.record(self.stream)
        t1 = time.perf_counter()
        self.context.execute_async_v3(int(self.stream.cuda_stream))
        ev_trt.record(self.stream)
        t2 = time.perf_counter()
        post_times = {}
        with torch.cuda.stream(self.stream):
            out = decode_person_batch(self.output[:n], meta, conf, timings=post_times)
        t3 = time.perf_counter()
        self.last_times = {
            "pack_ms": (t1 - t0) * 1000,
            "trt_ms": ev_pack.elapsed_time(ev_trt),
            "pack_gpu_ms": ev_start.elapsed_time(ev_pack),
            "trt_wait_cpu_ms": (t2 - t1) * 1000,
            "nms_ms": (t3 - t2) * 1000,
            **post_times,
        }
        return out

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._trace is not None and self._trace_complete:
            try:
                with tempfile.NamedTemporaryFile(prefix="vaite-cuda-", suffix=".json", delete=False) as trace_file:
                    trace_path = trace_file.name
                self._trace.export_chrome_trace(trace_path)
                print(f"[CUDA TRACE] saved: {trace_path}", flush=True)
                print(self._trace.key_averages().table(sort_by="self_cpu_time_total", row_limit=20), flush=True)
            except Exception as exc:
                print(f"[CUDA TRACE] export failed: {exc}", flush=True)
            self._trace = None
        try:
            self.stream.synchronize()
        except Exception:
            pass
        self.context = None
        self.engine = None
        self.buffers.clear()
        self.input = None
        self.output = None
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
