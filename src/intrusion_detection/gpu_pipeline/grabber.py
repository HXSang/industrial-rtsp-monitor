"""NVDEC xuat RGB uint8 tren VRAM; latest() 5-tuple giong FrameGrabber."""

from __future__ import annotations

import threading
import time
import traceback

import numpy as np
import PyNvVideoCodec as nvc
import torch

PREVIEW_MAX = 960

_NVDEC_LOCK = threading.Lock()


def _open(source: str, device_memory: bool):
    with _NVDEC_LOCK:
        demuxer = nvc.CreateDemuxer(filename=source)
        decoder = nvc.CreateDecoder(
            gpuid=0,
            codec=demuxer.GetNvCodecId(),
            usedevicememory=device_memory,
            outputColorType=nvc.OutputColorType.RGB,
        )
    fps = float(demuxer.FrameRate() or 0.0)
    if fps < 1.0 or fps > 120.0:
        fps = 25.0
    return demuxer, decoder, 1.0 / fps


class VramGrabber:
    """Luong nen decode NVDEC; latest() -> seq, rgb_cuda, t, gap_ms, read_ms."""

    def __init__(self, source: str, pace: bool = True, start: bool = True):
        self.source = str(source)
        self.pace = bool(pace)
        self._lock = threading.Lock()
        self.stop = threading.Event()
        self.done = threading.Event()
        self.failed = False
        self.error = ""
        self.hw_decode = True
        self.frame = None
        self.preview = None
        self.sequence = 0
        self.captured_at = 0.0
        self.gap_ms = 0.0
        self.read_ms = 0.0
        self._prev_capture = 0.0
        self.thread = threading.Thread(target=self._run, daemon=True, name="vram-grab")
        if start:
            self.thread.start()

    def latest(self):
        with self._lock:
            return self.sequence, self.frame, self.captured_at, self.gap_ms, self.read_ms, self.preview

    def close(self):
        self.stop.set()
        if self.thread.ident is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=5)

    def _make_preview(self, rgb_cuda):
        h, w = int(rgb_cuda.shape[0]), int(rgb_cuda.shape[1])
        step = max(1, int(max(h, w) / PREVIEW_MAX))
        arr = rgb_cuda[::step, ::step].contiguous().cpu().numpy()
        return np.ascontiguousarray(arr)

    def _publish(self, tensor, read_ms=0.0):
        preview = self._make_preview(tensor)
        now = time.perf_counter()
        with self._lock:
            self.frame = tensor
            self.preview = preview
            self.sequence += 1
            self.captured_at = now
            self.read_ms = read_ms
            if self._prev_capture:
                self.gap_ms = (now - self._prev_capture) * 1000
            self._prev_capture = now
        self.failed = False

    def _to_cuda_rgb(self, decoded):
        rgb = torch.as_tensor(decoded)
        if not rgb.is_cuda:
            rgb = rgb.to("cuda", non_blocking=True)
        return rgb.detach().clone()

    def _run(self):
        try:
            torch.cuda.current_device()
            device_memory = True
            while not self.stop.is_set():
                try:
                    demuxer, decoder, period = _open(self.source, device_memory)
                except Exception as exc:
                    if device_memory:
                        device_memory = False
                        self.error = f"NVDEC device fail, host fallback: {exc}"
                        continue
                    self.failed = True
                    self.error = f"NVDEC open: {exc}"
                    if self.stop.wait(1.0):
                        break
                    continue
                next_t = time.perf_counter()
                got = False
                try:
                    for packet in demuxer:
                        if self.stop.is_set():
                            return
                        t0 = time.perf_counter()
                        frames = decoder.Decode(packet)
                        t1 = time.perf_counter()
                        for decoded in frames:
                            got = True
                            self._publish(self._to_cuda_rgb(decoded), (t1 - t0) * 1000)
                            if self.pace:
                                next_t += period
                                delay = next_t - time.perf_counter()
                                if delay > 0:
                                    self.stop.wait(delay)
                except Exception as exc:
                    self.error = f"NVDEC decode: {exc}\n{traceback.format_exc(limit=4)}"
                    self.failed = True
                    if self.stop.wait(0.5):
                        break
                    continue
                if not got:
                    self.failed = True
                    self.error = "NVDEC khong ra frame"
                    if self.stop.wait(0.5):
                        break
        finally:
            self.done.set()
