"""Lấy frame mới nhất từ camera RTSP hoặc file video."""

import os
import threading
import time
from urllib.parse import quote

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0"
)
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import cv2
import numpy as np


def rtsp_url(host="192.168.1.64", port=554, username="admin", channel="102", password=None):
    password = password or os.environ.get("CAMERA_PASSWORD") or ""
    return (
        f"rtsp://{quote(username, safe='')}:{quote(password, safe='')}"
        f"@{host}:{port}/Streaming/Channels/{channel}"
    )


def _enable_hw(cap):
    hw = getattr(cv2, "CAP_PROP_HW_ACCELERATION", None)
    any_acc = getattr(cv2, "VIDEO_ACCELERATION_ANY", None)
    if hw is None or any_acc is None:
        return
    try:
        cap.set(hw, any_acc)
    except cv2.error:
        pass


_NVDEC_LOCK = threading.Lock()


def _nvdec_open(source):
    import PyNvVideoCodec as nvc
    with _NVDEC_LOCK:
        demuxer = nvc.CreateDemuxer(filename=source)
        decoder = nvc.CreateDecoder(
            gpuid=0,
            codec=demuxer.GetNvCodecId(),
            usedevicememory=False,
            outputColorType=nvc.OutputColorType.RGB,
        )
    fps = float(demuxer.FrameRate() or 0.0)
    if fps < 1.0 or fps > 120.0:
        fps = 25.0
    return demuxer, decoder, 1.0 / fps


def _frame_bgr(decoded):
    import torch
    rgb = torch.as_tensor(decoded).numpy()
    return np.ascontiguousarray(rgb[:, :, ::-1])


class FrameGrabber:
    """Luồng nền đọc liên tục; get_frame() / latest() lấy frame mới nhất."""

    def __init__(self, source=None, start=True, **rtsp):
        self.source = str(source if source is not None else rtsp_url(**rtsp))
        self._lock = threading.Lock()
        self.stop = threading.Event()
        self.done = threading.Event()
        self.failed = False
        self.frame = None
        self.sequence = 0
        self.captured_at = 0.0
        self.gap_ms = 0.0
        self.read_ms = 0.0
        self._prev_capture = 0.0
        self.hw_decode = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        if start:
            self.start()

    def start(self):
        if not self.thread.is_alive():
            self.thread.start()
        return self

    def _publish(self, frame, read_ms):
        now = time.perf_counter()
        with self._lock:
            self.frame = frame
            self.sequence += 1
            self.captured_at = now
            self.read_ms = read_ms
            if self._prev_capture:
                self.gap_ms = (now - self._prev_capture) * 1000
            self._prev_capture = now
        self.failed = False

    def _open_cv(self):
        is_rtsp = self.source.lower().startswith("rtsp://")
        if not is_rtsp and os.name == "nt":
            cap = cv2.VideoCapture(self.source, cv2.CAP_MSMF)
            if cap.isOpened():
                _enable_hw(cap)
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except cv2.error:
                    pass
                return cap
            cap.release()
        cap = cv2.VideoCapture()
        params = [cv2.CAP_PROP_N_THREADS, 1]
        if is_rtsp:
            params.extend([
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
            ])
        ok = cap.open(self.source, cv2.CAP_FFMPEG, params)
        if not ok:
            cap.release()
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                return None
        _enable_hw(cap)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except cv2.error:
            pass
        return cap

    def _file_period(self, cap):
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps < 1.0 or fps > 120.0:
            fps = 25.0
        return 1.0 / fps

    def _run_nvdec(self):
        is_file = not self.source.lower().startswith("rtsp://")
        demuxer, decoder, period = _nvdec_open(self.source)
        self.hw_decode = True
        next_t = time.perf_counter()
        while not self.stop.is_set():
            got = False
            for packet in demuxer:
                if self.stop.is_set():
                    return True
                t0 = time.perf_counter()
                frames = decoder.Decode(packet)
                t1 = time.perf_counter()
                for decoded in frames:
                    got = True
                    self._publish(_frame_bgr(decoded), (t1 - t0) * 1000)
                    if is_file:
                        next_t += period
                        delay = next_t - time.perf_counter()
                        if delay > 0:
                            self.stop.wait(delay)
            if not got:
                return False
            if not is_file:
                return False
            demuxer, decoder, period = _nvdec_open(self.source)
            next_t = time.perf_counter()
        return True

    def _run_cv(self):
        is_file = not self.source.lower().startswith("rtsp://")
        cap = None
        period = 0.04
        next_t = 0.0
        while not self.stop.is_set():
            if cap is None:
                cap = self._open_cv()
                if cap is None:
                    self.failed = True
                    if is_file or self.stop.wait(1.0):
                        break
                    continue
                if is_file:
                    period = self._file_period(cap)
                    next_t = time.perf_counter()
            t0 = time.perf_counter()
            try:
                ok, frame = cap.read()
            except cv2.error:
                ok, frame = False, None
            t1 = time.perf_counter()
            if not ok:
                if is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    next_t = time.perf_counter()
                    continue
                self.failed = True
                cap.release()
                cap = None
                self.stop.wait(0.5)
                continue
            self._publish(frame, (t1 - t0) * 1000)
            if is_file:
                next_t += period
                delay = next_t - time.perf_counter()
                if delay > 0:
                    self.stop.wait(delay)
                else:
                    while delay < -period and not self.stop.is_set():
                        if not cap.grab():
                            break
                        next_t += period
                        delay = next_t - time.perf_counter()
        if cap is not None:
            cap.release()

    def _run(self):
        try:
            is_file = not self.source.lower().startswith("rtsp://")
            if is_file:
                try:
                    if self._run_nvdec():
                        return
                except Exception:
                    self.hw_decode = False
            self._run_cv()
        finally:
            self.done.set()

    def latest(self):
        with self._lock:
            return self.sequence, self.frame, self.captured_at, self.gap_ms, self.read_ms

    def get_frame(self):
        _seq, frame, *_ = self.latest()
        return frame

    def close(self):
        self.stop.set()
        if self.thread.ident is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=5)

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()


FrameGrabber.stream = property(lambda self: self)
