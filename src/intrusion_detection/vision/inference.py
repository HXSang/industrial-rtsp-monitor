"""One shared detector thread. Display never waits on predict()."""

from __future__ import annotations

import threading
import time

import numpy as np



def boxes_from_output(output, confidence: float) -> list:
    """Normalize detector output to [[x1,y1,x2,y2,score], ...] in pixel coords of the input image."""
    if output is None:
        return []
    if isinstance(output, (list, tuple)) and output and not hasattr(output, "xyxy"):
        output = output[0] if len(output) == 1 else output[0]
    xyxy = getattr(output, "xyxy", None)
    scores = getattr(output, "confidence", None)
    classes = getattr(output, "cls", None)
    if xyxy is None and hasattr(output, "boxes"):
        boxes = output.boxes
        if boxes is None:
            return []
        xyxy = boxes.xyxy
        scores = boxes.conf
        classes = getattr(boxes, "cls", classes)
    if xyxy is None:
        return []
    if hasattr(xyxy, "cpu"):
        xyxy = xyxy.cpu().numpy()
    if hasattr(scores, "cpu"):
        scores = scores.cpu().numpy()
    xyxy = np.asarray(xyxy, dtype=np.float32)
    if xyxy.size == 0:
        return []
    if scores is None:
        scores = np.ones(len(xyxy), dtype=np.float32)
    else:
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if classes is not None:
        if hasattr(classes, "cpu"):
            classes = classes.cpu().numpy()
        classes = np.asarray(classes).reshape(-1)
    out = []
    for i, (box, score) in enumerate(zip(xyxy, scores)):
        if float(score) < confidence:
            continue
        if classes is not None and int(classes[i]) != 0:
            continue
        out.append([float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(score)])
    return out


def to_normalized(boxes, width: int, height: int) -> list:
    if width < 1 or height < 1:
        return []
    return [
        [b[0] / width, b[1] / height, b[2] / width, b[3] / height, b[4]]
        for b in boxes
    ]


class SharedDetector:
    def __init__(self):
        self._lock = threading.Lock()
        self.detector = None
        self.kind = ""
        self.stop = threading.Event()
        self.pending = {}
        self.results = {}
        self.revisions = {}
        self.compose_preview = False
        self.last_hold_ms = 0.0
        self.thread = threading.Thread(target=self._loop, name="ai-detect", daemon=True)
        self.thread.start()

    def set_detector(self, detector, kind: str):
        with self._lock:
            self.detector = detector
            self.kind = kind or ""

    def submit(self, key, frame, confidence: float, sequence=0, captured_at=0.0,
               origin=(0, 0), full_frame=None, full_size=None, rois=None, ignored=None,
               pane=None, stream=None):
        if frame is None and stream is None:
            return
        view = int(key if pane is None else pane)
        with self._lock:
            if self.detector is None:
                return
            size = full_size
            if size is None and frame is not None:
                size = (int(frame.shape[1]), int(frame.shape[0]))
            views = {view: (rois or [], ignored or [])}
            current = self.pending.get(key)
            if current is not None:
                current[1] = float(confidence)
                current[3] = int(sequence)
                current[4] = float(captured_at)
                current[6] = stream
                current[8].update(views)
                return
            self.pending[key] = [
                None if stream is not None else frame,
                float(confidence), time.monotonic(), int(sequence),
                float(captured_at), origin, stream, size,
                views,
            ]

    def snapshot(self, key):
        with self._lock:
            return self.results.get(key), self.revisions.get(key, 0)

    def shutdown(self):
        self.stop.set()
        thread = getattr(self, "thread", None)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)
        with self._lock:
            detector = self.detector
            self.detector = None
        closer = getattr(detector, "close", None)
        if closer is not None:
            closer()

    def _loop(self):
        while not self.stop.is_set():
            jobs = self._take_batch(8 if self.kind == "engine" else 4)
            if not jobs:
                time.sleep(0.002)
                continue
            started = time.monotonic()
            t0 = time.perf_counter()
            try:
                outputs = self._predict_batch(jobs)
            except Exception:
                outputs = [[] for _ in jobs]
            elapsed = time.perf_counter() - t0
            with self._lock:
                times = dict(getattr(self.detector, "last_times", {}) or {})
            now = time.monotonic()
            payloads = []
            t_prev = t_roi = 0.0
            if self.compose_preview:
                from intrusion_detection.gpu_pipeline.overlay import preview_rgb_cuda, stamp_preview_cuda
                for job, boxes in zip(jobs, outputs):
                    image = job[1]
                    height, width = image.shape[:2]
                    mapped = to_normalized(boxes, width, height)
                    gpu_prev = preview_rgb_cuda(image)
                    views = job[9]
                    for pane, (rois, ignored) in views.items():
                        overlay, occupied, n_in = stamp_preview_cuda(
                            image, mapped, rois=rois, ignored=ignored, preview=gpu_prev,
                        )
                        payloads.append((pane, mapped, occupied, n_in, overlay, job, boxes, None))
            else:
                from intrusion_detection.gpu_pipeline.display import pane_rgb
                from intrusion_detection.zones.roi import center_in_roi
                for job, boxes in zip(jobs, outputs):
                    image = job[1]
                    height, width = image.shape[:2]
                    mapped = to_normalized(boxes, width, height)
                    tp = time.perf_counter()
                    view = pane_rgb(image, 960, 960)
                    t_prev += (time.perf_counter() - tp) * 1000
                    tr = time.perf_counter()
                    for pane, (rois, ignored) in job[9].items():
                        inside = [center_in_roi(b, rois, ignored) for b in mapped]
                        n_in = int(sum(inside))
                        payloads.append(
                            (pane, mapped, n_in > 0, n_in, view, job, boxes, inside)
                        )
                    t_roi += (time.perf_counter() - tr) * 1000
            with self._lock:
                for pane, mapped, occupied, n_in, overlay, job, boxes, inside in payloads:
                    key, image, confidence, queued_at, sequence, captured_at, origin, display, full_size, views = job
                    payload = {
                        "boxes": mapped,
                        "ms": elapsed,
                        "wait_ms": max(0.0, (started - queued_at) * 1000),
                        "hold_ms": self.last_hold_ms,
                        "pack_ms": float(times.get("pack_ms", 0.0)),
                        "trt_ms": float(times.get("trt_ms", elapsed * 1000)),
                        "nms_ms": float(times.get("nms_ms", 0.0)),
                        "preview_ms": t_prev,
                        "roi_ms": t_roi,
                        "ts": now,
                        "sequence": sequence,
                        "captured_at": captured_at,
                        "occupied": occupied,
                        "in_roi": n_in,
                    }
                    if inside is not None:
                        payload["inside"] = inside
                    if overlay is not None:
                        payload["frame"] = overlay
                    self.results[pane] = payload
                    self.revisions[pane] = self.revisions.get(pane, 0) + 1

    def _hold(self, frame):
        if frame is None:
            return None
        if hasattr(frame, "clone"):
            return frame.clone()
        return np.ascontiguousarray(frame.copy())

    def _take_batch(self, limit: int):
        with self._lock:
            if not self.pending or self.detector is None:
                return []
            items = list(self.pending.items())[:limit]
            for pane, _ in items:
                del self.pending[pane]
        jobs = []
        t_hold = 0.0
        for key, (frame, conf, queued, seq, captured, origin, stream, size, views) in items:
            if stream is not None:
                snap = stream.latest()
                seq, frame, captured = int(snap[0]), snap[1], float(snap[2])
            th = time.perf_counter()
            held = self._hold(frame)
            t_hold += (time.perf_counter() - th) * 1000
            if held is None:
                continue
            if size is None:
                size = (int(held.shape[1]), int(held.shape[0]))
            jobs.append(
                (key, held, conf, time.monotonic(), seq, captured, origin, None, size, views)
            )
        self.last_hold_ms = t_hold
        return jobs

    def _predict_batch(self, jobs):
        with self._lock:
            detector = self.detector
            kind = self.kind
        if detector is None:
            return [[] for _ in jobs]
        frames = [job[1] for job in jobs]
        if kind == "engine":
            floor = min(job[2] for job in jobs)
            first = frames[0]
            if getattr(first, "is_cuda", False) and hasattr(detector, "predict_rgb_cuda"):
                packed = detector.predict_rgb_cuda(frames, conf=floor)
            else:
                packed = detector.predict(frames, conf=floor)
            return list(packed) + [[] for _ in range(len(jobs) - len(packed))]
        if kind == "yolo":
            floor = min(job[2] for job in jobs)
            raw = detector.predict(frames, conf=floor, classes=[0], verbose=False)
            packed = raw if isinstance(raw, (list, tuple)) else [raw]
            return [
                boxes_from_output(item, job[2])
                for item, job in zip(packed, jobs)
            ]
        images = [frame[:, :, ::-1].copy() for frame in frames]
        floor = min(job[2] for job in jobs)
        raw = detector.predict(images, threshold=floor)
        packed = raw if isinstance(raw, (list, tuple)) else [raw]
        if len(packed) == 1 and len(jobs) > 1:
            return [boxes_from_output(packed[0], jobs[0][2])] + [[] for _ in jobs[1:]]
        return [
            boxes_from_output(item, job[2])
            for item, job in zip(packed, jobs)
        ]
