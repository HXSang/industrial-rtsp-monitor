"""One shared detector thread. Display never waits on predict()."""

from __future__ import annotations

import copy
import threading
import time

import numpy as np

from intrusion_detection.alerts.plc import occupancy_word
from intrusion_detection.core import runtime_config
from intrusion_detection.core.app_config import load_monitoring
from intrusion_detection.core.latency import LatencyStats
from intrusion_detection.zones.roi import update_occupancy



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
        self._sources = {}
        self.results = {}
        self.revisions = {}
        self.compose_preview = False
        self.last_hold_ms = 0.0
        self.latency = LatencyStats()
        self.plc = None
        self._episodes = {}
        self.occupancy = [
            {"in": 0, "empty": 0, "alert": False, "seq": -1, "bypass": False, "seen": False}
            for _ in range(8)
        ]
        self._notes = []
        self._system_notes = []
        self._monitored = {}
        self._generation = 0
        monitoring = load_monitoring()
        self.freshness_timeout_s = monitoring["freshness_timeout_s"]
        self.health_check_interval_s = monitoring["health_check_interval_ms"] / 1000.0
        self.health_thread = threading.Thread(target=self._health_loop, name="ai-health", daemon=True)
        self.health_thread.start()
        self.thread = threading.Thread(target=self._loop, name="ai-detect", daemon=True)
        self.thread.start()

    def set_plc(self, plc):
        self.plc = plc

    def configure_monitoring(self, cameras, timeout_s=None):
        """Arm configured zones before their first frame; unknown means STOP."""
        if timeout_s is None:
            timeout_s = self.freshness_timeout_s
        if not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("freshness timeout must be positive and finite")
        with self._lock:
            self._generation += 1
            for pane in list(self._episodes):
                self._reset_episode_locked(pane)
            self.pending.clear()
            self._sources.clear()
            self.results.clear()
            self.revisions.clear()
            self.freshness_timeout_s = float(timeout_s)
            self._monitored = {i: {"last_valid": 0.0} for i in range(min(8, len(cameras)))}
            for pane in self._monitored:
                self.occupancy[pane] = {
                    "in": 0, "empty": 0, "alert": False, "seq": -1,
                    "bypass": bool(cameras[pane].get("bypass")), "seen": False,
                }
                self._fault_locked(pane, "Chưa có kết quả AI hợp lệ")
            self._send_word_locked()

    def configure_sources(self, streams, cameras, rois, ignored):
        """Publish an owned configuration snapshot; no Qt callbacks in AI loop."""
        with self._lock:
            changed = False
            updated = {}
            for pane, stream in streams.items():
                config = copy.deepcopy((cameras[pane], rois[pane], ignored[pane]))
                old = self._sources.get(pane)
                if old and old["stream"] is stream and old["config"] == config:
                    updated[pane] = old
                else:
                    changed = True
                    updated[pane] = {"stream": stream, "config": config,
                                     "sequence": -1, "next_at": 0.0}
            if changed or self._sources.keys() != updated.keys():
                for pane in list(self._episodes):
                    self._reset_episode_locked(pane)
                self._generation += 1
                self.pending.clear()
                for pane, entry in updated.items():
                    if self._sources.get(pane) is not entry:
                        self._fault_locked(pane, "Chờ AI theo cấu hình mới")
                self._sources = updated
                self._send_word_locked()

    def _schedule_locked(self, now):
        groups = {}
        snapshots = {}
        for pane, entry in sorted(self._sources.items(), key=lambda item: item[1]["next_at"]):
            cam, rois, ignored = entry["config"]
            if cam.get("bypass") or now < entry["next_at"]:
                continue
            stream = entry["stream"]
            key = id(stream)
            if key not in snapshots:
                snapshots[key] = stream.latest()
            seq, frame, captured = snapshots[key][:3]
            if frame is None or seq == entry["sequence"]:
                continue
            if key not in groups:
                groups[key] = [frame, float(cam["confidence"]), now, int(seq),
                               float(captured), (0, 0), None, None, {}]
            item = groups[key]
            item[1] = min(item[1], float(cam["confidence"]))
            item[8][pane] = (copy.deepcopy(rois), copy.deepcopy(ignored),
                             cam.get("person_frames", 1), cam.get("empty_frames", 1), False, float(cam["confidence"]))
        return groups

    def set_bypass(self, pane, bypass):
        with self._lock:
            self._generation += 1
            self.pending.clear()
            self._reset_episode_locked(pane)
            track = self.occupancy[pane]
            track["bypass"] = bool(bypass)
            track.update(alert=False, fault="", **{"in": 0, "empty": 0})
            if not bypass and pane in self._monitored:
                self._monitored[pane]["last_valid"] = 0.0
                self._fault_locked(pane, "Chờ dữ liệu AI sau khi tắt BYPASS")
            self._send_word_locked()

    def invalidate_sources(self):
        with self._lock:
            self._sources.clear()
            self._generation += 1
            self.pending.clear()
            for pane in self._monitored:
                self._monitored[pane]["last_valid"] = 0.0
                self._fault_locked(pane, "Nguồn camera đã dừng")
            self._send_word_locked()

    def _reset_episode_locked(self, pane):
        self._episodes.pop(pane, None)
        cancel = getattr(self.plc, "cancel_trace", None)
        if cancel is not None:
            cancel(pane)

    def _send_word_locked(self, metadata=None):
        if self.plc is not None:
            cams = [{"bypass": row.get("bypass")} for row in self.occupancy]
            word = occupancy_word(self.occupancy, cams)
            if metadata:
                self.plc.set_word(word, metadata=metadata)
            else:
                self.plc.set_word(word)

    def _fault_locked(self, pane, reason):
        self._reset_episode_locked(pane)
        track = self.occupancy[pane]
        if track.get("bypass"):
            return
        if track.get("fault") != reason:
            self._system_notes.append(f"{runtime_config.PANE_TITLES[pane]} DỪNG — {reason}")
        track.update(alert=True, fault=reason, **{"in": 0, "empty": 0})
        result = self.results.get(pane, {"boxes": [], "ms": 0.0, "sequence": 0})
        self.results[pane] = dict(result, alert=True, fault=reason, valid=False)
        self.revisions[pane] = self.revisions.get(pane, 0) + 1

    def _check_freshness(self, now=None):
        now = time.perf_counter() if now is None else now
        with self._lock:
            for pane, health in self._monitored.items():
                if now - health["last_valid"] > self.freshness_timeout_s:
                    track = self.occupancy[pane]
                    if not track.get("fault"):
                        self._fault_locked(pane, "Camera/AI quá hạn dữ liệu mới")
            self._send_word_locked()

    def _health_loop(self):
        while not self.stop.wait(self.health_check_interval_s):
            self._check_freshness()

    def take_system_notes(self):
        with self._lock:
            notes = self._system_notes
            self._system_notes = []
            return notes

    def set_detector(self, detector, kind: str):
        with self._lock:
            self.detector = detector
            self.kind = kind or ""

    def submit(self, key, frame, confidence: float, sequence=0, captured_at=0.0,
               origin=(0, 0), full_frame=None, full_size=None, rois=None, ignored=None,
               pane=None, stream=None, person_frames=1, empty_frames=1, bypass=False):
        if frame is None and stream is None:
            return
        view = int(key if pane is None else pane)
        with self._lock:
            if self.detector is None:
                return
            size = full_size
            if size is None and frame is not None:
                size = (int(frame.shape[1]), int(frame.shape[0]))
            views = {view: (
                rois or [], ignored or [],
                max(1, int(person_frames)), max(1, int(empty_frames)), bool(bypass),
            )}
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
                float(confidence), time.perf_counter(), int(sequence),
                float(captured_at), origin, stream, size,
                views,
            ]

    def snapshot(self, key):
        with self._lock:
            return self.results.get(key), self.revisions.get(key, 0)

    def take_notes(self):
        with self._lock:
            notes = self._notes
            self._notes = []
            return notes

    def shutdown(self):
        self.stop.set()
        thread = getattr(self, "thread", None)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)
        self.health_thread.join(timeout=2)
        with self._lock:
            for pane in list(self._episodes):
                self._reset_episode_locked(pane)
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
            started = time.perf_counter()
            t0 = time.perf_counter()
            try:
                outputs = self._predict_batch(jobs)
                if len(outputs) != len(jobs) or any(boxes is None for boxes in outputs):
                    raise ValueError("Detector trả thiếu kết quả batch")
            except Exception as exc:
                with self._lock:
                    for job in jobs:
                        if job[10] != self._generation:
                            continue
                        for pane in job[9]:
                            self._fault_locked(pane, f"Lỗi AI: {type(exc).__name__}: {exc}")
                    self._send_word_locked()
                continue
            elapsed = time.perf_counter() - t0
            with self._lock:
                times = dict(getattr(self.detector, "last_times", {}) or {})
            now = time.perf_counter()
            t_roi = 0.0
            hits = []
            from intrusion_detection.zones.roi import center_in_roi
            for job, boxes in zip(jobs, outputs):
                image = job[1]
                height, width = image.shape[:2]
                mapped = to_normalized(boxes, width, height)
                tr = time.perf_counter()
                for pane, spec in job[9].items():
                    rois, ignored = spec[0], spec[1]
                    need_in = spec[2] if len(spec) > 2 else 1
                    need_out = spec[3] if len(spec) > 3 else 1
                    bypass = bool(spec[4]) if len(spec) > 4 else False
                    pane_boxes = [b for b in mapped if b[4] >= spec[5]] if len(spec) > 5 else mapped
                    inside = [center_in_roi(b, rois, ignored) for b in pane_boxes]
                    n_in = int(sum(inside))
                    hits.append((pane, pane_boxes, n_in > 0, n_in, job, boxes, inside, need_in, need_out, bypass, job[4]))
                t_roi += (time.perf_counter() - tr) * 1000
            self._commit_occupancy(hits)
            decided_at = time.perf_counter()
            # Sample once per batch, not once per pane or UI repaint.
            self.latency.record(copy_batch_ms=self.last_hold_ms,
                                predict_ms=elapsed * 1000,
                                decision_ms=(decided_at - now) * 1000,
                                **times)
            for job in jobs:
                if job[5] > 0:
                    self.latency.record(frame_age_ms=max(0, started - job[5]) * 1000,
                                        frame_to_decision_ms=max(0, decided_at - job[5]) * 1000)
            with self._lock:
                for pane, mapped, occupied, n_in, job, boxes, inside, need_in, need_out, bypass, sequence in hits:
                    if job[10] != self._generation:
                        continue
                    queued_at = job[3]
                    captured_at = job[5]
                    track = self.occupancy[pane] if 0 <= pane < 8 else {"alert": False}
                    self.results[pane] = {
                        "boxes": [b for b in mapped if b[4] >= job[9][pane][5]] if len(job[9][pane]) > 5 else mapped,
                        "source_frame": job[1],
                        "ms": elapsed,
                        "wait_ms": max(0.0, (started - queued_at) * 1000),
                        "hold_ms": self.last_hold_ms,
                        "pack_ms": float(times.get("pack_ms", 0.0)),
                        "trt_ms": float(times.get("trt_ms", elapsed * 1000)),
                        "nms_ms": float(times.get("nms_ms", 0.0)),
                        "preview_ms": 0.0,
                        "roi_ms": t_roi,
                        "decision_at": decided_at,
                        "frame_to_decision_ms": max(0, decided_at - captured_at) * 1000 if captured_at > 0 else None,
                        "ts": now,
                        "sequence": sequence,
                        "captured_at": captured_at,
                        "occupied": occupied,
                        "in_roi": n_in,
                        "inside": inside,
                        "alert": bool(track.get("alert")),
                        "fault": track.get("fault", ""),
                        "valid": not bool(track.get("fault")),
                    }
                    self.revisions[pane] = self.revisions.get(pane, 0) + 1

    def _commit_occupancy(self, hits):
        with self._lock:
            now = time.perf_counter()
            metadata = {}
            for pane, _mapped, occupied, n_in, job, _boxes, _inside, need_in, need_out, bypass, sequence in hits:
                if pane < 0 or pane >= 8 or job[10] != self._generation:
                    continue
                track = self.occupancy[pane]
                # The monitored configuration owns bypass, not an in-flight job.
                if pane not in self._monitored:
                    track["bypass"] = bypass
                if track.get("bypass"):
                    track.update(alert=False, seen=False, **{"in": 0, "empty": 0})
                    continue
                captured = float(job[5])
                if not np.isfinite(captured) or captured <= 0 or captured > now or now - captured > self.freshness_timeout_s:
                    self._fault_locked(pane, "Kết quả AI từ frame quá hạn")
                    continue
                seq = int(sequence or 0)
                if seq == int(track["seq"]):
                    continue
                track["seq"] = seq
                if pane in self._monitored:
                    self._monitored[pane]["last_valid"] = captured
                if track.get("fault"):
                    track["fault"] = ""
                    self._system_notes.append(
                        f"{runtime_config.PANE_TITLES[pane]}: dữ liệu AI hợp lệ trở lại; áp dụng debounce"
                    )
                if occupied and not track.get("seen"):
                    self._notes.append(f"Phát hiện người trong ROI — {runtime_config.PANE_TITLES[pane]} ({n_in} người)")
                track["seen"] = bool(occupied)
                if not occupied:
                    self._reset_episode_locked(pane)
                else:
                    episode = self._episodes.get(pane)
                    if episode is None:
                        episode = {"sequence": seq, "captured_at": captured,
                                   "first_detect_at": now, "count": 0}
                        self._episodes[pane] = episode
                    episode["count"] += 1
                previous_alert = bool(track.get("alert"))
                update_occupancy(track, occupied, need_in, need_out)
                if (occupied and not previous_alert and track.get("alert")
                        and episode["count"] >= max(1, int(need_in))):
                    metadata[pane] = {k: episode[k] for k in ("sequence", "captured_at", "first_detect_at")}
                    metadata[pane]["decision_at"] = time.perf_counter()
            self._send_word_locked(metadata)

    def _hold(self, frame):
        if frame is None:
            return None
        if hasattr(frame, "clone"):
            return frame.clone()
        return np.ascontiguousarray(frame.copy())

    def _take_batch(self, limit: int):
        with self._lock:
            if self.detector is None:
                return []
            now = time.perf_counter()
            scheduled = self._schedule_locked(now)
            candidates = list(scheduled.items()) + list(self.pending.items())
            items = candidates[:limit]
            generation = self._generation
            for key, item in items:
                if key in scheduled:
                    for pane in item[8]:
                        entry = self._sources[pane]
                        entry["sequence"] = item[3]
                        entry["next_at"] = now + 1.0 / max(1, int(entry["config"][0]["detect_fps"]))
                else:
                    self.pending.pop(key, None)
        jobs = []
        t_hold = 0.0
        for key, (frame, conf, queued, seq, captured, origin, stream, size, views) in items:
            if stream is not None:
                snap = stream.latest()
                seq, frame, captured = int(snap[0]), snap[1], float(snap[2])
            th = time.perf_counter()
            held = self._hold(frame)
            copy_ms = (time.perf_counter() - th) * 1000
            t_hold += copy_ms
            self.latency.record(copy_frame_ms=copy_ms)
            if held is None:
                continue
            if size is None:
                size = (int(held.shape[1]), int(held.shape[0]))
            jobs.append(
                (key, held, conf, queued, seq, captured, origin, None, size, views, generation)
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
            return list(packed)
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
        if len(packed) != len(jobs):
            raise ValueError("Detector trả thiếu kết quả batch")
        return [
            boxes_from_output(item, job[2])
            for item, job in zip(packed, jobs)
        ]
