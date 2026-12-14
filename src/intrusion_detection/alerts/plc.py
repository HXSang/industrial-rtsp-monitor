"""8 occupancy bits → one SLMP word. On-change + watchdog. Not on the Qt paint path."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from pathlib import Path

from intrusion_detection.alerts.slmp import SlmpClient
from intrusion_detection.core import runtime_config
from intrusion_detection.core.latency import LatencyStats

PLC_PATH = runtime_config.PROJECT_ROOT / "configs" / "plc.json"


def occupancy_word(states, cameras) -> int:
    word = 0
    for i in range(8):
        cam = cameras[i] if i < len(cameras) else {}
        if cam.get("bypass"):
            continue
        if states[i].get("alert"):
            word |= 1 << i
    return word & 0xFFFF


def command_text(old: int, new: int) -> str:
    old, new = int(old) & 0xFFFF, int(new) & 0xFFFF
    parts = []
    for i in range(8):
        a = (old >> i) & 1
        b = (new >> i) & 1
        if a == b:
            continue
        name = runtime_config.PANE_TITLES[i]
        if b:
            parts.append(f"{name} DỪNG")
        else:
            parts.append(f"{name} cho chạy lại")
    if not parts:
        return "không đổi"
    return "; ".join(parts)


def load_plc_config(path: Path | None = None) -> dict:
    path = path or PLC_PATH
    template = runtime_config.PROJECT_ROOT / "configs" / "plc.json.example"
    data = json.loads(template.read_text(encoding="utf-8"))
    if not path.is_file():
        return data
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return data
    if isinstance(loaded, dict):
        data.update({k: loaded[k] for k in data if k in loaded})
        # Compatibility with the previous PLC configuration layout.
        if "freshness_timeout_s" in loaded:
            data["freshness_timeout_s"] = loaded["freshness_timeout_s"]
    data["enabled"] = bool(data["enabled"])
    data["port"] = int(data["port"])
    data["address"] = int(data["address"])
    data["watchdog_ms"] = max(0, int(data["watchdog_ms"]))
    data["timeout_s"] = float(data["timeout_s"])
    if "freshness_timeout_s" in data:
        try:
            freshness = float(data["freshness_timeout_s"])
        except (TypeError, ValueError, OverflowError):
            freshness = 1.0
        data["freshness_timeout_s"] = freshness if math.isfinite(freshness) and freshness > 0 else 1.0
    data["device"] = str(data["device"]).upper()[:1]
    return data


class PlcLink:
    def __init__(self, config: dict | None = None):
        self.cfg = config if config is not None else load_plc_config()
        self._lock = threading.Lock()
        self._word = 0
        self._revision = 0
        self._requested_at = None
        self._latency = LatencyStats(max_samples=256)
        self._latency_revision = None
        self._latency_word = None
        self._pending = True
        self._trace = {}
        self._samples = deque(maxlen=256)
        self._last_ok = None
        self._error = ""
        self._notes = []
        self._sent_word = None
        self.stop = threading.Event()
        self._wake = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="plc-slmp", daemon=True)
        self.thread.start()

    def set_word(self, word: int, metadata=None):
        word = int(word) & 0xFFFF
        with self._lock:
            if word != self._word:
                old_word = self._word
                self._word = word
                enqueued_at = time.perf_counter()
                self._trace = {p: trace for p, trace in self._trace.items() if word & (1 << p)}
                for pane, item in (metadata or {}).items():
                    pane = int(pane)
                    if not (old_word & (1 << pane)) and word & (1 << pane):
                        self._trace[pane] = dict(item, enqueued_at=enqueued_at,
                                                 request_revision=self._revision + 1)
                self._revision += 1
                self._requested_at = enqueued_at
                self._pending = True
                self._wake.set()
                if not self.cfg.get("enabled"):
                    self._notes.append(
                        f"PLC tắt — không gửi lệnh: {command_text(self._sent_word or 0, word)}"
                    )
                    self._sent_word = word

    def cancel_trace(self, pane):
        with self._lock:
            self._trace.pop(pane, None)

    def take_reaction_samples(self):
        with self._lock:
            samples = list(self._samples)
            self._samples.clear()
            return samples

    def write_reaction_samples(self, path: Path):
        """Called by UI, never the PLC worker; retain samples until append succeeds."""
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return []
        payload = "".join(json.dumps(sample, ensure_ascii=False) + "\n" for sample in samples).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+b") as output:
            start = output.tell()
            try:
                output.write(payload)
                output.flush()
            except OSError:
                # Remove a partial append before retrying the same samples.
                output.seek(start)
                output.truncate()
                raise
        with self._lock:
            saved = {id(sample) for sample in samples}
            self._samples = deque((s for s in self._samples if id(s) not in saved), maxlen=256)
        return samples

    def snapshot(self):
        with self._lock:
            return self._word, self._last_ok, self._error

    def latency_snapshot(self):
        with self._lock:
            return {
                "last_revision": self._latency_revision,
                "last_word": self._latency_word,
                "metrics": self._latency.snapshot(),
            }

    def take_notes(self):
        with self._lock:
            notes = self._notes
            self._notes = []
            return notes

    def shutdown(self):
        with self._lock:
            self.stop.set()
            self._wake.set()
        thread = self.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)

    def _loop(self):
        if not self.cfg.get("enabled"):
            while not self.stop.wait(0.2):
                pass
            return
        client = SlmpClient(
            self.cfg["host"], self.cfg["port"], self.cfg.get("timeout_s", 1.0),
        )
        interval = max(0, int(self.cfg.get("watchdog_ms", 200))) / 1000.0
        last_send = 0.0
        frame_kw = dict(
            network=int(self.cfg.get("network", 0)),
            pc=int(self.cfg.get("pc", 255)),
            io_module=int(self.cfg.get("io_module", 1023)),
            station=int(self.cfg.get("station", 0)),
        )
        while not self.stop.is_set():
            now = time.perf_counter()
            with self._lock:
                word = self._word
                revision = self._revision
                requested_at = self._requested_at
                changed = self._pending
                traces = dict(self._trace)
                due = changed or (interval > 0 and now - last_send >= interval)
                if not due:
                    self._wake.clear()
                    if self.stop.is_set():
                        break
                    timeout = max(0.0, interval - (now - last_send)) if interval > 0 else None
            if not due:
                self._wake.wait(timeout)
                continue
            device = self.cfg["device"]
            address = int(self.cfg["address"])
            try:
                write_started = time.perf_counter()
                client.write_words(device, address, [word], **frame_kw)
                last_send = time.perf_counter()
                with self._lock:
                    if changed and requested_at is not None and revision != self._latency_revision:
                        self._latency.record(
                            queue_ms=(write_started - requested_at) * 1000,
                            transaction_ms=(last_send - write_started) * 1000,
                            command_ms=(last_send - requested_at) * 1000,
                        )
                        self._latency_revision = revision
                        self._latency_word = word
                    for pane, trace in traces.items():
                        # Only acknowledge the exact episode sent, not a newer STOP
                        # on the same bit or a trace cancelled while the write ran.
                        if self._trace.get(pane) is not trace:
                            continue
                        enqueued_at = trace["enqueued_at"]
                        sample = dict(trace, pane=pane, revision=revision, word=word,
                                      write_started_at=write_started, ack_at=last_send)
                        first, detect, decision = (trace[k] for k in ("captured_at", "first_detect_at", "decision_at"))
                        sample.update(first_detect_ms=(detect-first)*1000, debounce_ms=(decision-detect)*1000,
                                      decision_to_enqueue_ms=(enqueued_at-decision)*1000,
                                      queue_ms=(write_started-enqueued_at)*1000,
                                      transaction_ms=(last_send-write_started)*1000,
                                      total_ms=(last_send-first)*1000)
                        self._samples.append(sample)
                        self._trace.pop(pane)
                    if self._revision == revision:
                        self._pending = False
                    self._last_ok = last_send
                    self._error = ""
                    if changed and word != self._sent_word:
                        self._notes.append(
                            f"Đã gửi PLC {device}{address}: {command_text(self._sent_word or 0, word)}"
                        )
                        self._sent_word = word
            except OSError as exc:
                client.close()
                with self._lock:
                    if self._error != str(exc):
                        self._notes.append(f"PLC lỗi SLMP: {exc}")
                    self._error = str(exc)
                self.stop.wait(0.5)
        client.close()
