"""Monitor Qt: cung AI voi monitor_app, giao dien gan bang Tk (1 paint)."""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QSizePolicy, QTextEdit, QVBoxLayout, QWidget,
)

from intrusion_detection.alerts.plc import PlcLink, load_plc_config
from intrusion_detection.camera.get_image import FrameGrabber
from intrusion_detection.core import runtime_config
from intrusion_detection.core.app_config import load_display
from intrusion_detection.core.latency import LatencyStats
from intrusion_detection.gpu_pipeline.display import pane_rgb
from intrusion_detection.ui.camera_editor_qt import CameraEditorQt
from intrusion_detection.vision.inference import SharedDetector
from intrusion_detection.vision.model_loader import ModelLoadError, load_detector
from intrusion_detection.vision.model_registry import active_profile, load_registry
from intrusion_detection.zones.roi import box_center, center_in_roi

CAMERA_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "cameras" / "monitor.json"
LOG_DIR = Path(__file__).resolve().parents[3] / "logs"
SIDE_W = 256

PANE_PLACEHOLDERS = [
    "CAM 1\nChưa kết nối camera",
    "CAM 2\nChưa kết nối camera",
    "CAM 3\nChưa kết nối camera",
    "CAM 4\nChưa kết nối camera",
    "THERMAL CAMERA 1 | COLOR\nChưa kết nối camera",
    "THERMAL CAMERA 1 | THERMAL\nChưa kết nối camera",
    "THERMAL CAMERA 2 | COLOR\nChưa kết nối camera",
    "THERMAL CAMERA 2 | THERMAL\nChưa kết nối camera",
]


def _pane_rects(w: int, h: int):
    """2x2 CAM trai; cot phai 2 panel COLOR/THERMAL — giong monitor_app."""
    left_w = int(w * 2 / 3)
    right_w = w - left_w
    cell_w, cell_h = max(1, left_w // 2), max(1, h // 2)
    rects = []
    for i in range(4):
        rects.append(QRect((i % 2) * cell_w, (i // 2) * cell_h, cell_w, cell_h))
    tw, th = max(1, right_w), max(1, h // 4)
    for i in range(4):
        rects.append(QRect(left_w, i * th, tw, th))
    return rects


class GridWidget(QWidget):
    def __init__(self, app: "MonitorQt"):
        super().__init__()
        self.app = app
        pal = self.palette()
        pal.setColor(self.backgroundRole(), QColor("#111111"))
        self.setAutoFillBackground(True)
        self.setPalette(pal)
        self.bypass_btns = []
        for i in range(8):
            btn = QPushButton(self._bypass_label(i), self)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, cam=i: self.app._toggle_bypass(cam))
            self.bypass_btns.append(btn)
            self._style_bypass(i)
        self._hint = QLabel(
            "Double-click khung hình để cấu hình camera  |  Nút BYPASS góc trái mỗi ô",
            self,
        )
        self._hint.setStyleSheet("color:#b8c7d9; background:transparent; font-size:10px;")

    def _bypass_label(self, index):
        on = self.app.settings["cameras"][index]["bypass"]
        return "BYPASS ON" if on else "BYPASS OFF"

    def _style_bypass(self, index):
        on = self.app.settings["cameras"][index]["bypass"]
        color = "#e84118" if on else "#2ed573"
        self.bypass_btns[index].setText(self._bypass_label(index))
        self.bypass_btns[index].setStyleSheet(
            f"background:{color}; color:white; font-weight:bold; font-size:11px; "
            "border:0; padding:4px 8px;"
        )

    def refresh_bypass(self, index=None):
        cams = range(8) if index is None else [index]
        for i in cams:
            self._style_bypass(i)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_overlays()

    def _place_overlays(self):
        hint_h = 22
        rects = _pane_rects(self.width(), max(1, self.height() - hint_h))
        for i, rect in enumerate(rects):
            self.bypass_btns[i].move(rect.x() + 8, rect.y() + 8)
            self.bypass_btns[i].adjustSize()
            self.bypass_btns[i].raise_()
        self._hint.setGeometry(8, self.height() - hint_h, self.width() - 16, hint_h)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        hint_h = 22
        rects = _pane_rects(self.width(), max(1, self.height() - hint_h))
        for i, rect in enumerate(rects):
            painter.fillRect(rect, QColor("#111111"))
            img = self.app.images[i]
            if img is None:
                painter.setPen(QColor("#ffffff"))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, PANE_PLACEHOLDERS[i])
            else:
                iw, ih = max(1, img.width()), max(1, img.height())
                scale = min(rect.width() / iw, rect.height() / ih)
                dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
                dx = rect.x() + (rect.width() - dw) // 2
                dy = rect.y() + (rect.height() - dh) // 2
                painter.drawImage(QRect(dx, dy, dw, dh), img)
            result, _ = self.app.engine.snapshot(self.app._detect_key(i))
            stopped = bool(result.get("alert")) if result is not None else False
            if self.app.settings["cameras"][i].get("bypass"):
                stopped = False
            if stopped:
                painter.setPen(QPen(QColor("#e84118"), 6))
                painter.drawRect(rect.adjusted(3, 3, -4, -4))
            else:
                painter.setPen(QPen(QColor("#000000"), 1))
                painter.drawRect(rect.adjusted(0, 0, -1, -1))

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        hint_h = 22
        rects = _pane_rects(self.width(), max(1, self.height() - hint_h))
        pos = event.position().toPoint()
        for i, rect in enumerate(rects):
            if rect.contains(pos):
                self.app._open_editor(i)
                break


class MonitorQt(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("INDUSTRIAL AI MONITOR — Qt")
        self.resize(1450, 850)
        self.settings = runtime_config.load()
        self.display_config = load_display()
        self.registry = load_registry()
        self.detector = None
        self.engine = SharedDetector()
        self.engine.compose_preview = False
        self.plc = PlcLink(load_plc_config())
        self.engine.set_plc(self.plc)
        self.streams = {}
        self.pane_sources = []
        self.source_mode = "live"
        self.images = [None] * 8
        self._keep = [None] * 8
        self._fps_t = [[] for _ in range(8)]
        self._disp_fps = [0.0] * 8
        self._last_draw = [0.0] * 8
        self._last_infer = {}
        self._last_seq = {}
        self._last_rev = [-1] * 8
        self._plc_ui = None
        self.draft_roi = [None] * 8
        self.editors = {}
        self.last_stream_status = None
        self.closing = False
        self._display_latency = LatencyStats()
        self._last_latency_log = time.perf_counter()
        self._build()
        self._update_roi_status()
        self.log("Giao diện sẵn sàng. START để nạp AI và mở camera.")
        cfg = self.plc.cfg
        if cfg.get("enabled"):
            self.log(
                f"PLC SLMP bật: {cfg['host']}:{cfg['port']} "
                f"{cfg['device']}{cfg['address']} watchdog {cfg['watchdog_ms']}ms"
            )
        else:
            self.log("PLC SLMP tắt (configs/plc.json enabled=false) — bit ROI vẫn đếm, không TCP.")
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._tick)
        self.timer.start(self.display_config["refresh_interval_ms"])

    def _heading(self, layout, text, color="#ffffff", size=12):
        lbl = QLabel(text)
        lbl.setStyleSheet(f"color:{color}; font-weight:bold; font-size:{size}px;")
        layout.addWidget(lbl)
        return lbl

    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(6, 8, 6, 8)
        self.grid = GridWidget(self)
        self.grid.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.grid, 1)

        side = QFrame()
        side.setFixedWidth(SIDE_W)
        side.setStyleSheet("background:#2b2b2b; color:white;")
        s = QVBoxLayout(side)
        s.setContentsMargins(8, 6, 8, 6)
        s.setSpacing(4)

        def pin(lbl: QLabel):
            lbl.setWordWrap(True)
            lbl.setMinimumWidth(0)
            lbl.setMaximumWidth(SIDE_W - 24)
            lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            return lbl

        self._heading(s, "SYSTEM STATUS", "#00a8ff", 16)
        self.indicator = pin(QLabel("NOT CONNECTED"))
        self.indicator.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.indicator.setStyleSheet(
            "background:#636e72; color:white; font-weight:bold; font-size:20px; padding:8px;"
        )
        s.addWidget(self.indicator)
        self.count_lbl = pin(QLabel("TOTAL DETECTED: --"))
        s.addWidget(self.count_lbl)
        line = QFrame()
        line.setFixedHeight(2)
        line.setStyleSheet("background:#333333;")
        s.addWidget(line)
        self._heading(s, "PLC SIGNAL STATUS", "#f1c40f", 13)
        self.tcp_lbl = pin(QLabel("TÍN HIỆU NHẬN: --"))
        self.tcp_lbl.setStyleSheet("font-family:Consolas; font-weight:bold; font-size:13px;")
        s.addWidget(self.tcp_lbl)
        self.roi_lbl = pin(QLabel("TRẠNG THÁI ROI: CHƯA KHỞI TẠO"))
        self.roi_lbl.setStyleSheet("color:#a4b0be; font-family:Consolas; font-size:12px;")
        s.addWidget(self.roi_lbl)
        self.hw_lbl = pin(QLabel("HARDWARE: NOT INITIALIZED"))
        self.hw_lbl.setStyleSheet("color:#f39c12; font-family:Consolas; font-size:11px; font-weight:bold;")
        s.addWidget(self.hw_lbl)
        exp = QPushButton("Thử nghiệm")
        exp.setStyleSheet("background:#8e44ad; color:white; padding:8px; font-weight:bold;")
        exp.clicked.connect(self._start_experiment)
        s.addWidget(exp)
        live = QPushButton("Camera live")
        live.setStyleSheet("background:#2d3436; color:white; padding:8px;")
        live.clicked.connect(self.start_cameras)
        s.addWidget(live)

        self._heading(s, "EVENT LOG")
        self.event_box = QTextEdit()
        self.event_box.setReadOnly(True)
        self.event_box.setMinimumHeight(48)
        self.event_box.setMaximumHeight(110)
        self.event_box.setStyleSheet("background:#111; color:#2ed573; font-family:Consolas; font-size:10px;")
        s.addWidget(self.event_box, 1)

        self._heading(s, "SYSTEM LOG")
        self.sys_box = QTextEdit()
        self.sys_box.setReadOnly(True)
        self.sys_box.setMinimumHeight(48)
        self.sys_box.setMaximumHeight(110)
        self.sys_box.setStyleSheet("background:#111; color:#74b9ff; font-family:Consolas; font-size:10px;")
        s.addWidget(self.sys_box, 1)

        btns = QHBoxLayout()
        btns.setSpacing(6)
        start = QPushButton("START")
        start.setStyleSheet(
            "background:#27ae60; color:white; padding:8px; font-weight:bold; font-size:13px;"
        )
        start.clicked.connect(self.start_cameras)
        stop = QPushButton("STOP")
        stop.setStyleSheet(
            "background:#c0392b; color:white; padding:8px; font-weight:bold; font-size:13px;"
        )
        stop.clicked.connect(self.stop_cameras)
        btns.addWidget(start)
        btns.addWidget(stop)
        s.addLayout(btns)

        self.log_box = self.sys_box
        self._event_lines = deque(maxlen=self.display_config["log_max_lines"])
        self._sys_lines = deque(maxlen=self.display_config["log_max_lines"])
        layout.addWidget(side)

    def _bypass_text(self, index):
        return "BYPASS ON" if self.settings["cameras"][index]["bypass"] else "BYPASS OFF"

    def _toggle_bypass(self, index):
        cam = self.settings["cameras"][index]
        cam["bypass"] = not cam["bypass"]
        self.engine.set_bypass(index, cam["bypass"])
        self._sync_detection_config()
        self.grid.refresh_bypass(index)
        runtime_config.save(self.settings)
        self.log(f"{runtime_config.PANE_TITLES[index]}: {self._bypass_text(index)}")
        editor = self.editors.get(index)
        if editor is not None:
            editor._refresh_status()

    def _open_editor(self, index):
        existing = self.editors.get(index)
        if existing is not None and existing.isVisible():
            existing.raise_()
            existing.activateWindow()
            return
        dlg = CameraEditorQt(self, index)
        self.editors[index] = dlg
        dlg.show()

    def _add_roi_point_at(self, cam, x, y):
        point = [max(0.0, min(1.0, x)), max(0.0, min(1.0, y))]
        draft = self.draft_roi[cam]
        if draft is None:
            draft = []
            self.draft_roi[cam] = draft
        draft.append(point)
        self._update_roi_status()

    def _finish_polygon(self, cam, ignored):
        draft = self.draft_roi[cam]
        if not draft or len(draft) < 3:
            self.log("ROI cần ít nhất 3 điểm.")
            return
        key = "ignored" if ignored else "rois"
        self.settings[key][cam].append(draft)
        self.draft_roi[cam] = None
        self._update_roi_status()
        kind = "vùng loại trừ" if ignored else "ROI"
        self.log(f"Đóng {kind} trên khung {cam + 1} ({len(draft)} điểm).")

    def log(self, message, event=False):
        now = datetime.now()
        line = f"[{now:%Y-%m-%d %H:%M:%S}] {message}"
        shown = f"[{now:%H:%M:%S}] {message}"
        if event:
            self._event_lines.append(shown)
            self.event_box.setPlainText("\n".join(self._event_lines))
            bar = self.event_box.verticalScrollBar()
        else:
            self._sys_lines.append(shown)
            self.sys_box.setPlainText("\n".join(self._sys_lines))
            bar = self.sys_box.verticalScrollBar()
        bar.setValue(bar.maximum())
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with (LOG_DIR / f"monitor-{now:%Y-%m-%d}.log").open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def _clear_log(self):
        self._event_lines.clear()
        self._sys_lines.clear()
        self.event_box.clear()
        self.sys_box.clear()

    def _set_indicator(self, text, color):
        self.indicator.setText(text)
        self.indicator.setStyleSheet(
            f"background:{color}; color:white; font-weight:bold; font-size:20px; padding:8px;"
        )

    def _update_roi_status(self):
        self._sync_detection_config()
        total = sum(len(p) for p in self.settings["rois"])
        ignored = sum(len(p) for p in self.settings["ignored"])
        draft = sum(1 for d in self.draft_roi if d)
        if total or ignored or draft:
            self.roi_lbl.setText(f"TRẠNG THÁI ROI: {total} vùng, {ignored} loại trừ")
            self.roi_lbl.setStyleSheet("color:#2ed573; font-family:Consolas; font-size:12px;")
        else:
            self.roi_lbl.setText("TRẠNG THÁI ROI: CHƯA VẼ")
            self.roi_lbl.setStyleSheet("color:#a4b0be; font-family:Consolas; font-size:12px;")

    def _publish_plc(self):
        samples = self.plc.take_reaction_samples()
        if samples:
            try:
                LOG_DIR.mkdir(parents=True, exist_ok=True)
                with (LOG_DIR / "reaction.jsonl").open("a", encoding="utf-8") as output:
                    for sample in samples:
                        output.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        print(f"[REACTION] camera={sample['pane'] + 1} revision={sample['revision']} "
                              f"frame→PLC ACK={sample['total_ms']:.1f} ms", flush=True)
            except OSError as exc:
                print(f"[REACTION] Không ghi được log: {exc}", file=sys.stderr, flush=True)
        for msg in self.engine.take_system_notes():
            self.log(msg)
        for msg in self.engine.take_notes():
            self.log(msg, event=True)
        for msg in self.plc.take_notes():
            self.log(msg)
        bits, ok_at, err = self.plc.snapshot()
        label = f"SLMP D word=0x{bits:04X} {bits:08b}"
        if not self.plc.cfg.get("enabled"):
            label += " (tắt)"
        elif err:
            label += f" LỖI {err}"
        elif ok_at:
            label += " OK"
        if label != self._plc_ui:
            self._plc_ui = label
            self.tcp_lbl.setText(label)

    def _stop_sources(self):
        self.engine.invalidate_sources()
        self._last_infer = {}
        self._last_seq = {}
        streams = list(set(self.streams.values()))
        self.streams = {}
        self.pane_sources = []
        self.images = [None] * 8
        self.last_stream_status = None
        for stream in streams:
            stream.stop.set()
        for stream in streams:
            closer = getattr(stream, "close", None)
            if closer is not None:
                closer()

    def stop_cameras(self):
        self._stop_sources()
        self._set_indicator("NOT CONNECTED", "#636e72")
        self.log("Đã STOP camera.")

    def start_cameras(self):
        try:
            config = json.loads(CAMERA_CONFIG.read_text(encoding="utf-8"))
            panes = config["panes"]
            sources = config["sources"]
            if (
                not isinstance(panes, list)
                or len(panes) != 8
                or not all(
                    isinstance(name, str) and name in sources
                    and isinstance(sources[name], str) and sources[name]
                    for name in panes
                )
            ):
                raise ValueError("Invalid camera mapping")
        except (OSError, ValueError, KeyError, TypeError):
            self.log("Không đọc được cấu hình camera; kiểm tra configs/cameras/monitor.json.")
            return
        if not self._ensure_model():
            return
        self._stop_sources()
        self.source_mode = "live"
        self.engine.configure_monitoring(
            self.settings["cameras"], self.plc.cfg.get("freshness_timeout_s"),
        )
        self.pane_sources = panes
        by_url = {}
        for name in panes:
            url = sources[name]
            if url not in by_url:
                by_url[url] = FrameGrabber(url)
            self.streams[name] = by_url[url]
        self._sync_detection_config()
        self._set_indicator("CONNECTING", "#f39c12")
        self.log(f"Đang mở {len(by_url)} nguồn RTSP cho {len(panes)} ô.")

    def _start_experiment(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Chọn video MP4 — mỗi file một khung",
            str(runtime_config.PROJECT_ROOT / "data" / "recordings"),
            "Video (*.mp4 *.avi *.mkv *.mov)",
        )
        if not paths:
            return
        if not self._ensure_model():
            return
        paths = list(paths)[: runtime_config.PANE_COUNT]
        self._stop_sources()
        self.source_mode = "experiment"
        self.engine.configure_monitoring(
            self.settings["cameras"][:len(paths)], self.plc.cfg.get("freshness_timeout_s"),
        )
        by_path = {}
        self.pane_sources = []
        for i, path in enumerate(paths):
            key = str(Path(path).resolve())
            if key not in by_path:
                by_path[key] = FrameGrabber(path)
            name = f"file_{i}"
            self.streams[name] = by_path[key]
            self.pane_sources.append(name)
        self._sync_detection_config()
        self._set_indicator("THỬ NGHIỆM", "#9b59b6")
        self.log(f"Thử nghiệm {len(by_path)} video CPU / {len(paths)} ô")

    def _ensure_model(self):
        if self.detector is not None:
            return True
        QApplication.processEvents()
        self._load_model()
        return self.detector is not None

    def _load_model(self):
        profile = active_profile(self.registry)
        self.log(f"Đang nạp {profile['name']} ({profile['kind']})...")
        self.hw_lbl.setText("HARDWARE: ĐANG NẠP ENGINE")
        QApplication.processEvents()
        try:
            import torch
            torch.cuda.init()
            torch.cuda.current_device()
            detector = load_detector(profile["path"], profile["kind"])
        except (ModelLoadError, Exception) as exc:
            self.engine.set_detector(None, "")
            self.log(f"Lỗi nạp model: {exc}")
            return
        old = self.detector
        self.detector = detector
        self.engine.set_detector(detector, profile.get("kind", ""))
        closer = getattr(old, "close", None)
        if closer is not None and old is not detector:
            closer()
        self.log(f"Đã nạp {profile['name']} ({profile['kind']}).")
        self.hw_lbl.setText("HARDWARE: CUDA / TensorRT")
        self.hw_lbl.setStyleSheet("color:#2ed573; font-family:Consolas; font-size:11px; font-weight:bold;")

    def _detect_key(self, pane):
        return pane

    def _sync_detection_config(self):
        streams = {i: self.streams[name] for i, name in enumerate(self.pane_sources)
                   if name in self.streams}
        self.engine.configure_sources(streams, self.settings["cameras"],
                                      self.settings["rois"], self.settings["ignored"])

    def _record_probe(self, show_ms, draw_ms, gap_ms, read_ms, index, qimg_ms=0.0, copy_ms=0.0):
        self._display_latency.record(show_ms=show_ms, draw_ms=draw_ms,
                                     qimage_ms=qimg_ms, preview_cpu_ms=copy_ms)

    def _refresh_latency(self):
        now = time.perf_counter()
        if now - self._last_latency_log < 30:
            return
        ai = self.engine.latency.snapshot()
        if not ai:
            return
        self._last_latency_log = now
        plc = self.plc.latency_snapshot()
        display = self._display_latency.snapshot()

        def fmt(metrics, key):
            sample = metrics.get(key)
            if sample is None:
                return "—"
            return f"{sample['p50_ms']:.1f}/{sample['p95_ms']:.1f}/{sample['max_ms']:.1f}"

        lines = [
            "ms: P50 / P95 / max (256 mẫu)",
            f"Tuổi ảnh→AI {fmt(ai, 'frame_age_ms')}",
            f"Copy/frame {fmt(ai, 'copy_frame_ms')}",
            f"Copy/batch {fmt(ai, 'copy_batch_ms')}",
            f"Predict tổng {fmt(ai, 'predict_ms')}",
            f"Pack CPU wall {fmt(ai, 'pack_ms')}",
            f"CPU chờ GPU {fmt(ai, 'trt_wait_cpu_ms')}",
            f"Pack GPU {fmt(ai, 'pack_gpu_ms')} | TRT {fmt(ai, 'trt_ms')}",
            f"NMS+D2H {fmt(ai, 'nms_ms')}",
            "Post CPU wall ms (gồm launch/chờ; không phải thời gian kernel GPU riêng):",
            f"  Scores/FP32 {fmt(ai, 'post_scores_ms')} | XYXY {fmt(ai, 'post_xyxy_ms')}",
            f"  Lọc confidence {fmt(ai, 'post_filter_ms')} | NMS {fmt(ai, 'post_nms_ms')}",
            f"  Gather sau NMS {fmt(ai, 'post_gather_ms')} | Meta CPU {fmt(ai, 'post_meta_ms')}",
            f"  Remap CPU {fmt(ai, 'post_remap_ms')} | Ghép tensor {fmt(ai, 'post_pack_ms')}",
            f"  D2H+NumPy (gồm chờ GPU) {fmt(ai, 'post_d2h_ms')} | Python list {fmt(ai, 'post_python_ms')}",
            "Post số lượng/batch: P50 / P95 / max (không phải ms)",
            f"  Ảnh {fmt(ai, 'post_images')} | Ứng viên {fmt(ai, 'post_candidates')}",
            f"  Qua confidence {fmt(ai, 'post_filtered')} | Sau NMS {fmt(ai, 'post_kept')}",
            f"ROI+word {fmt(ai, 'decision_ms')}",
            f"Ảnh→quyết định {fmt(ai, 'frame_to_decision_ms')}",
            f"PLC chờ {fmt(plc['metrics'], 'queue_ms')}",
            f"SLMP {fmt(plc['metrics'], 'transaction_ms')}",
            f"Lệnh→ACK {fmt(plc['metrics'], 'command_ms')}",
            f"Ảnh→UI {fmt(display, 'show_ms')}",
        ]
        print("[LATENCY]\n" + "\n".join(lines), flush=True)

    def _tick(self):
        if self.closing:
            return
        now = time.perf_counter()
        snapshots = {name: stream.latest() for name, stream in self.streams.items()}
        total_boxes = 0
        for index, name in enumerate(self.pane_sources):
            if name not in snapshots:
                continue
            snap = snapshots[name]
            sequence, frame, captured_at, gap_ms, read_ms = snap[:5]
            preview = snap[5] if len(snap) > 5 else getattr(self.streams.get(name), "preview", None)
            if frame is None:
                continue
            t0 = time.perf_counter()
            result, rev = self.engine.snapshot(self._detect_key(index))
            if result is not None:
                total_boxes += len(result["boxes"])
            if rev == self._last_rev[index] and self.images[index] is not None:
                continue
            locked = result.get("source_frame") if result else None
            rgb = pane_rgb(locked if locked is not None else frame,
                           self.display_config["preview_max_width"],
                           self.display_config["preview_max_height"],
                           None if locked is not None else preview)
            t_copy = time.perf_counter()
            if rgb is None:
                continue
            shown_seq = int(result.get("sequence") or sequence or 0) if result else (sequence or 0)
            shown_at = float(result.get("captured_at") or captured_at) if result else captured_at
            drawn = self._draw_rois(
                rgb, index, shown_at, gap_ms, shown_seq, draw_boxes=locked is not None and bool(result.get("valid")), result=result,
            )
            t_draw = time.perf_counter()
            overlay = np.ascontiguousarray(drawn, dtype=np.uint8)
            if overlay.ndim != 3 or overlay.shape[2] != 3 or overlay.size == 0:
                continue
            h, w = int(overlay.shape[0]), int(overlay.shape[1])
            self._keep[index] = overlay
            self.images[index] = QImage(
                overlay.data, w, h, int(overlay.strides[0]), QImage.Format.Format_RGB888
            ).copy()
            t_q = time.perf_counter()
            self._last_rev[index] = rev
            copy_ms = (t_copy - t0) * 1000
            draw_ms = (t_draw - t_copy) * 1000
            qimg_ms = (t_q - t_draw) * 1000
            stamp = float(result.get("captured_at") or captured_at) if result else captured_at
            show_ms = (time.perf_counter() - stamp) * 1000 if stamp else 0.0
            self._record_probe(
                show_ms, draw_ms, gap_ms, read_ms, index,
                qimg_ms=qimg_ms, copy_ms=copy_ms,
            )
            self._last_draw[index] = now
            times = self._fps_t[index]
            times.append(now)
            while times and times[0] < now - 1.0:
                times.pop(0)
            self._disp_fps[index] = float(len(times))
        self.grid.update()
        if self.pane_sources:
            self.count_lbl.setText(f"TOTAL DETECTED: {total_boxes}")
        self._publish_plc()
        self._refresh_latency()
        unique = set(self.streams.values())
        if not unique:
            return
        live = sum(s.latest()[1] is not None and not s.done.is_set() for s in unique)
        failed = sum(s.done.is_set() for s in unique)
        status = (live, failed, len(unique))
        if status != self.last_stream_status:
            if self.source_mode == "experiment":
                self._set_indicator(
                    "THỬ NGHIỆM LỖI" if failed else "THỬ NGHIỆM",
                    "#ff4757" if failed else "#9b59b6",
                )
            elif live == len(unique):
                self._set_indicator("VIDEO LIVE", "#00a8ff")
            elif failed:
                self._set_indicator("VIDEO DISCONNECTED", "#ff4757")
            else:
                self._set_indicator("CONNECTING", "#f39c12")
            self.log(f"Nguồn video: {live}/{len(unique)}; dừng: {failed}.")
            self.last_stream_status = status

    def _draw_rois(self, image, cam, captured_at=0.0, gap_ms=0.0, live_seq=0, draw_boxes=True, result=None):
        canvas = image
        height, width = canvas.shape[:2]

        def draw(polygons, color, closed=True):
            for polygon in polygons:
                pts = [(int(x * width), int(y * height)) for x, y in polygon]
                if len(pts) >= 2:
                    cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], closed, color, 2)

        draw(self.settings["rois"][cam], (57, 135, 229))
        draw(self.settings["ignored"][cam], (232, 67, 147))
        draft = self.draft_roi[cam]
        if draft:
            draw([draft], (46, 213, 115), closed=False)
            for x, y in draft:
                cv2.circle(canvas, (int(x * width), int(y * height)), 4, (46, 213, 115), -1)
        if result is None:
            result, _ = self.engine.snapshot(self._detect_key(cam))
        ai_seq = 0 if result is None else result.get("sequence", 0)
        raw = [] if result is None else result["boxes"]
        cam_cfg = self.settings["cameras"][cam]
        alert = bool(result.get("alert")) if result is not None else False
        lag = max(0, int(live_seq) - int(ai_seq)) if live_seq and ai_seq else 0
        if draw_boxes and live_seq == ai_seq and not cam_cfg.get("bypass"):
            rois = self.settings["rois"][cam]
            ignored = self.settings["ignored"][cam]
            flags = None if result is None else result.get("inside")
            for i, box in enumerate(raw):
                x1, y1, x2, y2, score = box[:5]
                if flags is not None and i < len(flags):
                    inside = bool(flags[i])
                else:
                    inside = center_in_roi(box, rois, ignored)
                color = (255, 0, 0) if inside and alert else (0, 180, 255)
                p1 = (int(x1 * width), int(y1 * height))
                p2 = (int(x2 * width), int(y2 * height))
                cx, cy = box_center(box)
                center = (int(cx * width), int(cy * height))
                cv2.rectangle(canvas, p1, p2, color, 2)
                cv2.circle(canvas, center, 5, color, -1)
                cv2.putText(
                    canvas, f"person {score:.2f}", (p1[0], max(14, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
                )
        fps = self._disp_fps[cam]
        ai_ms = 0.0 if result is None else result["ms"] * 1000
        wait_ms = 0.0 if result is None else result.get("wait_ms", 0.0)
        show_ms = (time.perf_counter() - captured_at) * 1000 if captured_at else 0.0
        cv2.putText(
            canvas, f"{fps:.0f} FPS  show {show_ms:.0f}ms  gap {gap_ms:.0f}",
            (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 140), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"AI {ai_ms:.0f}ms  wait {wait_ms:.0f}  lag {lag}f",
            (8, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 140), 1, cv2.LINE_AA,
        )
        return canvas

    def closeEvent(self, event):
        self.closing = True
        self.timer.stop()
        for dlg in list(self.editors.values()):
            dlg.close()
        self.engine.shutdown()
        self.plc.shutdown()
        self._stop_sources()
        event.accept()


def main():
    print("monitor Qt: giao dien giong Tk, ve 1-paint 960", flush=True)
    app = QApplication(sys.argv)
    win = MonitorQt()
    win.show()
    app.processEvents()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
