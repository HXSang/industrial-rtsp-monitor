"""Cua so cau hinh camera Qt — doi ung CameraEditor Tk, khong dung monitor_app."""

from __future__ import annotations

import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QVBoxLayout, QWidget,
)

from intrusion_detection.core import runtime_config
from intrusion_detection.gpu_pipeline.display import pane_rgb


class VideoView(QWidget):
    def __init__(self, editor: "CameraEditorQt"):
        super().__init__()
        self.editor = editor
        self.image = None
        self._keep = None
        self.setMinimumSize(320, 240)
        self.setStyleSheet("background:#111111;")

    def set_rgb(self, rgb):
        if rgb is None:
            self.image = None
            self.update()
            return
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
            return
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        self._keep = rgb
        self.image = QImage(
            rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888
        ).copy()
        self.update()

    def paintEvent(self, _event):
        from PySide6.QtGui import QColor, QPainter
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111111"))
        if self.image is None:
            painter.setPen(QColor("#888888"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Đang tải video...")
            return
        iw, ih = max(1, self.image.width()), max(1, self.image.height())
        scale = min(self.width() / iw, self.height() / ih)
        dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
        dx = (self.width() - dw) // 2
        dy = (self.height() - dh) // 2
        from PySide6.QtCore import QRect
        painter.drawImage(QRect(dx, dy, dw, dh), self.image)

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.RightButton:
            self.editor.finish_roi()
            return
        if event.button() != Qt.MouseButton.LeftButton or not self.editor.drawing:
            return
        w, h = max(1, self.width()), max(1, self.height())
        self.editor.app._add_roi_point_at(self.editor.pane, event.position().x() / w, event.position().y() / h)
        self.editor._refresh_status()


class CameraSettingsQt(QDialog):
    def __init__(self, editor: "CameraEditorQt"):
        super().__init__(editor)
        self.editor = editor
        self.app = editor.app
        self.pane = editor.pane
        self.setWindowTitle(f"Setting — {runtime_config.PANE_TITLES[self.pane]}")
        cam = self.app.settings["cameras"][self.pane]
        form = QFormLayout()
        self.fps = QLineEdit(str(cam.get("detect_fps", 10)))
        self.conf = QLineEdit(str(cam.get("confidence", 0.5)))
        self.person = QLineEdit(str(cam.get("person_frames", 1)))
        self.empty = QLineEdit(str(cam.get("empty_frames", 1)))
        self.plc_ms = QLineEdit(str(cam.get("plc_interval_ms", 200)))
        self.point = QComboBox()
        self.point.addItem("Tâm người (center)")
        form.addRow("Framerate nhận dạng", self.fps)
        form.addRow("Confidence", self.conf)
        form.addRow("Số frame nhận diện có người", self.person)
        form.addRow("Số frame xác nhận vùng đã trống", self.empty)
        form.addRow("Độ trễ gửi PLC (ms)", self.plc_ms)
        form.addRow("Điểm xét ROI", self.point)
        save = QPushButton("Lưu")
        save.clicked.connect(self._save)
        cancel = QPushButton("Hủy")
        cancel.clicked.connect(self.reject)
        row = QHBoxLayout()
        row.addWidget(save)
        row.addWidget(cancel)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(row)

    def _save(self):
        try:
            fps = max(1, int(self.fps.text()))
            conf = runtime_config.clamp_confidence(float(self.conf.text()))
            person = max(1, int(self.person.text()))
            empty = max(1, int(self.empty.text()))
            plc_ms = max(0, int(self.plc_ms.text()))
        except ValueError:
            self.app.log("Setting: giá trị không hợp lệ.")
            return
        cam = self.app.settings["cameras"][self.pane]
        cam.update(
            detect_fps=fps, confidence=conf,
            person_frames=person, empty_frames=empty, plc_interval_ms=plc_ms, roi_point="center",
        )
        self.app._sync_detection_config()
        runtime_config.save(self.app.settings)
        self.app.log(f"Đã lưu setting {runtime_config.PANE_TITLES[self.pane]}.")
        self.accept()


class CameraEditorQt(QDialog):
    def __init__(self, app, pane: int):
        super().__init__(app)
        self.app = app
        self.pane = pane
        self.drawing = True
        self.setWindowTitle(f"Cấu hình {runtime_config.PANE_TITLES[pane]}")
        self.resize(960, 640)
        layout = QVBoxLayout(self)
        self.video = VideoView(self)
        layout.addWidget(self.video, 1)
        self.status = QLabel()
        layout.addWidget(self.status)
        bar = QHBoxLayout()
        for text, fn in (
            ("Vẽ ROI", self.start_draw),
            ("ROI mới", self.new_roi),
            ("Bỏ điểm cuối", self.undo_point),
            ("Xóa ROI", self.clear_roi),
            ("Lưu ROI", self.save_roi),
            ("Setting", self.open_settings),
        ):
            btn = QPushButton(text)
            btn.clicked.connect(fn)
            bar.addWidget(btn)
        self.bypass_lbl = QLabel()
        bar.addWidget(self.bypass_lbl)
        layout.addLayout(bar)
        self._refresh_status()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._render)
        self.timer.start(self.app.display_config["refresh_interval_ms"])
        self.finished.connect(lambda _=0: self._on_close())

    def _on_close(self):
        self.timer.stop()
        self.app.editors.pop(self.pane, None)

    def _frame(self):
        if not self.app.pane_sources:
            return None, None, None
        name = self.app.pane_sources[self.pane]
        stream = self.app.streams.get(name)
        if stream is None:
            return None, None, None
        snap = stream.latest()
        seq, frame = snap[0], snap[1]
        preview = snap[5] if len(snap) > 5 else getattr(stream, "preview", None)
        return seq, frame, preview

    def _render(self):
        sequence, frame, preview = self._frame()
        if frame is None:
            return
        result, _ = self.app.engine.snapshot(self.app._detect_key(self.pane))
        locked = result.get("source_frame") if result else None
        rgb = pane_rgb(locked if locked is not None else frame,
                       self.app.display_config["preview_max_width"],
                       self.app.display_config["preview_max_height"],
                       None if locked is not None else preview)
        if rgb is None:
            return
        shown_seq = int(result.get("sequence") or sequence or 0) if result else (sequence or 0)
        drawn = self.app._draw_rois(
            rgb, self.pane, live_seq=shown_seq, draw_boxes=locked is not None and bool(result.get("valid")), result=result,
        )
        self.video.set_rgb(drawn)

    def start_draw(self):
        self.drawing = True
        self._refresh_status()

    def new_roi(self):
        self.app.draft_roi[self.pane] = []
        self.drawing = True
        self._refresh_status()

    def undo_point(self):
        draft = self.app.draft_roi[self.pane]
        if draft:
            draft.pop()
            if not draft:
                self.app.draft_roi[self.pane] = None
        elif self.app.settings["rois"][self.pane]:
            polygon = self.app.settings["rois"][self.pane][-1]
            if polygon:
                polygon.pop()
                if len(polygon) < 3:
                    self.app.settings["rois"][self.pane].pop()
        self._refresh_status()
        self.app._update_roi_status()

    def finish_roi(self):
        self.app._finish_polygon(self.pane, ignored=False)
        self._refresh_status()

    def clear_roi(self):
        self.app.settings["rois"][self.pane] = []
        self.app.settings["ignored"][self.pane] = []
        self.app.draft_roi[self.pane] = None
        self.app._update_roi_status()
        self._refresh_status()

    def save_roi(self):
        if self.app.draft_roi[self.pane] and len(self.app.draft_roi[self.pane]) >= 3:
            self.finish_roi()
        self.app._sync_detection_config()
        runtime_config.save(self.app.settings)
        self.app.log(f"Đã lưu ROI {runtime_config.PANE_TITLES[self.pane]}.")

    def open_settings(self):
        CameraSettingsQt(self).exec()
        self._refresh_status()

    def _refresh_status(self):
        cam = self.app.settings["cameras"][self.pane]
        bypass = "BYPASS ON" if cam["bypass"] else "BYPASS OFF"
        color = "#e84118" if cam["bypass"] else "#2ed573"
        self.bypass_lbl.setText(bypass)
        self.bypass_lbl.setStyleSheet(f"color:{color}; font-weight:bold;")
        rois = len(self.app.settings["rois"][self.pane])
        draft = len(self.app.draft_roi[self.pane] or [])
        self.status.setText(
            f"{runtime_config.PANE_TITLES[self.pane]}  |  {bypass}  |  ROI: {rois}  |  điểm nháp: {draft}  |  "
            "click trái thêm điểm, phải đóng ROI"
        )
