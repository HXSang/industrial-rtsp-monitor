"""Persist monitor controls: confidence, alert, ROI, save flags."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "configs" / "models" / "runtime.json"
PANE_COUNT = 8
PANE_TITLES = [
    "CAM 1", "CAM 2", "CAM 3", "CAM 4",
    "THERMAL 1 | COLOR", "THERMAL 1 | THERMAL",
    "THERMAL 2 | COLOR", "THERMAL 2 | THERMAL",
]


def camera_defaults() -> dict:
    return {
        "bypass": False,
        "detect_fps": 10,
        "confidence": 0.70,
        "person_frames": 1,
        "empty_frames": 1,
        "plc_interval_ms": 200,
        "roi_point": "center",
    }


def defaults() -> dict:
    return {
        "confidence": 0.70,
        "alert_hits": 2,
        "alert_window": 2,
        "alert_clear_s": 0.3,
        "auto_save_ng": False,
        "auto_save_ng_marked": True,
        "rois": [[] for _ in range(PANE_COUNT)],
        "ignored": [[] for _ in range(PANE_COUNT)],
        "cameras": [camera_defaults() for _ in range(PANE_COUNT)],
    }


def load() -> dict:
    data = defaults()
    if not CONFIG_PATH.is_file():
        save(data)
        return data
    try:
        loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return data
    if not isinstance(loaded, dict):
        return data
    data.update({k: loaded[k] for k in data if k in loaded})
    data["rois"] = _polygons(loaded.get("rois"))
    data["ignored"] = _polygons(loaded.get("ignored"))
    data["cameras"] = _cameras(loaded.get("cameras"))
    return data


def save(data: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_alert(hits_text: str, window_text: str, clear_text: str) -> tuple[int, int, float]:
    hits = int(hits_text)
    window = int(window_text)
    clear_s = float(clear_text)
    if hits < 1 or window < 1 or hits > window:
        raise ValueError("ALERT: số lần thấy phải từ 1 đến số lượt.")
    if clear_s < 0:
        raise ValueError("ALERT: thời gian tắt không được âm.")
    return hits, window, clear_s


def clamp_confidence(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _polygons(raw) -> list:
    panes = [[] for _ in range(PANE_COUNT)]
    if not isinstance(raw, list):
        return panes
    for index, pane in enumerate(raw[:PANE_COUNT]):
        if not isinstance(pane, list):
            continue
        cleaned = []
        for polygon in pane:
            if not isinstance(polygon, list) or len(polygon) < 3:
                continue
            points = []
            for point in polygon:
                if isinstance(point, (list, tuple)) and len(point) == 2:
                    points.append([float(point[0]), float(point[1])])
            if len(points) >= 3:
                cleaned.append(points)
        panes[index] = cleaned
    return panes


def _cameras(raw) -> list:
    cameras = [camera_defaults() for _ in range(PANE_COUNT)]
    if not isinstance(raw, list):
        return cameras
    for index, item in enumerate(raw[:PANE_COUNT]):
        if not isinstance(item, dict):
            continue
        merged = camera_defaults()
        merged.update({k: item[k] for k in merged if k in item})
        merged["bypass"] = bool(merged["bypass"])
        merged["roi_point"] = "center"
        for key in ("detect_fps", "person_frames", "empty_frames", "plc_interval_ms"):
            try:
                merged[key] = max(0 if key == "plc_interval_ms" else 1, int(merged[key]))
            except (TypeError, ValueError):
                merged[key] = camera_defaults()[key]
        merged["confidence"] = clamp_confidence(merged.get("confidence", 0.70))
        cameras[index] = merged
    return cameras
