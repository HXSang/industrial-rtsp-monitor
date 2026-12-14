"""Read function-specific operational settings from configs/*.json."""

from __future__ import annotations

import json
import math
from pathlib import Path

from intrusion_detection.core.runtime_config import PROJECT_ROOT

CONFIG_DIR = PROJECT_ROOT / "configs"


def load_positive_settings(name: str, integer_keys=()) -> dict:
    """Reject invalid settings rather than silently changing operational values."""
    path = CONFIG_DIR / name
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Không đọc được cấu hình {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: cấu hình phải là object JSON")
    for key, value in data.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"{path}: {key} phải là số dương hữu hạn")
        if key in integer_keys and not isinstance(value, int):
            raise ValueError(f"{path}: {key} phải là số nguyên dương")
    return data


def load_monitoring() -> dict:
    data = load_positive_settings("monitoring.json", ("health_check_interval_ms",))
    for key in ("freshness_timeout_s", "health_check_interval_ms"):
        if key not in data:
            raise ValueError(f"configs/monitoring.json: thiếu {key}")
    return data


def load_display() -> dict:
    keys = ("refresh_interval_ms", "preview_max_width", "preview_max_height", "log_max_lines")
    data = load_positive_settings("display.json", keys)
    for key in keys:
        if key not in data:
            raise ValueError(f"configs/display.json: thiếu {key}")
    return data
