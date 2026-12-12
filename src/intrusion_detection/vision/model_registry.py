"""Persist model profiles. Files stay where they are; only paths are stored."""

from __future__ import annotations

import json
from pathlib import Path

SUPPORTED_SUFFIXES = (".pt", ".pth", ".onnx", ".engine")
PROJECT_ROOT = Path(__file__).resolve().parents[3]
REGISTRY_PATH = PROJECT_ROOT / "configs" / "models" / "registry.json"
MANUFACTURER_WEIGHTS = PROJECT_ROOT / "program" / "best.pth"
MANUFACTURER_INFO = PROJECT_ROOT / "program" / "best_info.json"
YOLO11S_ENGINE = PROJECT_ROOT / "models" / "exports" / "yolo11s.engine"


def detect_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    info_path = path.with_name("best_info.json") if path.name.startswith("best") else path.with_suffix(".json")
    if suffix == ".pth":
        if info_path.is_file():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                info = {}
            network = str(info.get("network", "") + info.get("model_class", "")).lower()
            if "rf-detr" in network or "rfdetr" in network:
                return "rfdetr"
        return "unknown"
    if suffix == ".pt":
        return "yolo"
    if suffix == ".onnx":
        return "onnx"
    if suffix == ".engine":
        return "engine"
    return "unknown"


def default_registry() -> dict:
    path = YOLO11S_ENGINE
    profile = {
        "name": path.stem,
        "path": str(path),
        "kind": "engine",
        "info": "",
    }
    return {"active": profile["name"], "profiles": [profile]}


def load_registry() -> dict:
    if not REGISTRY_PATH.is_file():
        data = default_registry()
        save_registry(data)
        return data
    try:
        data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        profiles = data.get("profiles")
        if not isinstance(profiles, list) or not profiles:
            raise ValueError("empty")
    except (OSError, ValueError, TypeError):
        data = default_registry()
        save_registry(data)
    return data


def save_registry(data: dict) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def names(data: dict) -> list[str]:
    return [p["name"] for p in data["profiles"] if isinstance(p, dict) and "name" in p]


def add_profile(data: dict, name: str, path: Path) -> dict:
    name = name.strip() or path.stem
    if any(p["name"] == name for p in data["profiles"]):
        raise ValueError("Tên model đã tồn tại.")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError("Chỉ nhận .pt, .pth, .onnx hoặc .engine.")
    if not path.is_file():
        raise ValueError("Không tìm thấy file model.")
    data["profiles"].append({
        "name": name,
        "path": str(path.resolve()),
        "kind": detect_kind(path),
        "info": "",
    })
    data["active"] = name
    save_registry(data)
    return data


def delete_profile(data: dict, name: str) -> dict:
    remaining = [p for p in data["profiles"] if p.get("name") != name]
    if len(remaining) == len(data["profiles"]):
        raise ValueError("Không có hồ sơ này.")
    if not remaining:
        raise ValueError("Phải giữ lại ít nhất một model.")
    data["profiles"] = remaining
    if data.get("active") == name:
        data["active"] = remaining[0]["name"]
    save_registry(data)
    return data


def active_profile(data: dict) -> dict:
    active = data.get("active")
    for profile in data["profiles"]:
        if profile.get("name") == active:
            return profile
    return data["profiles"][0]


def set_active_path(data: dict, path: Path) -> dict:
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError("Chỉ nhận .pt, .pth, .onnx hoặc .engine.")
    if not path.is_file():
        raise ValueError("Không tìm thấy file model.")
    profile = {
        "name": path.stem,
        "path": str(path.resolve()),
        "kind": detect_kind(path),
        "info": "",
    }
    data["profiles"] = [profile]
    data["active"] = profile["name"]
    save_registry(data)
    return data
