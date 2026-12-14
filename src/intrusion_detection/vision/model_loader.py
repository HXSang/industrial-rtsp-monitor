"""Load detector weights. Format is chosen from the file, not from the UI name.

.pt  -> Ultralytics YOLO
.pth -> RF-DETR (Roboflow), matching program/benchmark_model.py
.onnx -> ONNX Runtime

A matching library must be installed. The file extension is not enough if the
checkpoint was trained for a different architecture.
"""

from __future__ import annotations

from pathlib import Path


class ModelLoadError(RuntimeError):
    pass


def load_detector(path: str | Path, kind: str):
    path = Path(path)
    if not path.is_file():
        raise ModelLoadError(f"Không tìm thấy file: {path}")
    if kind == "rfdetr":
        return _load_rfdetr(path)
    if kind == "yolo":
        return _load_yolo(path)
    if kind == "onnx":
        return _load_onnx(path)
    if kind == "engine":
        return _load_engine(path)
    raise ModelLoadError(f"Không hỗ trợ loại model: {kind}")


def _load_rfdetr(path: Path):
    try:
        from rfdetr import RFDETRMedium
    except ImportError as error:
        raise ModelLoadError(
            "Thiếu thư viện rfdetr/torch. File .pth của nhà sản xuất là RF-DETR Medium, "
            "không nạp được bằng YOLO."
        ) from error
    model = RFDETRMedium(pretrain_weights=str(path))
    inference = getattr(model, "inference", None)
    if callable(inference):
        try:
            return inference(compile=False)
        except TypeError:
            return inference()
        except Exception:
            return model
    return model


def _load_yolo(path: Path):
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise ModelLoadError("Thiếu thư viện ultralytics để nạp file .pt (YOLO).") from error
    return YOLO(str(path))


def _load_engine(path: Path):
    try:
        from intrusion_detection.vision.tensorrt_yolo import TensorRTYOLO
    except ImportError as error:
        raise ModelLoadError("Thiếu TensorRT/torch CUDA để nạp file .engine.") from error
    try:
        return TensorRTYOLO(path)
    except Exception as error:
        raise ModelLoadError(f"Không nạp được TensorRT engine: {error}") from error


def _load_onnx(path: Path):
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise ModelLoadError("Thiếu onnxruntime để nạp file .onnx.") from error
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
