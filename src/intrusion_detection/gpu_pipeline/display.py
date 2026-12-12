"""CUDA RGB -> numpy cho Tk. Resize tren GPU roi moi D2H."""

from __future__ import annotations

import cv2
import numpy as np


def frame_to_bgr(frame):
    if frame is None:
        return None
    if not getattr(frame, "is_cuda", False):
        return frame
    rgb = frame.detach().cpu().numpy()
    return np.ascontiguousarray(rgb[:, :, ::-1])


def pane_rgb(frame, width, height, preview=None):
    if width < 2 or height < 2:
        return None
    if preview is not None:
        ph, pw = preview.shape[:2]
        ratio = min(width / pw, height / ph)
        size = (max(1, int(pw * ratio)), max(1, int(ph * ratio)))
        return cv2.resize(preview, size, interpolation=cv2.INTER_LINEAR)
    return frame_to_rgb_preview(frame, width, height)


def frame_to_rgb_preview(frame, width, height):
    """RGB uint8 numpy dung ve Tk, kich thuoc o hien thi."""
    if frame is None or width < 2 or height < 2:
        return None
    if getattr(frame, "is_cuda", False):
        h, w = int(frame.shape[0]), int(frame.shape[1])
        step = max(1, int(max(h / height, w / width)))
        rgb = frame[::step, ::step].contiguous().cpu().numpy()
        return np.ascontiguousarray(rgb)
    ratio = min(width / frame.shape[1], height / frame.shape[0])
    size = (max(1, int(frame.shape[1] * ratio)), max(1, int(frame.shape[0] * ratio)))
    small = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
