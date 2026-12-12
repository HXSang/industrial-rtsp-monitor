"""Keep detections whose person-center lies inside ROI and outside ignored polygons."""

from __future__ import annotations

import cv2
import numpy as np


def point_in_polygons(x: float, y: float, polygons) -> bool:
    point = (float(x), float(y))
    for polygon in polygons or []:
        if not polygon or len(polygon) < 3:
            continue
        contour = np.asarray(polygon, dtype=np.float32)
        if cv2.pointPolygonTest(contour, point, False) >= 0:
            return True
    return False


def roi_bounds(rois, pad=0.02):
    """Normalized axis-aligned crop around all ROI polygons, padded."""
    xs, ys = [], []
    for polygon in rois or []:
        for point in polygon:
            if isinstance(point, (list, tuple)) and len(point) == 2:
                xs.append(float(point[0]))
                ys.append(float(point[1]))
    if not xs:
        return None
    return [
        max(0.0, min(xs) - pad),
        max(0.0, min(ys) - pad),
        min(1.0, max(xs) + pad),
        min(1.0, max(ys) + pad),
    ]


def crop_roi(frame, rois, pad=0.02):
    """Return (crop_bgr, origin_xy, full_wh) or None if no ROI."""
    bounds = roi_bounds(rois, pad)
    if bounds is None or frame is None:
        return None
    height, width = frame.shape[:2]
    x1 = max(0, min(width - 1, int(bounds[0] * width)))
    y1 = max(0, min(height - 1, int(bounds[1] * height)))
    x2 = max(x1 + 1, min(width, int(bounds[2] * width)))
    y2 = max(y1 + 1, min(height, int(bounds[3] * height)))
    return frame[y1:y2, x1:x2], (x1, y1), (width, height)


def remap_boxes(boxes, origin, crop_size, full_size) -> list:
    ox, oy = origin
    cw, ch = crop_size
    fw, fh = full_size
    if fw < 1 or fh < 1:
        return []
    mapped = []
    for x1, y1, x2, y2, score in boxes:
        mapped.append([
            (x1 + ox) / fw,
            (y1 + oy) / fh,
            (x2 + ox) / fw,
            (y2 + oy) / fh,
            score,
        ])
    return mapped


def box_center(box):
    return (float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2


def center_in_roi(box, rois, ignored=None) -> bool:
    if not rois:
        return False
    cx, cy = box_center(box)
    if point_in_polygons(cx, cy, ignored):
        return False
    return point_in_polygons(cx, cy, rois)


def boxes_in_roi(boxes, rois, ignored=None) -> list:
    if not boxes:
        return []
    return [box for box in boxes if center_in_roi(box, rois, ignored)]


def update_occupancy(state, occupied: bool, person_frames: int, empty_frames: int) -> dict:
    """Count consecutive AI frames in/out of ROI, then set alert."""
    need_in = max(1, int(person_frames))
    need_out = max(1, int(empty_frames))
    if occupied:
        state["in"] = int(state.get("in", 0)) + 1
        state["empty"] = 0
        if state["in"] >= need_in:
            state["alert"] = True
    else:
        state["empty"] = int(state.get("empty", 0)) + 1
        if state["empty"] >= need_out:
            state["in"] = 0
            state["alert"] = False
    return state
