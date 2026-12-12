"""Stamp box + ROI tam tren preview nho (CPU resize roi H2D). Mot GPU voi TRT."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from intrusion_detection.gpu_pipeline.grabber import PREVIEW_MAX


def preview_rgb_cuda(image, out_w=PREVIEW_MAX, out_h=PREVIEW_MAX):
    """Ve preview RGB uint8 CUDA HWC, toi da PREVIEW_MAX. Khong upload HD."""
    if image is None:
        return None
    if getattr(image, "is_cuda", False):
        h, w = int(image.shape[0]), int(image.shape[1])
        step = max(1, int(max(h, w) / max(out_w, out_h)))
        return image[::step, ::step].contiguous()
    arr = np.ascontiguousarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return None
    h, w = arr.shape[:2]
    scale = min(out_w / max(1, w), out_h / max(1, h), 1.0)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(np.ascontiguousarray(rgb)).to(device="cuda", non_blocking=True)


def _polys_cuda(polygons, device):
    out = []
    for poly in polygons or []:
        if not poly or len(poly) < 3:
            continue
        p = torch.as_tensor(poly, device=device, dtype=torch.float32)
        if p.ndim != 2 or p.shape[0] < 3 or p.shape[1] != 2:
            continue
        out.append(p)
    return out


def _inside_polys(xy, polygons):
    n = xy.shape[0]
    inside = torch.zeros(n, dtype=torch.bool, device=xy.device)
    if n == 0 or not polygons:
        return inside
    x = xy[:, 0].unsqueeze(1)
    y = xy[:, 1].unsqueeze(1)
    for poly in polygons:
        xj = poly[:, 0]
        yj = poly[:, 1]
        xi = torch.roll(xj, 1)
        yi = torch.roll(yj, 1)
        denom = yj - yi
        denom = torch.where(denom.abs() < 1e-6, torch.full_like(denom, 1e-6), denom)
        cond = (yi > y) != (yj > y)
        xinter = (xj - xi) * (y - yi) / denom + xi
        hits = cond & (x < xinter)
        inside ^= hits.sum(dim=1) % 2 == 1
    return inside


def roi_hits_cuda(boxes, rois=None, ignored=None, device="cuda"):
    """Tam box vs ROI tren GPU. Tra (occupied, n_in, inside bool list). Khong ve anh."""
    if not boxes:
        return False, 0, []
    b = torch.as_tensor(boxes, device=device, dtype=torch.float32)
    if b.ndim == 1:
        b = b.unsqueeze(0)
    if not b.numel() or b.shape[-1] < 4:
        return False, 0, []
    cx = (b[:, 0] + b[:, 2]) * 0.5
    cy = (b[:, 1] + b[:, 3]) * 0.5
    xy = torch.stack([cx, cy], dim=1)
    in_roi = _inside_polys(xy, _polys_cuda(rois, xy.device))
    in_roi = in_roi & ~_inside_polys(xy, _polys_cuda(ignored, xy.device))
    n_in = int(in_roi.sum().item())
    return n_in > 0, n_in, [bool(v) for v in in_roi.detach().cpu().tolist()]


def stamp_preview_cuda(rgb, boxes, rois=None, ignored=None, out_w=PREVIEW_MAX, out_h=PREVIEW_MAX, preview=None):
    """boxes/ROI chuan hoa 0-1. preview: RGB CUDA HWC san. Tra (numpy, occupied, n_in)."""
    small = preview if preview is not None else preview_rgb_cuda(rgb, out_w, out_h)
    if small is None:
        return None, False, 0
    nh, nw = int(small.shape[0]), int(small.shape[1])
    img = small.permute(2, 0, 1).contiguous()
    device = img.device
    occupied = False
    n_in = 0
    if boxes:
        b = torch.as_tensor(boxes, device=device, dtype=torch.float32)
        if b.ndim == 1:
            b = b.unsqueeze(0)
        if b.numel() and b.shape[-1] >= 4:
            cx = (b[:, 0] + b[:, 2]) * 0.5
            cy = (b[:, 1] + b[:, 3]) * 0.5
            xy = torch.stack([cx, cy], dim=1)
            in_roi = _inside_polys(xy, _polys_cuda(rois, device))
            in_roi = in_roi & ~_inside_polys(xy, _polys_cuda(ignored, device))
            n_in = int(in_roi.sum().item())
            occupied = n_in > 0
            cyan = torch.tensor([0, 180, 255], device=device, dtype=img.dtype).view(3, 1, 1)
            red = torch.tensor([255, 0, 0], device=device, dtype=img.dtype).view(3, 1, 1)
            thick = 2
            for i in range(int(b.shape[0])):
                color = red if bool(in_roi[i]) else cyan
                x1 = max(0, min(nw - 1, int(b[i, 0] * nw)))
                y1 = max(0, min(nh - 1, int(b[i, 1] * nh)))
                x2 = max(x1 + 1, min(nw, int(b[i, 2] * nw)))
                y2 = max(y1 + 1, min(nh, int(b[i, 3] * nh)))
                img[:, y1:min(nh, y1 + thick), x1:x2] = color
                img[:, max(0, y2 - thick):y2, x1:x2] = color
                img[:, y1:y2, x1:min(nw, x1 + thick)] = color
                img[:, y1:y2, max(0, x2 - thick):x2] = color
                cxp = max(0, min(nw - 1, int(cx[i] * nw)))
                cyp = max(0, min(nh - 1, int(cy[i] * nh)))
                r = 3
                img[:, max(0, cyp - r):min(nh, cyp + r + 1), max(0, cxp - r):min(nw, cxp + r + 1)] = color
    preview_np = img.permute(1, 2, 0).contiguous().cpu().numpy()
    return preview_np, occupied, n_in
