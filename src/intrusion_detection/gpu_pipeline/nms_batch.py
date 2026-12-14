"""NMS batch: confidence filter, batched_nms, mot lan D2H. Khong topk."""

from __future__ import annotations

import time

import numpy as np
import torch
from torchvision.ops import batched_nms, nms

PERSON_CLASS = 0


def decode_person_batch(pred, meta, conf, iou=0.45, timings=None):
    # Host wall time: GPU launches, implicit waits and CPU scheduling included.
    # No extra CUDA synchronization; a later stage can pay for earlier kernels.
    stages = ("scores", "xyxy", "filter", "nms", "gather", "meta",
              "remap", "pack", "d2h", "python")
    if timings is not None:
        timings.update({f"post_{stage}_ms": 0.0 for stage in stages})
        timings.update(post_images=0, post_candidates=0, post_filtered=0, post_kept=0)
    last = time.perf_counter()

    def mark(stage):
        nonlocal last
        now = time.perf_counter()
        if timings is not None:
            timings[f"post_{stage}_ms"] = (now - last) * 1000
        last = now

    n = int(pred.shape[0])
    if n == 0:
        return []
    device = pred.device
    scores = pred[:, 4 + PERSON_CLASS].float()
    mark("scores")
    if n == 1:
        # Reusing a boolean mask twice would run CUDA nonzero (and sync) twice.
        j_idx = torch.where(scores[0] >= conf)[0]
        xywh = pred[0, :4].transpose(0, 1).index_select(0, j_idx).float()
        sc = scores[0].index_select(0, j_idx)
        b_idx = torch.zeros(sc.shape[0], device=device, dtype=torch.long)
    else:
        b_idx, j_idx = torch.where(scores >= conf)
        xywh = pred.permute(0, 2, 1)[b_idx, j_idx, :4].float()
        sc = scores[b_idx, j_idx]
    mark("filter")
    filtered = int(sc.shape[0])
    if filtered == 0:
        if timings is not None:
            timings.update(post_images=n, post_candidates=int(scores.numel()))
        return [[] for _ in range(n)]
    x, y, w, h = xywh.unbind(1)
    boxes = torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dim=1)
    mark("xyxy")
    if n == 1:
        keep = nms(boxes, sc, iou)
    else:
        keep = batched_nms(boxes, sc, b_idx, iou)
    mark("nms")
    boxes, sc, b_idx = boxes[keep], sc[keep], b_idx[keep]
    mark("gather")
    packed = torch.cat(
        [boxes, sc.unsqueeze(1), b_idx.unsqueeze(1).to(dtype=boxes.dtype)], dim=1
    ).detach()
    mark("pack")
    packed = packed.cpu().numpy()
    mark("d2h")
    info = np.asarray(meta, dtype=np.float32)
    bids = packed[:, 5].astype(int)
    mark("meta")
    selected = info[bids]
    scale = np.maximum(selected[:, 0], np.float32(1e-6))
    coords = packed[:, :4]
    coords[:, 0::2] -= selected[:, 1:2]
    coords[:, 1::2] -= selected[:, 2:3]
    coords /= scale[:, None]
    np.maximum(coords, 0, out=coords)
    np.minimum(coords[:, 0::2], selected[:, 3:4], out=coords[:, 0::2])
    np.minimum(coords[:, 1::2], selected[:, 4:5], out=coords[:, 1::2])
    mark("remap")
    results = [[] for _ in range(n)]
    for i in range(n):
        results[i] = packed[bids == i, :5].tolist()
    mark("python")
    if timings is not None:
        timings.update(post_images=n, post_candidates=int(scores.numel()),
                       post_filtered=filtered, post_kept=int(packed.shape[0]))
    return results
