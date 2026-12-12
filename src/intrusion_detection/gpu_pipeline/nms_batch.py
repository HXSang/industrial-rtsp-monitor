"""NMS batch: topk GPU, batched_nms, mot lan D2H. Khong mask.any() sync."""

from __future__ import annotations

import torch
from torchvision.ops import batched_nms, nms

PERSON_CLASS = 0
MAX_DET = 50


def decode_person_batch(pred, meta, conf, iou=0.45, max_det=MAX_DET):
    n = int(pred.shape[0])
    if n == 0:
        return []
    device = pred.device
    scores = pred[:, 4 + PERSON_CLASS]
    k = min(int(max_det), int(scores.shape[1]))
    top_sc, top_idx = scores.topk(k, dim=1)
    xywh = pred[:, :4].gather(2, top_idx.unsqueeze(1).expand(-1, 4, -1)).float()
    top_sc = top_sc.float()
    x, y, w, h = xywh.unbind(1)
    xyxy = torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dim=2)
    if n == 1:
        sc = top_sc[0]
        keep = sc >= conf
        boxes = xyxy[0][keep]
        sc = sc[keep]
        if boxes.numel():
            idx = nms(boxes, sc, iou)
            boxes, sc = boxes[idx], sc[idx]
            b_idx = torch.zeros(boxes.shape[0], device=device, dtype=torch.long)
        else:
            return [[]]
    else:
        b_idx, j_idx = torch.where(top_sc >= conf)
        boxes = xyxy[b_idx, j_idx]
        sc = top_sc[b_idx, j_idx]
        keep = batched_nms(boxes, sc, b_idx, iou)
        boxes, sc, b_idx = boxes[keep], sc[keep], b_idx[keep]
    info = torch.as_tensor(meta, device=device, dtype=torch.float32)
    s = info[b_idx, 0].clamp(min=1e-6)
    px, py = info[b_idx, 1], info[b_idx, 2]
    bw, bh = info[b_idx, 3], info[b_idx, 4]
    boxes[:, 0] = ((boxes[:, 0] - px) / s).clamp(min=0).minimum(bw)
    boxes[:, 1] = ((boxes[:, 1] - py) / s).clamp(min=0).minimum(bh)
    boxes[:, 2] = ((boxes[:, 2] - px) / s).clamp(min=0).minimum(bw)
    boxes[:, 3] = ((boxes[:, 3] - py) / s).clamp(min=0).minimum(bh)
    packed = torch.cat(
        [boxes, sc.unsqueeze(1), b_idx.unsqueeze(1).to(dtype=boxes.dtype)], dim=1
    ).detach().cpu().numpy()
    results = [[] for _ in range(n)]
    if packed.size:
        bids = packed[:, 5].astype(int)
        for i in range(n):
            results[i] = packed[bids == i, :5].tolist()
    return results
