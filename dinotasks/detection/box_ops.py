"""Box format conversions and IoU/GIoU.

Self-contained (the DINOv3 submodule's box_ops is trimmed for inference and lacks
GIoU). Ported from the canonical facebookresearch/detr.

Box formats:
* xyxy   -- (x0, y0, x1, y1)
* cxcywh -- (center_x, center_y, w, h)
"""

from __future__ import annotations

import torch
from torchvision.ops.boxes import box_area


def box_cxcywh_to_xyxy(x: torch.Tensor) -> torch.Tensor:
    x_c, y_c, w, h = x.unbind(-1)
    b = [x_c - 0.5 * w, y_c - 0.5 * h, x_c + 0.5 * w, y_c + 0.5 * h]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x: torch.Tensor) -> torch.Tensor:
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
    return torch.stack(b, dim=-1)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor):
    """Pairwise IoU between two sets of xyxy boxes. Returns (iou, union)."""
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

    union = area1[:, None] + area2 - inter
    iou = inter / union
    return iou, union


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Generalized IoU (https://giou.stanford.edu/) for xyxy boxes.

    Returns an [N, M] matrix. Boxes must be well-formed (x1>=x0, y1>=y0).
    """
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all(), "boxes1 not well-formed (xyxy)"
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all(), "boxes2 not well-formed (xyxy)"
    iou, union = box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    area = wh[:, :, 0] * wh[:, :, 1]

    return iou - (area - union) / area
