"""YOLO-style (dense, anchor-free) detection head.

FCOS/YOLOX-style detector on a single frozen DINOv3 feature map: every cell
predicts an objectness, per-class logits, and a box as 4 distances (l,t,r,b) from
the cell center. Far more sample-efficient than DETR on small datasets -- dense
supervision means every cell gets a learning signal each step.

Pipeline:
  * decode: box = (cx-l, cy-t, cx+r, cy+b), with (cx,cy) the cell center in input
    pixels and l,t,r,b = exp(raw) (positive distances).
  * assign (label assignment): a cell is positive if its center falls inside a GT
    box (with a center-sampling radius); on overlap it takes the smallest-area GT.
    Every GT is guaranteed >=1 positive (nearest cell fallback).
  * loss: objectness BCE over all cells + class BCE over positives + GIoU box loss
    over positives.
  * postprocess: score = sigmoid(obj) * sigmoid(cls), then class-wise NMS.

Single feature level for now (plain ViT is single-scale); a multi-level "simple
feature pyramid" can be added later for a wider object-size range.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms

from .base import DetectionHead
from ..box_ops import generalized_box_iou


class YoloHead(DetectionHead):
    def __init__(
        self,
        in_channels: list[int],
        num_classes: int,
        image_size: int = 1024,
        hidden_dim: int = 256,
        n_stem_convs: int = 2,
        center_radius: float = 1.5,   # center-sampling radius in cells
    ):
        super().__init__(in_channels, num_classes)
        self.image_size = image_size
        self.center_radius = center_radius

        c = in_channels[-1]           # single (last) level
        stem = []
        for _ in range(n_stem_convs):
            stem += [nn.Conv2d(c, hidden_dim, 3, padding=1), nn.GroupNorm(32, hidden_dim), nn.SiLU(inplace=True)]
            c = hidden_dim
        self.stem = nn.Sequential(*stem)
        self.reg = nn.Conv2d(hidden_dim, 4, 1)          # l,t,r,b (raw)
        self.obj = nn.Conv2d(hidden_dim, 1, 1)
        self.cls = nn.Conv2d(hidden_dim, num_classes, 1)

        # focal-style bias init: start predicting low obj/cls prob (many negatives)
        prior = 0.01
        b = -math.log((1 - prior) / prior)
        nn.init.constant_(self.obj.bias, b)
        nn.init.constant_(self.cls.bias, b)

    # ----------------------------------------------------------------- forward
    def forward(self, features: list[torch.Tensor]) -> dict:
        x = self.stem(features[-1])                      # [B, hid, gh, gw]
        b, _, gh, gw = x.shape
        stride = self.image_size / gh                    # square input

        reg = self.reg(x).permute(0, 2, 3, 1).reshape(b, gh * gw, 4)
        obj = self.obj(x).permute(0, 2, 3, 1).reshape(b, gh * gw)
        cls = self.cls(x).permute(0, 2, 3, 1).reshape(b, gh * gw, self.num_classes)

        ltrb = reg.clamp(-10, 10).exp() * stride         # positive distances (px)
        points = self._grid_points(gh, gw, stride, x.device)  # [N, 2] cell centers
        return {"ltrb": ltrb, "obj": obj, "cls": cls, "points": points, "stride": stride}

    @staticmethod
    def _grid_points(gh: int, gw: int, stride: float, device) -> torch.Tensor:
        ys, xs = torch.meshgrid(torch.arange(gh, device=device), torch.arange(gw, device=device), indexing="ij")
        cx = (xs.reshape(-1) + 0.5) * stride
        cy = (ys.reshape(-1) + 0.5) * stride
        return torch.stack([cx, cy], dim=-1)             # [N, 2]

    @staticmethod
    def _decode(points: torch.Tensor, ltrb: torch.Tensor) -> torch.Tensor:
        """points [N,2], ltrb [...,N,4] -> xyxy boxes [...,N,4]."""
        cx, cy = points[:, 0], points[:, 1]
        l, t, r, b = ltrb.unbind(-1)
        return torch.stack([cx - l, cy - t, cx + r, cy + b], dim=-1)

    # -------------------------------------------------------------- assignment
    @torch.no_grad()
    def _assign(self, points: torch.Tensor, gt_boxes: torch.Tensor, stride: float):
        """Return (pos_mask [N], assigned_gt_idx [N]) for one image.

        A cell is positive if its center lies inside a GT box AND within
        center_radius*stride of the GT center; ties -> smallest-area GT. Each GT
        also claims its nearest cell so tiny objects always get a positive.
        """
        n = points.shape[0]
        device = points.device
        if gt_boxes.numel() == 0:
            return torch.zeros(n, dtype=torch.bool, device=device), torch.zeros(n, dtype=torch.long, device=device)

        cx, cy = points[:, 0], points[:, 1]                       # [N]
        x0, y0, x1, y1 = gt_boxes.unbind(-1)                      # [G]
        # inside-box test: [N, G]
        inside = (
            (cx[:, None] > x0[None]) & (cx[:, None] < x1[None]) &
            (cy[:, None] > y0[None]) & (cy[:, None] < y1[None])
        )
        # center-sampling: cell center near GT center
        gcx, gcy = (x0 + x1) / 2, (y0 + y1) / 2
        radius = self.center_radius * stride
        near = (
            (cx[:, None] - gcx[None]).abs() < radius) & ((cy[:, None] - gcy[None]).abs() < radius
        )
        candidate = inside & near                                  # [N, G]

        areas = (x1 - x0) * (y1 - y0)                              # [G]
        cost = torch.where(candidate, areas[None].expand(n, -1), torch.full_like(candidate, float("inf"), dtype=areas.dtype))

        # guarantee every GT gets its nearest cell
        dist2 = (cx[:, None] - gcx[None]) ** 2 + (cy[:, None] - gcy[None]) ** 2  # [N,G]
        nearest_cell = dist2.argmin(dim=0)                        # [G]
        cost[nearest_cell, torch.arange(gt_boxes.shape[0], device=device)] = areas - 1e6  # force-pick

        best_area, assigned = cost.min(dim=1)                     # [N]
        pos_mask = torch.isfinite(best_area)
        return pos_mask, assigned

    # ----------------------------------------------------------------- loss
    def loss(self, outputs: dict, targets: list[dict]) -> dict[str, torch.Tensor]:
        points, stride = outputs["points"], outputs["stride"]
        obj, cls, ltrb = outputs["obj"], outputs["cls"], outputs["ltrb"]
        boxes_pred = self._decode(points, ltrb)                   # [B, N, 4]
        device = obj.device

        obj_targets = torch.zeros_like(obj)
        box_loss = cls_loss = boxes_pred.sum() * 0.0
        num_pos = 0
        for i, t in enumerate(targets):
            gt_boxes = t["boxes"].to(device=device, dtype=boxes_pred.dtype)
            gt_labels = t["labels"].to(device)
            pos_mask, assigned = self._assign(points, gt_boxes, stride)
            obj_targets[i][pos_mask] = 1.0
            if pos_mask.any():
                p = pos_mask.nonzero(as_tuple=True)[0]
                g = assigned[p]
                num_pos += int(p.numel())
                # box GIoU loss on positives
                giou = generalized_box_iou(boxes_pred[i][p], gt_boxes[g])
                box_loss = box_loss + (1 - torch.diag(giou)).sum()
                # class BCE on positives (one-hot)
                cls_t = torch.zeros((p.numel(), self.num_classes), device=device, dtype=cls.dtype)
                cls_t[torch.arange(p.numel()), gt_labels[g]] = 1.0
                cls_loss = cls_loss + F.binary_cross_entropy_with_logits(cls[i][p], cls_t, reduction="sum")

        num_pos = max(num_pos, 1)
        obj_loss = F.binary_cross_entropy_with_logits(obj, obj_targets, reduction="sum") / num_pos
        return {
            "loss_obj": obj_loss,
            "loss_cls": cls_loss / num_pos,
            "loss_box": 5.0 * box_loss / num_pos,
        }

    # -------------------------------------------------------------- inference
    @torch.no_grad()
    def postprocess(
        self, outputs: dict, image_sizes: list[tuple[int, int]], score_thresh: float = 0.05,
        nms_iou: float = 0.6, max_det: int = 300,
    ) -> list[dict]:
        points, ltrb = outputs["points"], outputs["ltrb"]
        boxes = self._decode(points, ltrb)                       # [B, N, 4] in image_size frame
        scores_all = outputs["obj"].sigmoid()[..., None] * outputs["cls"].sigmoid()  # [B, N, nc]

        results = []
        for b, (h, w) in enumerate(image_sizes):
            sc = scores_all[b]                                   # [N, nc]
            # letterbox inverse: content was scaled by ratio = image_size/max(h,w),
            # padded bottom/right, so undo with a single uniform factor.
            bx = boxes[b] * (max(h, w) / self.image_size)        # -> original frame
            bx[:, 0::2] = bx[:, 0::2].clamp(0, w)
            bx[:, 1::2] = bx[:, 1::2].clamp(0, h)
            n, nc = sc.shape
            box_rep = bx[:, None, :].expand(n, nc, 4).reshape(-1, 4)
            cls_rep = torch.arange(nc, device=bx.device)[None].expand(n, nc).reshape(-1)
            sc_flat = sc.reshape(-1)
            keep = sc_flat > score_thresh
            box_rep, cls_rep, sc_flat = box_rep[keep], cls_rep[keep], sc_flat[keep]
            if box_rep.numel():
                k = batched_nms(box_rep, sc_flat, cls_rep, nms_iou)[:max_det]
                results.append({"boxes": box_rep[k], "scores": sc_flat[k], "labels": cls_rep[k]})
            else:
                empty = torch.empty(0, device=bx.device)
                results.append({"boxes": empty.reshape(0, 4), "scores": empty, "labels": empty.long()})
        return results
