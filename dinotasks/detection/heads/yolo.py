"""YOLO-style (dense, anchor-free) detection head -- multi-level capable.

FCOS/YOLOX-style: every cell predicts objectness, per-class logits, and a box as
4 distances (l,t,r,b) from the cell center. Works on a single feature map OR a
multi-level pyramid (see `dinotasks.detection.neck.SimpleFeaturePyramid`):

* `forward` takes a LIST of feature maps; per-level stride is inferred from
  `image_size / grid_h`. One shared stem + prediction conv is applied to every
  level (FCOS weight sharing), with a per-level learnable scale on the box branch.
* Multi-level **size-range assignment** (FCOS): each cell only takes GTs whose max
  center-to-edge distance falls in that level's range, so small objects route to
  fine levels (stride 8) and large objects to coarse levels (stride 32). With a
  single level the range is unrestricted -> identical to the original head.
* loss: objectness BCE over all cells + class BCE + GIoU box loss over positives.
* postprocess: score = sigmoid(obj)*sigmoid(cls), letterbox-inverse to original
  pixels, class-wise NMS.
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
        center_radius: float = 1.5,
    ):
        super().__init__(in_channels, num_classes)
        self.image_size = image_size
        self.center_radius = center_radius
        self.num_levels = len(in_channels)
        assert len(set(in_channels)) == 1, "all levels must share channel count (use the neck)"

        c = in_channels[0]
        stem = []
        for _ in range(n_stem_convs):
            stem += [nn.Conv2d(c, hidden_dim, 3, padding=1), nn.GroupNorm(32, hidden_dim), nn.SiLU(inplace=True)]
            c = hidden_dim
        self.stem = nn.Sequential(*stem)
        self.reg = nn.Conv2d(hidden_dim, 4, 1)
        self.obj = nn.Conv2d(hidden_dim, 1, 1)
        self.cls = nn.Conv2d(hidden_dim, num_classes, 1)
        # per-level learnable scale on the (exp) box branch, as in FCOS
        self.scales = nn.Parameter(torch.ones(self.num_levels))

        prior = 0.01
        b = -math.log((1 - prior) / prior)
        nn.init.constant_(self.obj.bias, b)
        nn.init.constant_(self.cls.bias, b)

    # ----------------------------------------------------------------- forward
    @staticmethod
    def _grid_points(gh: int, gw: int, stride: float, device) -> torch.Tensor:
        ys, xs = torch.meshgrid(torch.arange(gh, device=device), torch.arange(gw, device=device), indexing="ij")
        return torch.stack([(xs.reshape(-1) + 0.5) * stride, (ys.reshape(-1) + 0.5) * stride], dim=-1)

    @staticmethod
    def _decode(points: torch.Tensor, ltrb: torch.Tensor) -> torch.Tensor:
        cx, cy = points[:, 0], points[:, 1]
        l, t, r, b = ltrb.unbind(-1)
        return torch.stack([cx - l, cy - t, cx + r, cy + b], dim=-1)

    def forward(self, features: list[torch.Tensor]) -> dict:
        assert len(features) == self.num_levels, f"expected {self.num_levels} levels, got {len(features)}"
        device = features[0].device
        strides = [self.image_size / f.shape[-2] for f in features]
        # FCOS size-range boundaries by ascending stride: [-1, 64, 128, ..., inf]
        order = sorted(range(self.num_levels), key=lambda i: strides[i])
        bounds = [-1.0] + [64.0 * (2 ** k) for k in range(self.num_levels - 1)] + [1e8]
        rank = {lvl: r for r, lvl in enumerate(order)}

        ltrb_all, obj_all, cls_all, pts_all, lo_all, hi_all = [], [], [], [], [], []
        for i, f in enumerate(features):
            x = self.stem(f)
            b, _, gh, gw = x.shape
            stride = strides[i]
            reg = self.reg(x).permute(0, 2, 3, 1).reshape(b, gh * gw, 4)
            obj_all.append(self.obj(x).permute(0, 2, 3, 1).reshape(b, gh * gw))
            cls_all.append(self.cls(x).permute(0, 2, 3, 1).reshape(b, gh * gw, self.num_classes))
            ltrb_all.append((reg * self.scales[i]).clamp(-10, 10).exp() * stride)
            pts = self._grid_points(gh, gw, stride, device)
            pts_all.append(pts)
            n = pts.shape[0]
            lo, hi = bounds[rank[i]], bounds[rank[i] + 1]
            lo_all.append(torch.full((n,), lo, device=device))
            hi_all.append(torch.full((n,), hi, device=device))

        return {
            "ltrb": torch.cat(ltrb_all, dim=1),       # [B, N, 4]
            "obj": torch.cat(obj_all, dim=1),         # [B, N]
            "cls": torch.cat(cls_all, dim=1),         # [B, N, nc]
            "points": torch.cat(pts_all, dim=0),      # [N, 2]
            "range_lo": torch.cat(lo_all, dim=0),     # [N]
            "range_hi": torch.cat(hi_all, dim=0),     # [N]
            "strides": torch.cat([torch.full((p.shape[0],), s, device=device)
                                  for p, s in zip(pts_all, strides)], dim=0),  # [N]
        }

    # -------------------------------------------------------------- assignment
    @torch.no_grad()
    def _assign(self, out: dict, gt_boxes: torch.Tensor):
        points, lo, hi, stride = out["points"], out["range_lo"], out["range_hi"], out["strides"]
        n = points.shape[0]
        device = points.device
        if gt_boxes.numel() == 0:
            return torch.zeros(n, dtype=torch.bool, device=device), torch.zeros(n, dtype=torch.long, device=device)

        cx, cy = points[:, 0], points[:, 1]
        x0, y0, x1, y1 = gt_boxes.unbind(-1)
        l = cx[:, None] - x0[None]; t = cy[:, None] - y0[None]
        r = x1[None] - cx[:, None]; b = y1[None] - cy[:, None]
        inside = (l > 0) & (t > 0) & (r > 0) & (b > 0)                 # [N, G]
        max_dist = torch.stack([l, t, r, b], -1).max(-1).values        # [N, G]
        in_range = (max_dist >= lo[:, None]) & (max_dist <= hi[:, None])

        gcx, gcy = (x0 + x1) / 2, (y0 + y1) / 2
        radius = (self.center_radius * stride)[:, None]
        near = ((cx[:, None] - gcx[None]).abs() < radius) & ((cy[:, None] - gcy[None]).abs() < radius)
        candidate = inside & near & in_range

        areas = (x1 - x0) * (y1 - y0)
        cost = torch.where(candidate, areas[None].expand(n, -1),
                           torch.full((n, gt_boxes.shape[0]), float("inf"), device=device, dtype=areas.dtype))
        # guarantee every GT a positive: force its nearest cell center
        dist2 = (cx[:, None] - gcx[None]) ** 2 + (cy[:, None] - gcy[None]) ** 2
        nearest = dist2.argmin(dim=0)
        cost[nearest, torch.arange(gt_boxes.shape[0], device=device)] = areas - 1e6

        best, assigned = cost.min(dim=1)
        return torch.isfinite(best), assigned

    # ----------------------------------------------------------------- loss
    def loss(self, outputs: dict, targets: list[dict]) -> dict[str, torch.Tensor]:
        boxes_pred = self._decode(outputs["points"], outputs["ltrb"])     # [B, N, 4]
        obj, cls = outputs["obj"], outputs["cls"]
        device = obj.device

        obj_targets = torch.zeros_like(obj)
        box_loss = cls_loss = boxes_pred.sum() * 0.0
        num_pos = 0
        for i, t in enumerate(targets):
            gt_boxes = t["boxes"].to(device=device, dtype=boxes_pred.dtype)
            gt_labels = t["labels"].to(device)
            pos_mask, assigned = self._assign(outputs, gt_boxes)
            obj_targets[i][pos_mask] = 1.0
            if pos_mask.any():
                p = pos_mask.nonzero(as_tuple=True)[0]
                g = assigned[p]
                num_pos += int(p.numel())
                giou = generalized_box_iou(boxes_pred[i][p], gt_boxes[g])
                box_loss = box_loss + (1 - torch.diag(giou)).sum()
                cls_t = torch.zeros((p.numel(), self.num_classes), device=device, dtype=cls.dtype)
                cls_t[torch.arange(p.numel()), gt_labels[g]] = 1.0
                cls_loss = cls_loss + F.binary_cross_entropy_with_logits(cls[i][p], cls_t, reduction="sum")

        num_pos = max(num_pos, 1)
        obj_loss = F.binary_cross_entropy_with_logits(obj, obj_targets, reduction="sum") / num_pos
        return {"loss_obj": obj_loss, "loss_cls": cls_loss / num_pos, "loss_box": 5.0 * box_loss / num_pos}

    # -------------------------------------------------------------- inference
    @torch.no_grad()
    def postprocess(
        self, outputs: dict, image_sizes: list[tuple[int, int]], score_thresh: float = 0.05,
        nms_iou: float = 0.6, max_det: int = 300,
    ) -> list[dict]:
        boxes = self._decode(outputs["points"], outputs["ltrb"])          # [B, N, 4] in image_size frame
        scores_all = outputs["obj"].sigmoid()[..., None] * outputs["cls"].sigmoid()

        results = []
        for b, (h, w) in enumerate(image_sizes):
            sc = scores_all[b]
            bx = boxes[b] * (max(h, w) / self.image_size)                 # letterbox inverse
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
