"""DETR-style detection head.

Set-prediction detector on a frozen DINOv3 feature map: learnable object queries
cross-attend the patch features through a transformer decoder; a Hungarian
matcher pairs each query to at most one ground-truth box; the loss is the
canonical DETR criterion (classification CE + box L1 + GIoU). No anchors, no NMS.

Implementation follows facebookresearch/detr (softmax classifier with an explicit
"no-object" class), adapted to:
  * a single feature level (plain ViT is single-scale), and
  * the `DetectionHead` interface (boxes are absolute xyxy pixels in/out).

Simplifications vs upstream DETR (documented; safe first version):
  * no auxiliary decoder-layer losses (uses nn.TransformerDecoder final output);
  * boxes normalized by a fixed square `image_size` (our transform resizes to a
    square), rather than per-image width/height.
TODO: add aux losses for faster convergence.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .base import DetectionHead
from ..box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh, generalized_box_iou


class PositionEmbeddingSine(nn.Module):
    """2D sine positional encoding (parameter-free), as in DETR."""

    def __init__(self, num_pos_feats: int = 128, temperature: int = 10000):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.scale = 2 * math.pi

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> pos: [B, 2*num_pos_feats, H, W]
        b, _, h, w = x.shape
        y_embed = torch.arange(1, h + 1, dtype=torch.float32, device=x.device).view(1, h, 1).repeat(b, 1, w)
        x_embed = torch.arange(1, w + 1, dtype=torch.float32, device=x.device).view(1, 1, w).repeat(b, h, 1)
        eps = 1e-6
        y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
        x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=4).flatten(3)
        return torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)  # [B, 2F, H, W]


class _MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers):
        super().__init__()
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([in_dim] + h, h + [out_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


class DetrHead(DetectionHead):
    def __init__(
        self,
        in_channels: list[int],
        num_classes: int,
        image_size: int = 1024,
        num_queries: int = 100,
        hidden_dim: int = 256,
        nheads: int = 8,
        dec_layers: int = 6,
        # loss / matcher weights (DETR defaults)
        cost_class: float = 1.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        eos_coef: float = 0.1,
    ):
        super().__init__(in_channels, num_classes)
        self.image_size = image_size
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.cost_class, self.cost_bbox, self.cost_giou = cost_class, cost_bbox, cost_giou

        self.input_proj = nn.Conv2d(in_channels[-1], hidden_dim, kernel_size=1)
        self.pos_enc = PositionEmbeddingSine(hidden_dim // 2)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        # decoder layers held individually so we can read every layer's output for
        # auxiliary (deep-supervision) losses, not just the last.
        self.layers = nn.ModuleList(
            nn.TransformerDecoderLayer(hidden_dim, nheads, batch_first=True) for _ in range(dec_layers)
        )
        self.class_head = nn.Linear(hidden_dim, num_classes + 1)  # +1 = no-object
        self.bbox_head = _MLP(hidden_dim, hidden_dim, 4, 3)

        # bias init so the model starts predicting mostly "no object" (DETR trick)
        prior_prob = 0.01
        self.class_head.bias.data.fill_(-math.log((1 - prior_prob) / prior_prob))

        # CE weight: down-weight the no-object class
        empty_weight = torch.ones(num_classes + 1)
        empty_weight[num_classes] = eos_coef
        self.register_buffer("empty_weight", empty_weight)

    # ----------------------------------------------------------------- forward
    def _heads(self, hs: torch.Tensor) -> dict:
        return {
            "pred_logits": self.class_head(hs),          # [B, Q, num_classes+1]
            "pred_boxes": self.bbox_head(hs).sigmoid(),  # [B, Q, 4] cxcywh in [0,1]
        }

    def forward(self, features: list[torch.Tensor]) -> dict:
        src = self.input_proj(features[-1])              # [B, hid, H, W]
        pos = self.pos_enc(src)
        b = src.shape[0]
        memory = (src + pos).flatten(2).transpose(1, 2)  # [B, H*W, hid]
        hs = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1)  # [B, Q, hid]

        # run decoder layers manually, keeping each layer's output
        per_layer = []
        for layer in self.layers:
            hs = layer(hs, memory)
            per_layer.append(hs)

        out = self._heads(per_layer[-1])
        # deep supervision: predictions from earlier layers, used only for the loss
        if self.training and len(per_layer) > 1:
            out["aux_outputs"] = [self._heads(h) for h in per_layer[:-1]]
        return out

    # ------------------------------------------------------------- target prep
    def _normalized_targets(self, targets: list[dict]) -> list[dict]:
        """Convert absolute-xyxy-pixel targets to normalized cxcywh in [0,1]."""
        out = []
        for t in targets:
            boxes = t["boxes"].to(torch.float32) / self.image_size
            out.append({"labels": t["labels"], "boxes": box_xyxy_to_cxcywh(boxes)})
        return out

    # -------------------------------------------------------------- matcher
    @torch.no_grad()
    def _match(self, outputs: dict, targets: list[dict]) -> list[tuple]:
        bs, nq = outputs["pred_logits"].shape[:2]
        out_prob = outputs["pred_logits"].flatten(0, 1).softmax(-1)  # [bs*nq, C+1]
        out_bbox = outputs["pred_boxes"].flatten(0, 1)               # [bs*nq, 4]

        tgt_ids = torch.cat([t["labels"] for t in targets])
        tgt_bbox = torch.cat([t["boxes"] for t in targets])
        if tgt_ids.numel() == 0:
            return [(torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64))] * bs

        cost_class = -out_prob[:, tgt_ids]
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
        cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))
        C = (self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou)
        C = C.view(bs, nq, -1).cpu()

        sizes = [len(t["boxes"]) for t in targets]
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
        return [
            (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
            for i, j in indices
        ]

    @staticmethod
    def _src_perm_idx(indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    # ----------------------------------------------------------------- loss
    def loss(self, outputs: dict, targets: list[dict]) -> dict[str, torch.Tensor]:
        """Set loss summed over the final layer + all auxiliary decoder layers.

        Each layer is matched to the ground truth independently (standard DETR
        deep supervision). Returns summed losses so the engine optimizes them all.
        """
        targets = self._normalized_targets(targets)
        layer_outputs = [outputs] + outputs.get("aux_outputs", [])
        totals = {"loss_ce": 0.0, "loss_bbox": 0.0, "loss_giou": 0.0}
        for layer_out in layer_outputs:
            for k, v in self._set_loss(layer_out, targets).items():
                totals[k] = totals[k] + v
        return totals

    def _set_loss(self, outputs: dict, targets: list[dict]) -> dict[str, torch.Tensor]:
        """One layer's matched classification + box loss (targets pre-normalized)."""
        device = outputs["pred_logits"].device
        indices = [(i.to(device), j.to(device)) for i, j in self._match(outputs, targets)]

        num_boxes = max(sum(len(t["labels"]) for t in targets), 1)
        idx = self._src_perm_idx(indices)

        # classification: CE over all queries; unmatched -> no-object class
        src_logits = outputs["pred_logits"]                          # [B, Q, C+1]
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=device
        )
        if idx[0].numel():
            tgt_o = torch.cat([t["labels"][j] for t, (_, j) in zip(targets, indices)])
            target_classes[idx] = tgt_o
        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)

        # box losses over matched pairs only
        if idx[0].numel():
            src_boxes = outputs["pred_boxes"][idx]
            tgt_boxes = torch.cat([t["boxes"][j] for t, (_, j) in zip(targets, indices)])
            loss_bbox = F.l1_loss(src_boxes, tgt_boxes, reduction="sum") / num_boxes
            loss_giou = (
                1 - torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(tgt_boxes)))
            ).sum() / num_boxes
        else:
            loss_bbox = src_logits.sum() * 0.0
            loss_giou = src_logits.sum() * 0.0

        return {
            "loss_ce": self.cost_class * loss_ce,
            "loss_bbox": self.cost_bbox * loss_bbox,
            "loss_giou": self.cost_giou * loss_giou,
        }

    # -------------------------------------------------------------- inference
    @torch.no_grad()
    def postprocess(
        self, outputs: dict, image_sizes: list[tuple[int, int]], score_thresh: float = 0.05
    ) -> list[dict]:
        prob = outputs["pred_logits"].softmax(-1)[..., :-1]   # drop no-object
        scores, labels = prob.max(-1)                          # [B, Q]
        boxes = box_cxcywh_to_xyxy(outputs["pred_boxes"])      # normalized [0,1] of SxS letterbox

        results = []
        for b, (h, w) in enumerate(image_sizes):
            # letterbox inverse: boxes are normalized over the SxS canvas whose
            # content was scaled by ratio = size/max(h,w); undo with max(h,w).
            bx = boxes[b] * max(h, w)
            bx[:, 0::2] = bx[:, 0::2].clamp(0, w)             # clip to image bounds
            bx[:, 1::2] = bx[:, 1::2].clamp(0, h)
            keep = scores[b] > score_thresh
            results.append({"boxes": bx[keep], "scores": scores[b][keep], "labels": labels[b][keep]})
        return results
