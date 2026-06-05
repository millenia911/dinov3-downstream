"""YOLO-style detection head (SCAFFOLD).

Dense, grid-based detector: a small conv neck predicts class scores and box
offsets at every spatial location of the feature map, decoded against anchors (or
anchor-free centers), then filtered with NMS. Contrast with DETR's sparse
set-prediction -- this is the other architecture we want to A/B on the *same*
frozen DINOv3 features.

Structure + interface are wired here; the label assignment, loss, and NMS
decoding are TODOs for the implementation milestone.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import DetectionHead


class YoloHead(DetectionHead):
    def __init__(
        self,
        in_channels: list[int],
        num_classes: int,
        image_size: int = 1024,
        hidden_dim: int = 256,
        num_anchors: int = 1,         # 1 == anchor-free (one prediction per cell)
        anchor_free: bool = True,
    ):
        super().__init__(in_channels, num_classes)
        self.image_size = image_size
        self.num_anchors = num_anchors
        self.anchor_free = anchor_free
        # per-cell outputs: 4 box + 1 objectness + num_classes
        out_per_anchor = 4 + 1 + num_classes

        # one prediction branch per backbone level (single level for plain ViT)
        self.stem = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(c, hidden_dim, 3, padding=1),
                nn.GroupNorm(32, hidden_dim),
                nn.SiLU(inplace=True),
            )
            for c in in_channels
        )
        self.pred = nn.ModuleList(
            nn.Conv2d(hidden_dim, num_anchors * out_per_anchor, 1) for _ in in_channels
        )

        # TODO(detection): anchors / center sampling + assigner (e.g. SimOTA),
        #   plus the box parameterization (xywh vs ltrb distances).

    def forward(self, features: list[torch.Tensor]) -> dict:
        preds = []
        for f, stem, pred in zip(features, self.stem, self.pred):
            preds.append(pred(stem(f)))   # [B, A*(5+nc), H, W] per level
        return {"raw": preds}

    def loss(self, outputs: dict, targets: list[dict]) -> dict[str, torch.Tensor]:
        raise NotImplementedError(
            "YoloHead.loss: implement label assignment (e.g. SimOTA / center "
            "sampling) + objectness BCE + class BCE + box (CIoU) loss."
        )

    def postprocess(
        self, outputs: dict, image_sizes: list[tuple[int, int]], score_thresh: float = 0.05
    ) -> list[dict]:
        raise NotImplementedError(
            "YoloHead.postprocess: decode cell predictions to xyxy, threshold by "
            "score*objectness, then run class-wise NMS."
        )
