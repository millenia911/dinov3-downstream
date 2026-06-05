"""DETR-style detection head (SCAFFOLD).

Set-prediction detector: a transformer decoder attends learnable object queries
over the backbone feature map(s), then a Hungarian matcher pairs each query to at
most one ground-truth box for the loss. No anchors, no NMS.

This file defines the structure and the interface wiring; the matcher and the
decoder math are left as TODOs for the implementation milestone. The DINOv3
submodule ships a reference DETR at ``dinov3/dinov3/eval/detection/models/detr.py``
-- adapt its decoder / matcher / criterion here rather than reimplementing from
scratch.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import DetectionHead


class DetrHead(DetectionHead):
    def __init__(
        self,
        in_channels: list[int],
        num_classes: int,
        num_queries: int = 100,
        hidden_dim: int = 256,
        nheads: int = 8,
        dec_layers: int = 6,
    ):
        super().__init__(in_channels, num_classes)
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim

        # project backbone channels -> decoder dim (use the last/finest map)
        self.input_proj = nn.Conv2d(in_channels[-1], hidden_dim, kernel_size=1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        dec_layer = nn.TransformerDecoderLayer(hidden_dim, nheads, batch_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, dec_layers)
        # +1 for the "no object" class, as in DETR
        self.class_head = nn.Linear(hidden_dim, num_classes + 1)
        self.bbox_head = nn.Linear(hidden_dim, 4)  # cxcywh in [0,1]

        # TODO(detection): Hungarian matcher + SetCriterion (cls + L1 + GIoU).
        #   See dinov3/dinov3/eval/detection/models/detr.py for a reference.

    def forward(self, features: list[torch.Tensor]) -> dict:
        src = self.input_proj(features[-1])             # [B, hidden, H, W]
        b, c, h, w = src.shape
        memory = src.flatten(2).transpose(1, 2)         # [B, H*W, hidden]
        queries = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1)
        hs = self.decoder(queries, memory)              # [B, num_queries, hidden]
        return {
            "pred_logits": self.class_head(hs),         # [B, Q, num_classes+1]
            "pred_boxes": self.bbox_head(hs).sigmoid(),  # [B, Q, 4] cxcywh norm
        }

    def loss(self, outputs: dict, targets: list[dict]) -> dict[str, torch.Tensor]:
        raise NotImplementedError(
            "DetrHead.loss: implement Hungarian matching + set criterion "
            "(classification CE, box L1, GIoU). Port from the DINOv3 reference DETR."
        )

    def postprocess(
        self, outputs: dict, image_sizes: list[tuple[int, int]], score_thresh: float = 0.05
    ) -> list[dict]:
        raise NotImplementedError(
            "DetrHead.postprocess: softmax over classes (drop no-object), convert "
            "cxcywh[0,1] -> xyxy in pixel coords using each image size."
        )
