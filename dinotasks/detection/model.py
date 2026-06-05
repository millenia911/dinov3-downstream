"""Assemble a detector = frozen DINOv3 backbone + pluggable head."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..backbone import FrozenDinoV3Backbone
from .heads import build_head, DetectionHead


class Detector(nn.Module):
    def __init__(self, backbone: FrozenDinoV3Backbone, head: DetectionHead):
        super().__init__()
        self.backbone = backbone
        self.head = head

    @classmethod
    def build(cls, cfg) -> "Detector":
        backbone = FrozenDinoV3Backbone(
            arch=cfg.backbone.arch,
            weights=cfg.backbone.weights,
            out_layers=cfg.backbone.out_layers,
        )
        # image_size is needed by heads that work in normalized box coords (DETR);
        # inject it from the data config unless explicitly overridden in head params.
        params = dict(cfg.head.params)
        params.setdefault("image_size", cfg.data.image_size)
        head = build_head(
            cfg.head.name,
            in_channels=backbone.out_channels,
            num_classes=cfg.data.num_classes,
            **params,
        )
        return cls(backbone, head)

    def forward(self, images: torch.Tensor) -> dict:
        # backbone is frozen / no_grad internally; head trains on its features
        features = self.backbone.forward_pyramid(images)
        return self.head(features)
