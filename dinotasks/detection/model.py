"""Assemble a detector = frozen DINOv3 backbone + pluggable head."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..backbone import FrozenDinoV3Backbone
from .heads import build_head, DetectionHead
from .neck import SimpleFeaturePyramid


class Detector(nn.Module):
    def __init__(self, backbone: FrozenDinoV3Backbone, head: DetectionHead, neck: nn.Module | None = None):
        super().__init__()
        self.backbone = backbone
        self.neck = neck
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

        # optional multi-scale feature pyramid (ViTDet simple feature pyramid)
        fpn_strides = params.pop("fpn_strides", None)
        if fpn_strides:
            neck = SimpleFeaturePyramid(
                in_channels=backbone.embed_dim,
                hidden_dim=params.get("hidden_dim", 256),
                in_stride=backbone.patch_size,
                out_strides=fpn_strides,
            )
            in_channels = neck.out_channels
        else:
            neck = None
            in_channels = backbone.out_channels

        head = build_head(
            cfg.head.name,
            in_channels=in_channels,
            num_classes=cfg.data.num_classes,
            **params,
        )
        return cls(backbone, head, neck)

    def forward(self, images: torch.Tensor) -> dict:
        # backbone is frozen / no_grad internally; head (and neck) train on its features
        features = self.backbone.forward_pyramid(images)
        if self.neck is not None:
            features = self.neck(features[-1])   # single map -> spatial pyramid
        return self.head(features)
