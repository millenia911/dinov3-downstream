"""Simple Feature Pyramid (ViTDet-style) for a plain ViT backbone.

A plain ViT emits a single-scale feature map (stride 16). This neck resamples it
to several strides with strided convs (downsample) / transposed convs (upsample),
giving a spatial pyramid without top-down lateral fusion -- the construction used
by ViTDet (Li et al., 2022) and by DINOv3's own detection proposal path
(`dinov3/eval/detection/models/transformer.py`, strides [8,16,32,64] from 16).

Input:  one map [B, in_channels, H, W] at `in_stride`.
Output: list of maps [B, hidden_dim, *, *], one per `out_strides`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def _norm(c: int) -> nn.Module:
    return nn.GroupNorm(32, c)


class SimpleFeaturePyramid(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int = 256, in_stride: int = 16,
                 out_strides=(8, 16, 32)):
        super().__init__()
        self.out_strides = tuple(out_strides)
        self.in_stride = in_stride
        self.projs = nn.ModuleList()
        for s in out_strides:
            layers: list[nn.Module] = []
            c = in_channels
            if s == in_stride:
                layers += [nn.Conv2d(c, hidden_dim, 1)]
            elif s > in_stride:                                   # downsample
                for _ in range(int(math.log2(s // in_stride))):
                    layers += [nn.Conv2d(c, hidden_dim, 2, stride=2), _norm(hidden_dim), nn.GELU()]
                    c = hidden_dim
            else:                                                 # upsample
                for _ in range(int(math.log2(in_stride // s))):
                    layers += [nn.ConvTranspose2d(c, hidden_dim, 2, stride=2), _norm(hidden_dim), nn.GELU()]
                    c = hidden_dim
            # per-level refine
            layers += [nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1), _norm(hidden_dim), nn.SiLU(inplace=True)]
            self.projs.append(nn.Sequential(*layers))
        self.out_channels = [hidden_dim] * len(out_strides)

    def forward(self, feat: torch.Tensor) -> list[torch.Tensor]:
        return [proj(feat) for proj in self.projs]
