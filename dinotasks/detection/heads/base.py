"""Common interface every detection head must implement.

The training/eval engine only ever talks to a head through this contract, which
is what lets DETR- and YOLO-style heads be swapped without touching the rest of
the pipeline.

Conventions
-----------
* `features`: list of feature maps ``[B, C, H, W]`` from the frozen backbone
  (one per tapped layer). DINOv3 is single-scale, so a head that wants a true
  multi-scale pyramid should build it internally (e.g. ViTDet's "simple feature
  pyramid": strided convs / transposed convs off one map).
* `targets`: list (len B) of dicts with
    - ``"boxes"``: ``[N, 4]`` float, absolute **xyxy** pixel coords
    - ``"labels"``: ``[N]`` int64 class ids in ``[0, num_classes)``
* Predictions returned by :meth:`postprocess`: list (len B) of dicts with
    - ``"boxes"`` ``[K, 4]`` xyxy, ``"scores"`` ``[K]``, ``"labels"`` ``[K]``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class DetectionHead(nn.Module, ABC):
    def __init__(self, in_channels: list[int], num_classes: int):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

    @abstractmethod
    def forward(self, features: list[torch.Tensor]) -> dict:
        """Run the head on backbone features, returning raw outputs (logits,
        box regressions, ...). Shape is head-specific; consumed by :meth:`loss`
        and :meth:`postprocess`."""

    @abstractmethod
    def loss(self, outputs: dict, targets: list[dict]) -> dict[str, torch.Tensor]:
        """Return a dict of named scalar losses. The engine sums them (after any
        head-internal weighting) for backprop and logs each separately."""

    @abstractmethod
    def postprocess(
        self, outputs: dict, image_sizes: list[tuple[int, int]], score_thresh: float = 0.05
    ) -> list[dict]:
        """Convert raw outputs to per-image detections in absolute xyxy coords."""
