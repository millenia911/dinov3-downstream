"""Detection head registry.

Add a new architecture by implementing :class:`base.DetectionHead` and
registering it here. The factory keeps `scripts/train_det.py` head-agnostic.
"""

from __future__ import annotations

from typing import Any

from .base import DetectionHead


def build_head(name: str, *, in_channels: list[int], num_classes: int, **params: Any) -> DetectionHead:
    """Instantiate a detection head by name (``"detr"`` | ``"yolo"``)."""
    name = name.lower()
    if name == "detr":
        from .detr import DetrHead

        return DetrHead(in_channels=in_channels, num_classes=num_classes, **params)
    if name == "yolo":
        from .yolo import YoloHead

        return YoloHead(in_channels=in_channels, num_classes=num_classes, **params)
    raise ValueError(f"Unknown head {name!r}. Available: 'detr', 'yolo'.")


__all__ = ["build_head", "DetectionHead"]
