"""Object detection on frozen DINOv3 features.

A detection model = frozen DINOv3 backbone (shared) + a pluggable head. All
heads implement :class:`~dinotasks.detection.heads.base.DetectionHead`, so DETR-
and YOLO-style architectures are interchangeable experiments.
"""

from .heads import build_head, DetectionHead

__all__ = ["build_head", "DetectionHead"]
