"""dinotasks -- downstream task heads built on a frozen DINOv3 backbone.

The backbone is always DINOv3 (see `dinotasks.backbone`); task-specific heads
(detection first) plug in behind a common interface so different architectures
(e.g. DETR-style vs YOLO-style) are swappable experiments.
"""

__version__ = "0.0.1"
