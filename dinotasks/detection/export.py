"""ONNX export wrapper for the DINOv3 + DETR detector.

Wraps a `Detector` so the exported graph is self-contained and easy to consume:
feed a preprocessed image tensor, get decoded detections out -- no Python-side
postprocessing needed.

Inputs / outputs of the exported graph
--------------------------------------
input  ``images``  : float32 ``[B, 3, S, S]``, already ImageNet-normalized
                     (mean/std as in ``dinotasks.data.transforms``), where
                     ``S == image_size``.
output ``boxes``   : float32 ``[B, Q, 4]`` xyxy pixels in the SxS input frame.
output ``scores``  : float32 ``[B, Q]`` best-class confidence per query.
output ``labels``  : int64   ``[B, Q]`` best-class id per query.

Q == num_queries; nothing is thresholded inside the graph (keeps shapes static),
so the caller filters by score and rescales boxes from the SxS frame back to the
original image (``x * orig_w / S``, ``y * orig_h / S``).

Note: batch size and input H/W are baked into the graph (RoPE/positional terms
depend on H/W), so a given ONNX file is fixed to one ``image_size`` and batch;
re-export to change them.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .box_ops import box_cxcywh_to_xyxy


class DetrOnnxWrapper(nn.Module):
    def __init__(self, detector, image_size: int):
        super().__init__()
        self.detector = detector.eval()
        self.image_size = float(image_size)

    @torch.no_grad()
    def forward(self, images: torch.Tensor):
        out = self.detector(images)
        prob = out["pred_logits"].softmax(-1)[..., :-1]   # drop no-object class
        scores, labels = prob.max(-1)                       # [B, Q]
        boxes = box_cxcywh_to_xyxy(out["pred_boxes"]) * self.image_size  # [B, Q, 4]
        return boxes, scores, labels.to(torch.int64)
