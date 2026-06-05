"""COCO mAP evaluation for the frozen-DINOv3 detector.

Runs the model over a validation loader, converts predictions to COCO result
format, and scores them with pycocotools' COCOeval (the standard everyone
reports: mAP@[.5:.95], mAP@.5, etc.).

Coordinate handling: the heads output boxes normalized to the full image frame
(DETR) or rescaled to a given size in `postprocess`. Our square resize is a pure
stretch, so normalized coords are identical between the resized-square input and
the original image. We therefore call `postprocess` with each image's ORIGINAL
(H, W), getting boxes directly in original-image pixels -- exactly what the COCO
ground truth uses.
"""

from __future__ import annotations

import contextlib
import io

import torch
from torch.utils.data import DataLoader


@torch.inference_mode()
def predict_coco_results(model, loader: DataLoader, dataset, device, score_thresh: float = 0.0) -> list[dict]:
    """Run the model over `loader` and return COCO-format detection dicts."""
    model.eval()
    results: list[dict] = []

    for images, targets in loader:
        images = images.to(device)
        outputs = model(images)
        # postprocess in each image's ORIGINAL frame (see module docstring)
        orig_sizes = [(int(t["orig_size"][0]), int(t["orig_size"][1])) for t in targets]
        dets = model.head.postprocess(outputs, image_sizes=orig_sizes, score_thresh=score_thresh)

        for t, det in zip(targets, dets):
            image_id = int(t["image_id"])
            boxes = det["boxes"].cpu()
            scores = det["scores"].cpu()
            labels = det["labels"].cpu()
            for box, score, label in zip(boxes, scores, labels):
                x0, y0, x1, y1 = box.tolist()
                results.append({
                    "image_id": image_id,
                    "category_id": dataset.label_to_cat_id[int(label)],
                    "bbox": [x0, y0, x1 - x0, y1 - y0],   # COCO xywh
                    "score": float(score),
                })
    return results


def evaluate_coco(model, loader: DataLoader, dataset, device, score_thresh: float = 0.0) -> dict:
    """Full COCO eval. Returns the 12 standard COCO metrics keyed by name."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    results = predict_coco_results(model, loader, dataset, device, score_thresh)

    with contextlib.redirect_stdout(io.StringIO()):   # silence COCO() load spam
        coco_gt = COCO(dataset.ann_file)
    if not results:
        print("no detections above threshold -- mAP = 0")
        return {k: 0.0 for k in _METRIC_NAMES}

    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()   # prints the familiar 12-line table

    return dict(zip(_METRIC_NAMES, coco_eval.stats.tolist()))


_METRIC_NAMES = [
    "mAP", "mAP_50", "mAP_75", "mAP_small", "mAP_medium", "mAP_large",
    "AR_1", "AR_10", "AR_100", "AR_small", "AR_medium", "AR_large",
]
