"""Evaluate a trained detection head on the val set with COCO mAP.

Usage:
    python scripts/eval_det.py configs/detection/detr_frozen.yaml \
        --head-weights runs/detr_frozen/head_epoch49.pth
"""

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dinotasks.config import ExperimentConfig
from dinotasks.data import CocoDetectionDataset, DetectionTransform, detection_collate
from dinotasks.detection.model import Detector
from dinotasks.detection.coco_eval import evaluate_coco


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config", help="experiment YAML")
    p.add_argument("--head-weights", default=None, help="trained head checkpoint (.pth from train_det.py)")
    p.add_argument("--score-thresh", type=float, default=0.0,
                   help="min score to keep a detection (0 = keep all queries; COCOeval ranks them)")
    p.add_argument("--batch-size", type=int, default=None)
    args = p.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = DetectionTransform(size=cfg.data.image_size)
    val_set = CocoDetectionDataset(cfg.data.val_images, cfg.data.val_ann, transform)
    if cfg.data.num_classes == 0:
        cfg.data.num_classes = val_set.num_classes
    loader = DataLoader(
        val_set,
        batch_size=args.batch_size or cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        collate_fn=detection_collate,
    )

    model = Detector.build(cfg).to(device)
    if args.head_weights:
        ckpt = torch.load(args.head_weights, map_location="cpu", weights_only=True)
        state = ckpt.get("head", ckpt)
        model.head.load_state_dict(state, strict=False)
        print(f"loaded head weights from {args.head_weights}")
    else:
        print("WARNING: evaluating randomly-initialized head (no --head-weights)")

    print(f"evaluating on {len(val_set)} images, {cfg.data.num_classes} classes ...")
    metrics = evaluate_coco(model, loader, val_set, device, score_thresh=args.score_thresh)
    print("\nmetrics:")
    for k, v in metrics.items():
        print(f"  {k:12s} {v:.4f}")


if __name__ == "__main__":
    main()
