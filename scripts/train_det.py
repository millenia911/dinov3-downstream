"""Train a detection head on frozen DINOv3 features.

Usage:
    python scripts/train_det.py configs/detection/detr_frozen.yaml
    python scripts/train_det.py configs/detection/yolo_frozen.yaml

The script is head-agnostic: swap the `head.name` in the YAML to switch between
DETR and YOLO on the exact same backbone + data.

NOTE: the DETR/YOLO heads are scaffolds -- their .loss()/.postprocess() raise
NotImplementedError until implemented. This script wires the full pipeline so
that, once a head's loss is filled in, training runs end to end.
"""

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

# make the repo root importable when run as `python scripts/train_det.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dinotasks.config import ExperimentConfig
from dinotasks.data import CocoDetectionDataset, DetectionTransform, detection_collate
from dinotasks.detection.model import Detector
from dinotasks.engine import train_one_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="path to experiment YAML")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    torch.manual_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = DetectionTransform(size=cfg.data.image_size)
    train_set = CocoDetectionDataset(cfg.data.train_images, cfg.data.train_ann, transform)
    if cfg.data.num_classes == 0:
        cfg.data.num_classes = train_set.num_classes  # infer from annotations
    print(f"dataset: {len(train_set)} images, {cfg.data.num_classes} classes")

    loader = DataLoader(
        train_set,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=detection_collate,
    )

    model = Detector.build(cfg).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"model: {cfg.head.name} head | trainable {n_train/1e6:.1f}M / {n_total/1e6:.1f}M total")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler() if (cfg.train.amp and device.type == "cuda") else None

    os.makedirs(cfg.train.output_dir, exist_ok=True)
    for epoch in range(cfg.train.epochs):
        print(f"epoch {epoch}")
        stats = train_one_epoch(model, loader, optimizer, device, scaler)
        print(f"  epoch {epoch} done: {stats}")
        ckpt = os.path.join(cfg.train.output_dir, f"head_epoch{epoch}.pth")
        torch.save({"head": model.head.state_dict(), "cfg": cfg.to_dict()}, ckpt)


if __name__ == "__main__":
    main()
