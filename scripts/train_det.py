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
from dinotasks.detection.coco_eval import evaluate_coco
from dinotasks.detection.visualize import draw_predictions


def build_scheduler(optimizer, tcfg):
    """LR scheduler from config: step | multistep | cosine | plateau."""
    sched = tcfg.lr_schedule
    if sched == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=tcfg.epochs, eta_min=tcfg.lr * 0.01)
    if sched == "multistep":
        milestones = [max(1, int(tcfg.epochs * f)) for f in tcfg.lr_milestones]
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=tcfg.plateau_factor)
    if sched == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=tcfg.plateau_factor,
            patience=tcfg.plateau_patience, threshold=1e-3, min_lr=1e-5)
    # default: single 10x step drop
    return torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=max(1, int(tcfg.epochs * tcfg.lr_drop_frac)), gamma=0.1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="path to experiment YAML")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    torch.manual_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf = DetectionTransform(size=cfg.data.image_size, train=True)   # augmented
    eval_tf = DetectionTransform(size=cfg.data.image_size, train=False)   # deterministic
    train_set = CocoDetectionDataset(cfg.data.train_images, cfg.data.train_ann, train_tf)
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

    # optional val set for periodic mAP + annotated images
    val_set = val_loader = None
    if cfg.train.eval_every and cfg.data.val_ann:
        val_set = CocoDetectionDataset(cfg.data.val_images, cfg.data.val_ann, eval_tf)
        val_loader = DataLoader(val_set, batch_size=cfg.train.batch_size, shuffle=False,
                                num_workers=cfg.train.num_workers, collate_fn=detection_collate)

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
    scheduler = build_scheduler(optimizer, cfg.train)

    os.makedirs(cfg.train.output_dir, exist_ok=True)
    for epoch in range(cfg.train.epochs):
        stats = train_one_epoch(model, loader, optimizer, device, scaler, grad_clip=cfg.train.grad_clip)
        # plateau scheduler steps on the monitored loss; the rest step on epoch count
        if cfg.train.lr_schedule == "plateau":
            scheduler.step(sum(stats.values()))
        else:
            scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch} done (lr={lr_now:.2e}): {stats}")
        # overwrite a rolling 'last' checkpoint each epoch; periodic snapshots too
        torch.save({"head": model.head.state_dict(), "cfg": cfg.to_dict()},
                   os.path.join(cfg.train.output_dir, "head_last.pth"))
        if (epoch + 1) % 100 == 0 or epoch + 1 == cfg.train.epochs:
            torch.save({"head": model.head.state_dict(), "cfg": cfg.to_dict()},
                       os.path.join(cfg.train.output_dir, f"head_epoch{epoch}.pth"))

        # periodic val mAP + annotated images
        if val_loader is not None and ((epoch + 1) % cfg.train.eval_every == 0 or epoch + 1 == cfg.train.epochs):
            metrics = evaluate_coco(model, val_loader, val_set, device)
            print(f"EVAL epoch {epoch}: mAP={metrics['mAP']:.4f} mAP50={metrics['mAP_50']:.4f} "
                  f"mAP75={metrics['mAP_75']:.4f}")
            viz_dir = os.path.join(cfg.train.output_dir, f"viz_epoch{epoch}")
            draw_predictions(model, val_set, device, viz_dir, score_thresh=0.3)
            print(f"VIZ epoch {epoch}: wrote annotated images to {viz_dir}")
            model.train()  # eval switched model to eval(); resume training


if __name__ == "__main__":
    main()
