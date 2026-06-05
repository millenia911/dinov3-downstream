"""Experiment configuration as dataclasses, loadable from YAML.

A single YAML file fully describes a detection experiment: which frozen DINOv3
backbone, which head architecture (detr | yolo), the dataset, and training
hyperparameters. Keeping this declarative makes DETR-vs-YOLO an apples-to-apples
swap -- only the `head` block changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import yaml


@dataclass
class BackboneConfig:
    arch: str = "vith16plus"
    weights: str = "weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"
    # transformer blocks to tap for the feature pyramid (negative = from the end)
    out_layers: list[int] = field(default_factory=lambda: [-1])


@dataclass
class DataConfig:
    # COCO-format annotation JSON + image roots
    train_images: str = ""
    train_ann: str = ""
    val_images: str = ""
    val_ann: str = ""
    num_classes: int = 0          # set to your custom dataset's class count
    image_size: int = 1024        # square; must be a multiple of patch_size (16)


@dataclass
class HeadConfig:
    name: str = "detr"            # "detr" | "yolo"
    # free-form, head-specific knobs (num_queries, anchors, ...). See each head.
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 4
    lr: float = 1e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    amp: bool = True
    output_dir: str = "runs/exp"
    seed: int = 0
    eval_every: int = 0       # run val mAP + save annotated images every N epochs (0=off)
    grad_clip: float = 0.1    # max grad norm (DETR uses 0.1; YOLO tolerates higher / 0=off)
    # LR schedule: "step" | "multistep" | "cosine" | "plateau"
    lr_schedule: str = "step"
    lr_drop_frac: float = 0.8                 # step: fraction of epochs to drop LR 10x
    lr_milestones: list[float] = field(default_factory=lambda: [0.6, 0.8, 0.9])  # multistep fractions
    plateau_patience: int = 15                # plateau: epochs with no improvement before dropping
    plateau_factor: float = 0.5               # plateau/multistep-ish drop factor


@dataclass
class ExperimentConfig:
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    data: DataConfig = field(default_factory=DataConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls(
            backbone=BackboneConfig(**raw.get("backbone", {})),
            data=DataConfig(**raw.get("data", {})),
            head=HeadConfig(**raw.get("head", {})),
            train=TrainConfig(**raw.get("train", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
