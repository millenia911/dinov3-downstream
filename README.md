# dinotasks — downstream tasks on a frozen DINOv3 backbone

Build task-specific heads on top of **DINOv3** as the strict, frozen feature
base. First target: **object detection**, with two head architectures to compare
head-to-head on identical features — **DETR-style** (sparse set prediction) and
**YOLO-style** (dense grid prediction).

> Status: backbone + pipeline scaffolding are working. The DETR/YOLO heads are
> wired but their losses / postprocessing are stubs (next milestone).

## Why frozen DINOv3

DINOv3's self-supervised features are strong enough to drive dense tasks with
only a lightweight trained head — no backbone fine-tuning. Freezing keeps VRAM
low, training fast, and makes architecture experiments (DETR vs YOLO) a clean
A/B: the inputs are identical, only the head differs.

## Layout

```
dinotasks/                 # the project package
  backbone/                # FrozenDinoV3Backbone — loads .pth via the submodule, frozen
  data/                    # COCO-format dataset + detection transforms
  detection/
    heads/                 # base.DetectionHead interface + detr.py + yolo.py
    model.py               # Detector = backbone + head
  engine/                  # head-agnostic train loop
  config.py                # dataclass config, loaded from YAML
configs/detection/         # detr_frozen.yaml, yolo_frozen.yaml
scripts/                   # train_det.py (entry points)
explore/                   # standalone feature-visualization scripts
dinov3/                    # git submodule: facebookresearch/dinov3 (upstream, untouched)
weights/                   # Meta AI .pth checkpoints (gitignored)
```

## Setup

```bash
# clone with the submodule (or: git submodule update --init)
git clone --recurse-submodules <repo>

pip install -r requirements.txt   # add a CUDA torch build for GPU training

# put the Meta AI checkpoint here (request access from the DINOv3 repo):
#   weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth
```

## Use the frozen backbone

```python
import torch
from dinotasks.backbone import FrozenDinoV3Backbone

bb = FrozenDinoV3Backbone("vith16plus",
    weights="weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth",
    out_layers=[-3, -2, -1])          # tap blocks for a feature pyramid
feats = bb.forward_pyramid(torch.randn(1, 3, 1024, 1024))
# -> list of [B, 1280, 64, 64] maps (image_size / patch_size = 1024/16)
```

## Train a detection head

1. Put your data in COCO format under `data/custom/` and point the YAML at it.
2. Pick a head by editing `head.name` (`detr` or `yolo`) — same backbone/data.

```bash
python scripts/train_det.py configs/detection/detr_frozen.yaml
python scripts/train_det.py configs/detection/yolo_frozen.yaml
```

## Evaluate (COCO mAP)

```bash
python scripts/eval_det.py configs/detection/detr_frozen.yaml \
    --head-weights runs/detr_frozen/head_epoch49.pth
```

Runs the val set through pycocotools' COCOeval and prints the standard 12-metric
table (mAP@[.5:.95], mAP@.5, mAP@.75, per-size, AR). Predictions are scored in
the original image frame, matching the COCO ground truth.

## Export to ONNX

Bake the frozen backbone + DETR head + box decoding into **one** `.onnx` so it
loads with just onnxruntime (no torch):

```bash
python scripts/export_onnx.py configs/detection/detr_frozen.yaml \
    --head-weights runs/detr_frozen/head_epoch49.pth \
    --output runs/detr_frozen/detector.onnx
# then run it on an image (onnxruntime + numpy + pillow only):
python scripts/infer_onnx.py runs/detr_frozen/detector.onnx img.jpg --image-size 1024 --score-thresh 0.3
```

The graph takes `images[1,3,S,S]` (ImageNet-normalized) and returns `boxes`
(xyxy pixels in the SxS frame), `scores`, `labels`. Batch and resolution `S` are
fixed in the file (re-export to change them). For the H+ backbone the weights
exceed ONNX's 2GB protobuf limit, so the export is a small `.onnx` plus an
`.onnx.data` sidecar — keep them together; onnxruntime loads them via the path.

## Exploration scripts

Standalone DINOv3 feature visualizers (not part of the package):

```bash
python explore/cosine_pth.py path/to/image.jpg   # cosine-similarity, Meta .pth
python explore/cosine_hf.py  path/to/image.jpg   # same, Hugging Face weights
python explore/pca_hf.py img1.jpg img2.jpg ...    # PCA RGB feature maps
```

## Credits

Backbone and reference detection code: [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)
([paper](https://arxiv.org/abs/2508.10104)), vendored as a submodule.
