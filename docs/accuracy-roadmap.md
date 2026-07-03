# Detection accuracy roadmap

Working notes for improving the frozen-DINOv3 detector on the `highangle`
dataset. Written for review before the next GPU session.

> TL;DR of where we are: augmentation gave the big jump (+41% mAP). Resolution +
> letterbox + plateau LR gave the best *localization* (mAP@75 0.25) and a clean,
> non-swinging loss curve, but **aggregate mAP is tied** with the augmented-1024
> run — because (a) the head is **single-scale** so it can't exploit the extra
> resolution on small objects, and (b) the **6-image val set** makes ±0.02 mAP
> pure noise. The next real levers are a **multi-scale feature pyramid** and a
> **bigger val set**.

---

## 1. Results so far (best per run)

Dataset: `highangle` — 26 train / 6 val images, 5 classes (car, motorcycle,
truck, bus, license_plate; "passenger" dropped, 0 instances). Backbone: frozen
DINOv3 ViT-H+/16. **Val is only 6 images — treat differences < ~0.03 mAP as noise.**

| Run | Res | Aug | LR schedule | best mAP | best mAP@50 | best mAP@75 | notes |
|---|---|---|---|---|---|---|---|
| DETR (no aux loss) | 1024 | – | step | 0.002 | 0.007 | 0.000 | failed — box branch never learned |
| DETR (+aux, grad-clip) | 1024 | – | step | – | – | – | converging when we pivoted; never fully eval'd |
| YOLO baseline | 1024 | no | step@100 | 0.206 | 0.492 | 0.119 | first working detector |
| YOLO + aug | 1024 | yes | step@280 | **0.291** | **0.619** | 0.230 | augmentation = the big win |
| YOLO + aug + letterbox | 1536 | yes | plateau | 0.281 | 0.616 | **0.250** | best localization; smooth loss |

**Best checkpoints on the server** (`/workspace/dinov3/runs/`):
- `highangle_yolo_aug/head_last.pth` — mAP 0.291 / mAP@50 0.62
- `highangle_yolo_plateau/head_last.pth` — mAP 0.281 / mAP@50 0.61 / mAP@75 0.25

### Loss reference
- Loss magnitudes are **not comparable across resolutions** (the YOLO losses are
  normalized by number of positive cells, which scales with grid size).
- aug-1024: box (GIoU) loss bottomed ~**0.8**, settled ~1.1; swung back toward
  1.x at constant LR (the motivation for plateau scheduling).
- plateau-1536: box loss settled smoothly to ~**1.12–1.24** with no swing, as the
  LR stepped 2e-3 → 1e-3 → 5e-4 → 2.5e-4 → … → 1e-5 (floor) on each plateau.

### Diagnosis (what the failures look like)
- **Clean / medium-scale scenes:** near-perfect (cars/motos/plates at 0.9–1.0).
- **Dense far-perspective scene:** the only real weakness — tiny distant vehicles
  are cluttered, duplicated, sometimes mislabeled. This is a **scale** problem.

---

## 2. Primary fix: multi-scale feature pyramid (ViTDet "Simple Feature Pyramid")

### Why
A plain ViT outputs a **single-scale** feature map (here stride 16 → 64×64 @1024,
96×96 @1536). Our YOLO head predicts on that one grid, so a tiny object that
occupies ~1 cell has almost no signal, and a huge truck spans the whole grid.
Real YOLO (v3+) avoids this with an **FPN/PAN neck + 3 detection heads at strides
8/16/32**. We have no neck — that's the gap.

The standard way to get a pyramid from a *plain* ViT is the **Simple Feature
Pyramid** (Li et al., 2022, "Exploring Plain Vision Transformer Backbones for
Object Detection" / ViTDet): take the single stride-16 map and resample it to
several strides with strided (de)convolutions. No top-down lateral fusion needed.

### How DINOv3's own repo does it (our template)
DINOv3's detector is *also* single-scale for its main decoder
(`num_feature_levels = 1`), but its **two-stage proposal** path builds a pyramid
exactly this way. From `dinov3/dinov3/eval/detection/models/transformer.py`
(`proposal_in_stride=16`, `proposal_tgt_strides=[8,16,32,64]`):

```python
for stride in proposal_tgt_strides:
    if stride == proposal_in_stride:          # 16: keep
        proj = nn.Identity()
    elif stride > proposal_in_stride:         # 32, 64: downsample by Conv2d k2 s2
        layers = []
        for _ in range(log2(stride/in_stride) - 1):
            layers += [nn.Conv2d(d, d, 2, stride=2), LayerNorm2D(d), nn.GELU()]
        layers.append(nn.Conv2d(d, d, 2, stride=2))
        proj = nn.Sequential(*layers)
    else:                                       # 8: upsample by ConvTranspose2d k2 s2
        layers = []
        for _ in range(log2(in_stride/stride) - 1):
            layers += [nn.ConvTranspose2d(d, d, 2, stride=2), LayerNorm2D(d), nn.GELU()]
        layers.append(nn.ConvTranspose2d(d, d, 2, stride=2))
        proj = nn.Sequential(*layers)
```

The repo also (separately) **concatenates several transformer-layer outputs** at
stride 16 before this — see `DINOBackbone` in `eval/detection/models/backbone.py`
(`layers_to_use`, each passed through `LayerNorm2D`, then `torch.cat(..., dim=1)`).
That's multi-*layer* fusion (depth), orthogonal to the multi-*scale* pyramid.

### Proposed design for our repo
New module `dinotasks/detection/neck.py::SimpleFeaturePyramid`:
- Input: one feature map `[B, embed_dim, H/16, W/16]` from the frozen backbone.
- For each target stride in `{8, 16, 32}` (start with 3 levels; add 64 later):
  - 8 → `ConvTranspose2d(C, hidden, 2, 2)` (upsample 2×)
  - 16 → `Conv2d(C, hidden, 1)` (project)
  - 32 → `Conv2d(C, hidden, 2, 2)` (downsample 2×)
  - then a `Conv2d(hidden, hidden, 3, padding=1)` + `GroupNorm` + `SiLU` per level.
- Output: list of maps `[[B,hidden,2H,2W], [B,hidden,H,W], [B,hidden,H/2,W/2]]`.

`YoloHead` becomes multi-level:
- Per-level shared stem + prediction conv (one set of weights applied to every
  level, as in FCOS/YOLOX).
- Per-level cell-center grid using that level's stride.
- **Level assignment**: assign each GT to the level(s) whose regression range
  matches its size (FCOS size ranges, e.g. `[0,64), [64,128), [128,∞)`), instead
  of every level predicting every object. This is the key piece that makes the
  pyramid actually help small vs large objects.
- Loss/NMS run across all levels combined (already class-wise NMS via
  `batched_nms`).

Config: add `head.params.strides: [8, 16, 32]`; `Detector.build` inserts the neck
when >1 stride is requested. Backbone stays frozen; only neck + head train (neck
adds ~a few M params — still tiny vs the 840M backbone).

Expected effect: clears the tiny/dense-object clutter (the one remaining failure)
and finally makes the 1536 resolution pay off. Status: **scaffolded this session
in `neck.py` + multi-level `YoloHead` (CPU-tested), opt-in via config — ready to
train next session.**

---

## 3. Other things worth trying (researched)

Ordered roughly by expected ROI for *this* dataset.

1. **Bigger / better validation set (measurement, not modeling).**
   With 6 val images we cannot reliably tell 0.28 from 0.29. Re-split (e.g.
   45/55 of more labeled data, or k-fold on the 32) so improvements are
   measurable. *Nothing else here is trustworthy until this is fixed.*

2. **More labeled data**, especially dense far scenes + the rare classes
   (bus = 3 instances, truck = 32). Biggest real-world lever.

3. **Stronger augmentation for small objects.** We have zoom-out/IoU-crop/flip/
   photometric. Add **mosaic** (4-image tiling — YOLO staple, multiplies small-
   object density) and **copy-paste** of rare-class instances (bus/truck).

4. **Class imbalance handling.** car/moto/plate dominate; bus/truck are starved.
   Options: focal loss on the class branch, class-balanced sampling, or per-class
   loss weights.

5. **Windowed attention for higher resolution** (DINOv3's `WindowsWrapper`,
   `eval/detection/models/windows.py`). Lets us push past 1536 without quadratic
   attention blowup — pairs well with the pyramid for tiny objects. Currently
   1536 only used 11.5 GB, so we have headroom before needing this.

6. **Multi-layer feature concat** (DINOv3 `DINOBackbone`, `layers_to_use`).
   Tap e.g. the last 4 blocks, LayerNorm each, concat on channels before the
   neck. Cheap; gives the head richer features. We currently use only the last
   block (`out_layers: [-1]`).

7. **Partially unfreeze the backbone.** Train the last N blocks (DINOv3 detector
   exposes `blocks_to_train`). Higher ceiling but more VRAM/regularization risk
   on 26 images — try only after data grows.

8. **Weight EMA** (model averaging over training). Common YOLO trick; +0.5–1 mAP
   typically, stabilizes the noisy small-data curve. Cheap to add.

9. **Test-time augmentation** (multi-scale + flip at inference, merge by NMS).
   Pure inference-time mAP; no retraining.

10. **Assigner upgrade: SimOTA** (YOLOX) instead of FCOS center-sampling.
    Dynamic, IoU+cls-aware positive selection. Usually a solid bump; more code.

11. **Revisit DETR with the full Plain-DETR recipe** (the repo's
    `global_rpe_decomp` decoder + two-stage + hybrid matching, see
    `eval/detection/config.py`). DETR stays single-scale but compensates with a
    global relative-position decoder. Heavier; only if we want to A/B a strong
    DETR against YOLO once data grows.

---

## 4. Suggested plan for next session

1. **Fix measurement first:** expand/re-split the val set.
2. Train **multi-scale YOLO** (`strides: [8,16,32]`, 1536, letterbox, aug,
   plateau) — the scaffolded neck + head.
3. If small-object recall improves, add **mosaic + copy-paste** and **class
   weights** for bus/truck.
4. Add **EMA**; consider **multi-layer concat** (last 4 blocks).
5. Only then consider windowed attention / higher res / partial unfreeze.

Keep every change isolated and re-evaluated on the (bigger) val set so we can
attribute gains.

---

## 5. What's already built (this session) + how to run it

Implemented and CPU-tested (synthetic overfit) — ready to train next session:
- `dinotasks/detection/neck.py` — `SimpleFeaturePyramid` (conv/deconv resampling
  to strides 8/16/32, mirroring DINOv3's `enc_output_proj`).
- `dinotasks/detection/heads/yolo.py` — now **multi-level**: shared stem/heads
  across levels, per-level stride inferred, FCOS size-range assignment. A single
  level reproduces the old behavior exactly (tests still pass).
- `dinotasks/detection/model.py` — `Detector` inserts the neck when
  `head.params.fpn_strides` is set.
- `configs/detection/yolo_fpn.yaml` — ready config (`fpn_strides: [8,16,32]`).
- Tests: `tests/test_yolo_fpn.py` (multi-level), `tests/test_yolo_head.py`,
  `tests/test_detr_head.py` all green.

To run on the server next session (dataset + weights already there):
```bash
# adapt yolo_fpn.yaml's data.*/weights/output_dir to /workspace/... (as in
# highangle_yolo_plateau.yaml), scp it over, then:
cd /workspace/dinov3 && mkdir -p runs/highangle_yolo_fpn
PYTHONUNBUFFERED=1 nohup .venv/bin/python scripts/train_det.py \
    configs/detection/highangle_yolo_fpn.yaml > runs/highangle_yolo_fpn/train.log 2>&1 &
```
Compare its eval/viz (esp. the dense far scene `DSC08029`) against the plateau
baseline. **Do the val-set expansion first** so the comparison is meaningful.
