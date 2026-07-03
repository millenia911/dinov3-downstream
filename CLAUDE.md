# CLAUDE.md

Guidance for working in this repo.

## Goal

Build downstream task heads on **DINOv3 as a strict, frozen backbone**. The
backbone is *always* DINOv3 — do not introduce other backbones. First task is
**object detection**; the design must keep room for more tasks later.

For detection we are comparing two head families on the *same* frozen features:
- **DETR-style** — sparse set prediction (object queries + Hungarian matching).
- **YOLO-style** — dense grid prediction (per-cell boxes + NMS).

Keep them swappable: anything head-specific lives behind
`dinotasks.detection.heads.base.DetectionHead`.

## Architecture decisions (locked)

- Backbone is **frozen**: `requires_grad=False` and pinned to `eval()`. Only head
  params are optimized. (Fine-tuning may come later; don't assume it now.)
- Data is **custom, COCO-format** (`dinotasks/data/coco_detection.py`).
- Config is declarative YAML -> dataclasses (`dinotasks/config.py`). A DETR-vs-YOLO
  experiment differs only in the `head:` block.

## Map

- `dinotasks/backbone/dinov3_backbone.py` — `FrozenDinoV3Backbone`. Working.
- `dinotasks/detection/model.py` — `Detector` = backbone + head. Working wiring.
- `dinotasks/detection/heads/base.py` — the `DetectionHead` interface.
- `dinotasks/detection/heads/detr.py` — **implemented** (Hungarian matcher +
  CE/L1/GIoU criterion + sine pos-enc + postprocess). Single feature level, no
  aux losses yet. Validated by `tests/test_detr_head.py` (overfits a synthetic
  batch on CPU).
- `dinotasks/detection/heads/yolo.py` — still a **scaffold** (`loss`/`postprocess`
  raise `NotImplementedError`).
- `dinotasks/detection/box_ops.py` — cxcywh/xyxy conversions + GIoU.
- `dinotasks/detection/neck.py` — `SimpleFeaturePyramid` (ViTDet-style): resamples
  the single ViT map to strides 8/16/32. Opt-in via `head.params.fpn_strides`;
  `Detector.build` inserts it. YOLO head is multi-level (FCOS size-range assign).
- `docs/accuracy-roadmap.md` — results table (best mAP/loss), multi-scale design
  (refs DINOv3's pyramid), and prioritized accuracy ideas. **Read before next
  detection session.**
- `dinotasks/detection/export.py` + `scripts/export_onnx.py` — export backbone +
  DETR head + box decode to one ONNX file. `scripts/infer_onnx.py` runs it with
  only onnxruntime/numpy/pillow.
- `dinotasks/detection/coco_eval.py` + `scripts/eval_det.py` — COCO mAP eval via
  pycocotools. Heads output full-frame-normalized boxes, so `postprocess` is
  called with each image's ORIGINAL (H,W) to get boxes in original-image pixels
  (our square resize is a pure stretch -> normalized coords are preserved).
  Validated: oracle (GT as preds) -> mAP 1.0; overfit head -> mAP rises 0 -> 0.72.
- `dinotasks/data/` — COCO dataset + transforms (ImageNet normalization).
- `dinotasks/engine/trainer.py` — head-agnostic train loop.
- `scripts/train_det.py` — entry point (`python scripts/train_det.py <config>`).
- `configs/detection/*.yaml` — `detr_frozen.yaml`, `yolo_frozen.yaml`.
- `explore/` — standalone feature visualizers (`cosine_pth.py`, `cosine_hf.py`,
  `pca_hf.py`). Not imported by the package.
- `dinov3/` — **git submodule** (facebookresearch/dinov3). Treat as upstream;
  don't edit. It's also a reference: its DETR lives at
  `dinov3/dinov3/eval/detection/models/detr.py`.
- `weights/` — Meta `.pth` checkpoints, gitignored. Current:
  `dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth` (ViT-H+/16, embed_dim 1280).

## How the backbone loads (important)

We import `dinov3.hub.backbones` directly and call e.g. `dinov3_vith16plus(weights=path)`
— **not** `torch.hub.load`. `torch.hub.load` executes the submodule's `hubconf.py`,
which eagerly imports segmentor/detector heads and pulls in heavy deps
(`torchmetrics`, ...) we don't need for a bare backbone. The submodule path is
added to `sys.path` in `dinov3_backbone.py`.

## Gotchas

- `get_intermediate_layers(x, n=[...])` only matches **positive** block indices;
  negative indices select nothing silently. `FrozenDinoV3Backbone` normalizes
  negatives against `len(model.blocks)` — keep that if you touch it.
- DINOv3 is a **plain ViT = single spatial scale**. Every tapped layer has the
  same `gh×gw`. A real multi-scale pyramid must be built inside the head
  (ViTDet "simple feature pyramid": strided / transposed convs off one map).
- `image_size` must be a multiple of `patch_size` (16).
- The Meta loader routes even local `.pth` paths through `load_state_dict_from_url`,
  so loading copies the checkpoint into `~/.cache/torch/hub/checkpoints/`. Harmless.
- Backbone features must use **ImageNet normalization** (LVD-1689M weights); see
  `data/transforms.py`. Satellite (SAT-493M) weights need different stats.

## ONNX export

`scripts/export_onnx.py` bakes the frozen backbone + DETR head + box decoding
into one `.onnx`: input `images[B,3,S,S]` (ImageNet-normalized) -> `boxes` (xyxy
pixels in the SxS frame), `scores`, `labels`. Gotchas, all handled in code:

- **`dynamo=True` is mandatory** — the head's `nn.MultiheadAttention` only exports
  through the dynamo path (legacy TorchScript exporter can't do
  `aten::_native_multi_head_attention`).
- **Batch and input H/W are fixed** in the graph (RoPE depends on H/W). Re-export
  to change resolution/batch. (We don't need dynamic batch.)
- **>2GB models use external data**: H+ exports as a ~2MB `.onnx` + ~3.4GB
  `.onnx.data` sidecar. onnxruntime/`onnx.checker` load it via the file path;
  never `onnx.load()` then `check_model(proto)` (re-serialization busts the 2GB
  protobuf limit) — pass the path.
- Verified: H+ exports, loads in onnxruntime, runs; small-model torch-vs-ort
  parity is exact (boxes ~3e-5, labels 100%).

## Environment

- Conda env `llm`. **torch is CPU-only here** (`torch.cuda.is_available()` is
  False) — H+/16 is slow on CPU. For real training install a CUDA torch build.
- Windows; default shell is PowerShell. A Bash tool is available for POSIX.

## Commands

```bash
pip install -r requirements.txt
python scripts/train_det.py configs/detection/detr_frozen.yaml
python explore/cosine_pth.py tmp/<image>.jpg
```

## Status / next steps

DETR head is implemented and trains end-to-end (loss drops, backbone stays
frozen); ONNX export and COCO mAP eval both work. Not yet trained on real data.
Remaining:

1. Train DETR on the real custom dataset (needs the data + a GPU).
2. Implement `YoloHead.loss` (label assignment e.g. SimOTA + obj/cls/box) and
   NMS `postprocess`, plus a simple feature pyramid for it.
3. Add aux decoder-layer losses to DETR for faster convergence.
4. Optionally wire `eval_det` into `train_det` to report val mAP per epoch.

## Conventions

- Boxes are absolute **xyxy** pixel coords in dataset/target space (see
  `heads/base.py` docstring for the full target/prediction contract).
- New head architecture = implement `DetectionHead`, register in
  `detection/heads/__init__.py::build_head`. Don't special-case heads elsewhere.
