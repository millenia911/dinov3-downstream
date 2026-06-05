"""Draw boxes on images: model predictions, or ground-truth labels.

Predictions are postprocessed in each image's ORIGINAL frame and drawn on the
full-res image. Ground-truth drawing builds the dataset WITHOUT a transform so
boxes stay in original pixel coords -- a direct check that annotations parse
correctly (xywh->xyxy, label mapping, coordinate frame).
"""

from __future__ import annotations

import os

import torch
from PIL import Image, ImageDraw, ImageFont

# distinct colors per class id (cycles if more classes)
_PALETTE = [
    (255, 59, 48), (52, 199, 89), (0, 122, 255), (255, 149, 0),
    (175, 82, 222), (255, 204, 0), (90, 200, 250), (255, 45, 85),
]


def _font(size: int):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_boxes(img: Image.Image, boxes, labels, label_to_name, scores=None) -> Image.Image:
    draw = ImageDraw.Draw(img)
    lw = max(2, img.width // 500)
    font = _font(max(14, img.width // 90))
    for i, (box, label) in enumerate(zip(boxes, labels)):
        x0, y0, x1, y1 = [float(v) for v in box]
        color = _PALETTE[int(label) % len(_PALETTE)]
        draw.rectangle([x0, y0, x1, y1], outline=color, width=lw)
        name = label_to_name.get(int(label), str(int(label)))
        tag = name if scores is None else f"{name} {float(scores[i]):.2f}"
        tb = draw.textbbox((x0, y0), tag, font=font)
        draw.rectangle([tb[0], tb[1], tb[2], tb[3]], fill=color)
        draw.text((x0, y0), tag, fill=(255, 255, 255), font=font)
    return img


def _save(img: Image.Image, out_dir: str, file_name: str, max_side: int, suffix: str) -> str:
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((int(img.width * scale), int(img.height * scale)))
    path = os.path.join(out_dir, os.path.splitext(file_name)[0] + suffix)
    img.save(path, quality=85)
    return path


@torch.inference_mode()
def draw_predictions(
    model, dataset, device, out_dir: str,
    score_thresh: float = 0.3, max_images: int | None = None, max_side: int = 1280,
) -> list[str]:
    """Render predictions for (up to max_images) dataset items. Returns file paths."""
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    n = len(dataset) if max_images is None else min(len(dataset), max_images)
    paths = []
    for idx in range(n):
        img_t, target = dataset[idx]
        out = model(img_t.unsqueeze(0).to(device))
        h, w = int(target["orig_size"][0]), int(target["orig_size"][1])
        det = model.head.postprocess(out, image_sizes=[(h, w)], score_thresh=score_thresh)[0]
        info = dataset.images[int(target["image_id"])]
        img = Image.open(os.path.join(dataset.images_dir, info["file_name"])).convert("RGB")
        img = _draw_boxes(img, det["boxes"], det["labels"], dataset.label_to_name, det["scores"])
        paths.append(_save(img, out_dir, info["file_name"], max_side, "_pred.jpg"))
    return paths


def draw_ground_truth(dataset, out_dir: str, max_images: int | None = None, max_side: int = 1280) -> list[str]:
    """Render ground-truth boxes. Build `dataset` with transform=None so boxes are
    in original pixel coords."""
    os.makedirs(out_dir, exist_ok=True)
    n = len(dataset) if max_images is None else min(len(dataset), max_images)
    paths = []
    for idx in range(n):
        img, target = dataset[idx]      # transform=None -> img is a PIL.Image
        info = dataset.images[int(target["image_id"])]
        img = _draw_boxes(img.convert("RGB"), target["boxes"], target["labels"], dataset.label_to_name)
        paths.append(_save(img, out_dir, info["file_name"], max_side, "_gt.jpg"))
    return paths
