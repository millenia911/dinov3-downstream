"""Draw detector predictions on images for eyeballing during/after training.

Predictions are postprocessed in each image's ORIGINAL frame, drawn on the full
-res image, then optionally downscaled for compact output files.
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
        draw = ImageDraw.Draw(img)
        lw = max(2, w // 500)
        font = _font(max(14, w // 90))

        for box, score, label in zip(det["boxes"], det["scores"], det["labels"]):
            x0, y0, x1, y1 = [float(v) for v in box]
            color = _PALETTE[int(label) % len(_PALETTE)]
            draw.rectangle([x0, y0, x1, y1], outline=color, width=lw)
            name = dataset.label_to_name.get(int(label), str(int(label)))
            tag = f"{name} {float(score):.2f}"
            tb = draw.textbbox((x0, y0), tag, font=font)
            draw.rectangle([tb[0], tb[1], tb[2], tb[3]], fill=color)
            draw.text((x0, y0), tag, fill=(255, 255, 255), font=font)

        scale = max_side / max(img.size)
        if scale < 1:
            img = img.resize((int(img.width * scale), int(img.height * scale)))
        path = os.path.join(out_dir, os.path.splitext(info["file_name"])[0] + "_pred.jpg")
        img.save(path, quality=85)
        paths.append(path)

    return paths
