"""Run the exported DINOv3+DETR ONNX detector on an image.

Demonstrates how little is needed to load and use the combined model: read the
image, normalize, run onnxruntime, threshold, rescale boxes to the original
image. No torch / dinotasks import required at inference time -- only onnxruntime,
numpy, pillow.

Usage:
    python scripts/infer_onnx.py runs/detr_frozen/detector.onnx path/to/image.jpg \
        --image-size 1024 --score-thresh 0.3
"""

import argparse

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(path: str, size: int) -> tuple[np.ndarray, tuple[int, int]]:
    img = Image.open(path).convert("RGB")
    orig_w, orig_h = img.size
    arr = np.asarray(img.resize((size, size)), dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD          # HWC
    arr = arr.transpose(2, 0, 1)[None]                  # 1CHW
    return np.ascontiguousarray(arr, dtype=np.float32), (orig_h, orig_w)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx")
    p.add_argument("image")
    p.add_argument("--image-size", type=int, default=1024, help="must match the export image_size")
    p.add_argument("--score-thresh", type=float, default=0.3)
    args = p.parse_args()

    x, (orig_h, orig_w) = preprocess(args.image, args.image_size)

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    boxes, scores, labels = sess.run(None, {"images": x})
    boxes, scores, labels = boxes[0], scores[0], labels[0]   # drop batch

    # boxes are xyxy in the SxS frame -> rescale to the original image
    sx, sy = orig_w / args.image_size, orig_h / args.image_size
    boxes = boxes * np.array([sx, sy, sx, sy], dtype=np.float32)

    keep = scores > args.score_thresh
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    order = np.argsort(-scores)
    print(f"{len(order)} detections (score > {args.score_thresh}):")
    for i in order:
        x0, y0, x1, y1 = boxes[i]
        print(f"  label={int(labels[i])} score={scores[i]:.3f} box=[{x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f}]")


if __name__ == "__main__":
    main()
