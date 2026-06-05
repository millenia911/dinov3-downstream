"""Export a DINOv3 + DETR detector to a single self-contained ONNX file.

Combines the frozen DINOv3 backbone (.pth) and the trained DETR head into one
graph that maps a normalized image tensor -> (boxes, scores, labels). See
`dinotasks.detection.export.DetrOnnxWrapper` for the exact I/O contract.

Usage:
    python scripts/export_onnx.py configs/detection/detr_frozen.yaml \
        --head-weights runs/detr_frozen/head_epoch49.pth \
        --output runs/detr_frozen/detector.onnx

If --head-weights is omitted the head keeps its randomly-initialized weights
(useful only for smoke-testing the export itself).
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dinotasks.config import ExperimentConfig
from dinotasks.detection.model import Detector
from dinotasks.detection.export import DetrOnnxWrapper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config", help="experiment YAML")
    p.add_argument("--head-weights", default=None, help="trained head checkpoint (.pth from train_det.py)")
    p.add_argument("--output", default=None, help="output .onnx path (default: <output_dir>/detector.onnx)")
    p.add_argument("--image-size", type=int, default=None, help="override config data.image_size")
    p.add_argument("--opset", type=int, default=18)
    p.add_argument("--batch", type=int, default=1, help="fixed batch size baked into the graph")
    p.add_argument("--no-verify", action="store_true", help="skip onnxruntime parity check")
    args = p.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    image_size = args.image_size or cfg.data.image_size
    if image_size % 16:
        raise ValueError(f"image_size {image_size} must be a multiple of the patch size (16)")
    output = args.output or os.path.join(cfg.train.output_dir, "detector.onnx")
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)

    # build detector; num_classes must be known up front for export
    if cfg.data.num_classes == 0:
        raise ValueError("set data.num_classes in the config before exporting")
    detector = Detector.build(cfg)

    if args.head_weights:
        ckpt = torch.load(args.head_weights, map_location="cpu", weights_only=True)
        state = ckpt.get("head", ckpt)
        missing, unexpected = detector.head.load_state_dict(state, strict=False)
        print(f"loaded head weights ({len(state)} tensors); missing={len(missing)} unexpected={len(unexpected)}")
    else:
        print("WARNING: exporting with randomly-initialized head (no --head-weights)")

    wrapper = DetrOnnxWrapper(detector, image_size).eval()
    dummy = torch.randn(args.batch, 3, image_size, image_size)

    print(f"exporting {cfg.backbone.arch} + {cfg.head.name} @ {image_size}px (batch={args.batch}) -> {output}")
    with torch.no_grad():
        torch_out = wrapper(dummy)
    # dynamo=True is required: the DETR head's nn.MultiheadAttention exports via
    # aten::scaled_dot_product_attention only through the dynamo exporter (the
    # legacy TorchScript exporter can't handle aten::_native_multi_head_attention).
    # Batch and input H/W are fixed in the graph (re-export to change them).
    torch.onnx.export(
        wrapper,
        dummy,
        output,
        input_names=["images"],
        output_names=["boxes", "scores", "labels"],
        opset_version=args.opset,
        dynamo=True,
    )
    size_mb = os.path.getsize(output) / 1e6
    print(f"wrote {output} ({size_mb:.0f} MB)")

    # structural check -- pass the PATH (not a loaded proto): models >2GB use ONNX
    # external-data format, and re-serializing an in-memory proto busts protobuf's
    # 2GB limit. check_model(path) reads external data from disk instead.
    import onnx

    onnx.checker.check_model(output)
    print("onnx.checker: OK")

    if args.no_verify:
        return

    # numerical parity vs torch
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(output, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"images": dummy.numpy()})
    names = ["boxes", "scores", "labels"]
    for name, t, o in zip(names, torch_out, ort_out):
        t = t.numpy()
        if name == "labels":
            agree = float((t == o).mean())
            print(f"  {name}: label agreement {agree*100:.1f}%")
        else:
            max_abs = float(np.abs(t - o).max())
            print(f"  {name}: max abs diff {max_abs:.2e}")
    print("parity check done")


if __name__ == "__main__":
    main()
