"""Draw ground-truth boxes on images to verify annotation parsing.

No model involved -- this checks that the COCO annotations parse correctly
(xywh->xyxy, label names, coordinate frame) by drawing them on the original
full-res images.

Usage:
    python scripts/viz_gt.py <images_dir> <ann_file> --out-dir runs/gt_check
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dinotasks.data import CocoDetectionDataset
from dinotasks.detection.visualize import draw_ground_truth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images_dir")
    p.add_argument("ann_file")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--max-side", type=int, default=1280)
    args = p.parse_args()

    ds = CocoDetectionDataset(args.images_dir, args.ann_file, transform=None)
    print(f"{len(ds)} images, classes: {ds.label_to_name}")
    paths = draw_ground_truth(ds, args.out_dir, max_images=args.max_images, max_side=args.max_side)
    print(f"wrote {len(paths)} annotated images to {args.out_dir}")


if __name__ == "__main__":
    main()
