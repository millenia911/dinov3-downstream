"""Split a COCO-format annotation file into train/val, optionally dropping classes.

Writes `<out-dir>/train.json` and `<out-dir>/val.json`, each a self-contained COCO
file with the subset of images, their annotations, and the (filtered) category
list. Images stay in place; the JSONs reference them by the original file_name.

Usage:
    python scripts/coco_split.py annotations/instances_default.json \
        --out-dir annotations --drop-cat passenger --val-frac 0.2 --seed 0
"""

import argparse
import json
import os
import random


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ann_file")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--drop-cat", nargs="*", default=[], help="category NAMES to remove")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    coco = json.load(open(args.ann_file, encoding="utf-8"))
    drop = set(args.drop_cat)
    cats = [c for c in coco["categories"] if c["name"] not in drop]
    keep_cat_ids = {c["id"] for c in cats}
    dropped = [c["name"] for c in coco["categories"] if c["name"] in drop]
    print(f"categories: {len(coco['categories'])} -> {len(cats)} (dropped: {dropped or 'none'})")

    images = list(coco["images"])
    random.Random(args.seed).shuffle(images)
    n_val = max(1, round(len(images) * args.val_frac))
    val_ids = {im["id"] for im in images[:n_val]}
    print(f"images: {len(images)} -> train {len(images)-n_val} / val {n_val}")

    def subset(image_ids):
        imgs = [im for im in coco["images"] if im["id"] in image_ids]
        anns = [a for a in coco["annotations"]
                if a["image_id"] in image_ids and a["category_id"] in keep_cat_ids]
        return {"images": imgs, "annotations": anns, "categories": cats}

    os.makedirs(args.out_dir, exist_ok=True)
    for name, ids in [("train", {im["id"] for im in images[n_val:]}), ("val", val_ids)]:
        out = subset(ids)
        path = os.path.join(args.out_dir, f"{name}.json")
        json.dump(out, open(path, "w"))
        print(f"  wrote {path}: {len(out['images'])} imgs, {len(out['annotations'])} anns")


if __name__ == "__main__":
    main()
