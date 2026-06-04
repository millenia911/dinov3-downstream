"""
dinov3_pca_map.py
-----------------
Reproduce the DINOv3/DINOv2 paper's RGB PCA feature visualization.

The paper's recipe (not just "PCA -> 3 channels"):
  1. Run PCA on the patch features; the 1st principal component separates
     foreground from background. Threshold it to get a foreground mask.
  2. Run a SECOND PCA (3 components) on the foreground patches only, and map
     those 3 components to R, G, B.
  3. Background patches are painted a flat color.

Pass MULTIPLE images and the PCA is fit jointly, so the same parts (e.g. helmets,
heads, wheels) get the SAME color across every image -- ideal for eyeballing
whether DINOv3 separates your classes consistently across the dataset.

Install:
  pip install torch transformers pillow matplotlib numpy scikit-learn

Run:
  python dinov3_pca_map.py crop1.jpg crop2.jpg crop3.jpg
"""

import sys
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from transformers import AutoImageProcessor, AutoModel

# ----------------------------- Config ---------------------------------------
MODEL_NAME = "facebook/dinov3-vith16plus-pretrain-lvd1689m"  # vitb16 / vitl16 for sharper maps
IMG_SIZE = 768            # must be a multiple of the patch size (16)
FG_THRESHOLD = 0.        # foreground cutoff on the normalized 1st PC (0..1)
INVERT_FG = False         # flip if foreground/background come out swapped
BG_COLOR = (0, 0, 0)      # color for background patches
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------- Model -----------------------------------------
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
PATCH = model.config.patch_size
N_SKIP = 1 + model.config.num_register_tokens    # drop 1 CLS + register tokens


@torch.inference_mode()
def extract_features(image_path):
    """Return (feats[gh,gw,D] numpy, pil_image)."""
    image = Image.open(image_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    inputs = processor(images=image, return_tensors="pt", do_resize=False).to(DEVICE)
    last = model(**inputs).last_hidden_state[0]
    H, W = inputs.pixel_values.shape[-2:]
    gh, gw = H // PATCH, W // PATCH
    patches = last[N_SKIP:]
    assert patches.shape[0] == gh * gw, (
        f"Expected {gh*gw} patch tokens, got {patches.shape[0]}. "
        f"Make sure IMG_SIZE is a multiple of {PATCH}."
    )
    return patches.reshape(gh, gw, -1).cpu().numpy(), image


def pca_rgb_maps(image_paths, out_path="pca_maps.png"):
    feats, images, sizes, flats = [], [], [], []
    for p in image_paths:
        f, im = extract_features(p)
        feats.append(f); images.append(im); sizes.append(f.shape[:2])
        flats.append(f.reshape(-1, f.shape[-1]))
    counts = [fl.shape[0] for fl in flats]
    X = np.concatenate(flats, axis=0)            # [total_patches, D]

    # ---- Step 1: foreground / background from the 1st principal component ----
    p1 = PCA(n_components=1).fit_transform(X)[:, 0]
    p1n = (p1 - p1.min()) / (np.ptp(p1) + 1e-8)
    if INVERT_FG:
        p1n = 1.0 - p1n
    fg = p1n > FG_THRESHOLD
    if fg.sum() < 10:                            # safety: threshold too aggressive
        print("warning: almost no foreground; using all patches. Tune FG_THRESHOLD / INVERT_FG.")
        fg = np.ones_like(fg, dtype=bool)

    # ---- Step 2: PCA -> RGB on foreground only (fit jointly = shared colors) ----
    pca3 = PCA(n_components=3).fit(X[fg])
    rgb = pca3.transform(X)                       # [total_patches, 3]
    lo, hi = rgb[fg].min(0), rgb[fg].max(0)
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-8), 0, 1)

    # ---- Render input / PCA map per image ----
    n = len(image_paths)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8), squeeze=False)
    start = 0
    for k in range(n):
        c, (gh, gw) = counts[k], sizes[k]
        sel = slice(start, start + c); start += c
        out = rgb[sel].copy()
        out[~fg[sel]] = BG_COLOR
        out = out.reshape(gh, gw, 3)
        axes[0][k].imshow(images[k]); axes[0][k].axis("off"); axes[0][k].set_title("input")
        axes[1][k].imshow(out, interpolation="nearest"); axes[1][k].axis("off"); axes[1][k].set_title("PCA RGB")

    plt.tight_layout(); plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved {out_path}")
    return fig


if __name__ == "__main__":
    paths = sys.argv[1:] or ["motorcycle_crop.jpg"]
    print(f"running PCA over {len(paths)} image(s) on {DEVICE} ...")
    pca_rgb_maps(paths)
    plt.show()