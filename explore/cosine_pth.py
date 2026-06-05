"""
main_pth.py
-----------
Same interactive cosine-similarity explorer as main.py, but loads the backbone
from a raw Meta AI `.pth` checkpoint instead of the Hugging Face hub.

The `.pth` weights are just a state_dict -- they don't carry the model code or a
preprocessor. So we:
  1. build the architecture from the vendored `dinov3/` git submodule
     (facebookresearch/dinov3) via torch.hub with source="local", and
  2. do preprocessing ourselves (ImageNet mean/std normalization).

Click anywhere on the image to set the reference patch; the cosine-similarity
heatmap to all other patches updates live. The backbone runs ONCE when the image
loads, so each click only recomputes a fast dot product.

Install:
  pip install torch torchvision pillow matplotlib numpy

Run:
  python main_pth.py path/to/image.jpg
  # or set WEIGHTS_PATH below / pass it as the 2nd arg:
  python main_pth.py path/to/image.jpg path/to/dinov3_vith16plus_*.pth

Interactivity needs a GUI matplotlib backend (TkAgg / Qt5Agg / MacOSX as a
script; `%matplotlib widget` in Jupyter).
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from torchvision.transforms import v2

# ----------------------------- Config ---------------------------------------
# Folder of the vendored facebookresearch/dinov3 repo (the git submodule).
# This script lives in explore/, so the repo root is one level up.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.join(_REPO_ROOT, "dinov3")
# Path to the Meta AI .pth checkpoint (resolved against the repo root, so the
# script works regardless of the current working directory).
WEIGHTS_PATH = os.path.join(
    _REPO_ROOT, "weights", "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"
)

IMG_SIZE = 1088           # must be a multiple of the patch size (16)
CLAMP_NEGATIVE = True     # clamp similarity at 0 for cleaner contrast; False shows anti-correlation
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ImageNet stats -- the standard eval transform for the LVD-1689M (web) weights.
# Use (0.430, 0.411, 0.296) / (0.213, 0.156, 0.143) instead for SAT-493M weights.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ----------------------------- Model -----------------------------------------
def load_model(weights_path):
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {weights_path}\n"
            f"Pass it as the 2nd CLI arg or edit WEIGHTS_PATH. (Download still in progress?)"
        )
    # Import the backbone factory directly rather than via torch.hub.load, which
    # executes hubconf.py -- that eagerly imports the segmentor/detector heads and
    # drags in heavy deps (torchmetrics, etc.) we don't need for a bare backbone.
    if REPO_DIR not in sys.path:
        sys.path.insert(0, REPO_DIR)
    from dinov3.hub.backbones import dinov3_vith16plus

    model = dinov3_vith16plus(weights=weights_path)
    return model.to(DEVICE).eval()


model = load_model(sys.argv[2] if len(sys.argv) > 2 else WEIGHTS_PATH)
PATCH = model.patch_size                          # 16

# Preprocessing: tensor -> float[0,1] -> normalize. We resize the PIL image
# ourselves (to keep aspect ratio + patch-multiple dims), so no resize here.
to_tensor = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def resize_keep_ratio(image, max_size, patch_size):
    """Resize image so the largest side equals max_size, preserving aspect ratio.
    Both dimensions are rounded to the nearest multiple of patch_size."""
    w, h = image.size
    scale = max_size / max(w, h)
    new_w = round(w * scale / patch_size) * patch_size
    new_h = round(h * scale / patch_size) * patch_size
    return image.resize((new_w, new_h))


@torch.inference_mode()
def extract_features(image_path):
    """Return (feats[gh,gw,D], pil_image)."""
    image = Image.open(image_path).convert("RGB")
    image = resize_keep_ratio(image, IMG_SIZE, PATCH)
    x = to_tensor(image).unsqueeze(0).to(DEVICE)      # [1, 3, H, W]
    # forward_features returns a dict; x_norm_patchtokens already excludes the
    # CLS token and any storage/register tokens -> no manual slicing needed.
    feats = model.forward_features(x)["x_norm_patchtokens"][0]   # [gh*gw, D]
    H, W = x.shape[-2:]
    gh, gw = H // PATCH, W // PATCH
    assert feats.shape[0] == gh * gw, (
        f"Expected {gh*gw} patch tokens, got {feats.shape[0]}. "
        f"Make sure IMG_SIZE is a multiple of {PATCH}."
    )
    return feats.reshape(gh, gw, -1), image


class CosineExplorer:
    """Click-to-pick reference patch; live cosine heatmap overlay."""

    def __init__(self, image_path):
        feats, self.image = extract_features(image_path)
        self.gh, self.gw = feats.shape[:2]
        self.fn = F.normalize(feats, dim=-1)      # precompute normalized features once

        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        w, h = self.image.size
        extent = [0, w, h, 0]       # shared pixel coordinate frame
        self.ax.imshow(self.image, extent=extent)
        self.heat = self.ax.imshow(
            np.zeros((self.gh, self.gw)), extent=extent,
            cmap="turbo", alpha=0.0, vmin=0, vmax=1, interpolation="bilinear",
        )
        self.marker, = self.ax.plot([], [], "x", color="red",
                                    markersize=14, markeredgewidth=3)
        self.ax.set_title("click anywhere to set the reference patch")
        self.ax.axis("off")
        self.fig.canvas.mpl_connect("button_press_event", self._onclick)

    def _onclick(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return
        x, y = event.xdata, event.ydata
        w, h = self.image.size
        j = min(int(x / w * self.gw), self.gw - 1)
        i = min(int(y / h * self.gh), self.gh - 1)

        sim = self.fn @ self.fn[i, j]             # [gh, gw] cosine similarity
        if CLAMP_NEGATIVE:
            sim = sim.clamp(min=0)
        self.heat.set_data(sim.cpu().numpy())
        self.heat.set_clim(0 if CLAMP_NEGATIVE else -1, 1)
        self.heat.set_alpha(0.6)
        self.marker.set_data([x], [y])
        self.ax.set_title(f"reference patch (row {i}, col {j}) of {self.gh}x{self.gw}")
        self.fig.canvas.draw_idle()

    def show(self):
        plt.show()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "motorcycle_crop.jpg"
    print(f"loading {path} on {DEVICE} ...")
    CosineExplorer(path).show()
