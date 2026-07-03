"""
cosine_box_pth.py
-----------------
Region-based cosine-similarity explorer, loaded from a raw Meta AI `.pth`
checkpoint (same backbone-loading path as `cosine_pth.py`).

Where `cosine_pth.py` compares a *single* clicked patch against every other
patch, this version compares an *area* (a box you drag over the image) against
every patch. The box selects a set of patches; those are aggregated into one
reference descriptor, and the cosine-similarity heatmap to all patches updates
when you release the mouse.

Aggregation of the selected patches into a reference descriptor:
  - "mean": average the selected patch features, then measure cosine sim of
    every patch to that prototype. Emphasizes what the region has in common.
  - "max":  for each patch, take the max cosine sim over all selected patches.
    A patch lights up if it resembles ANY part of the region.
Press `m` to toggle between the two modes; the last box is recomputed live.

Install:
  pip install torch torchvision pillow matplotlib numpy

Run:
  python explore/cosine_box_pth.py path/to/image.jpg
  # optionally pass the checkpoint as the 2nd arg:
  python explore/cosine_box_pth.py path/to/image.jpg path/to/dinov3_vith16plus_*.pth

Interactivity needs a GUI matplotlib backend (TkAgg / Qt5Agg / MacOSX as a
script). Drag a rectangle to set the reference region.
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector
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
AGG = "mean"              # initial aggregation over the box's patches: "mean" or "max"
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


class BoxCosineExplorer:
    """Drag a box to pick a reference region; live cosine heatmap overlay."""

    def __init__(self, image_path):
        feats, self.image = extract_features(image_path)
        self.gh, self.gw = feats.shape[:2]
        self.fn = F.normalize(feats, dim=-1)      # precompute normalized features once
        self.agg = AGG
        self.last_box = None                      # (i0, i1, j0, j1) patch indices, for re-render on toggle

        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        w, h = self.image.size
        extent = [0, w, h, 0]       # shared pixel coordinate frame
        self.ax.imshow(self.image, extent=extent)
        self.heat = self.ax.imshow(
            np.zeros((self.gh, self.gw)), extent=extent,
            cmap="turbo", alpha=0.0, vmin=0, vmax=1, interpolation="bilinear",
        )
        # Outline of the selected region (in pixel coords), drawn on release.
        self.box_patch, = self.ax.plot([], [], "-", color="red", linewidth=2)
        self.ax.axis("off")
        self._set_title()

        # RectangleSelector gives us the drag box; we snap it to the patch grid.
        self.selector = RectangleSelector(
            self.ax, self._onselect, useblit=True, button=[1],
            minspanx=1, minspany=1, spancoords="pixels", interactive=False,
        )
        self.fig.canvas.mpl_connect("key_press_event", self._onkey)

    def _set_title(self):
        self.ax.set_title(
            f"drag a box to set the reference region  |  mode: {self.agg} "
            f"(press 'm' to toggle)"
        )

    def _onkey(self, event):
        if event.key == "m":
            self.agg = "max" if self.agg == "mean" else "mean"
            self._set_title()
            if self.last_box is not None:
                self._render(*self.last_box)
            self.fig.canvas.draw_idle()

    def _onselect(self, eclick, erelease):
        w, h = self.image.size
        x0, x1 = sorted((eclick.xdata, erelease.xdata))
        y0, y1 = sorted((eclick.ydata, erelease.ydata))
        # Map pixel span -> inclusive patch-index span (at least one patch wide).
        j0 = min(int(x0 / w * self.gw), self.gw - 1)
        j1 = min(int(x1 / w * self.gw), self.gw - 1)
        i0 = min(int(y0 / h * self.gh), self.gh - 1)
        i1 = min(int(y1 / h * self.gh), self.gh - 1)
        self.last_box = (i0, i1, j0, j1)
        self._render(i0, i1, j0, j1)
        self.fig.canvas.draw_idle()

    def _render(self, i0, i1, j0, j1):
        w, h = self.image.size
        region = self.fn[i0:i1 + 1, j0:j1 + 1].reshape(-1, self.fn.shape[-1])  # [K, D]

        if self.agg == "mean":
            # Mean of unit vectors, renormalized -> a single prototype direction.
            ref = F.normalize(region.mean(dim=0), dim=-1)
            sim = self.fn @ ref                                    # [gh, gw]
        else:  # "max": each patch takes its best match to any region patch
            sim = (self.fn.reshape(-1, self.fn.shape[-1]) @ region.T)  # [gh*gw, K]
            sim = sim.max(dim=1).values.reshape(self.gh, self.gw)

        if CLAMP_NEGATIVE:
            sim = sim.clamp(min=0)
        self.heat.set_data(sim.cpu().numpy())
        self.heat.set_clim(0 if CLAMP_NEGATIVE else -1, 1)
        self.heat.set_alpha(0.6)

        # Draw the selected region outline snapped to patch edges (pixel coords).
        px0, px1 = j0 / self.gw * w, (j1 + 1) / self.gw * w
        py0, py1 = i0 / self.gh * h, (i1 + 1) / self.gh * h
        self.box_patch.set_data(
            [px0, px1, px1, px0, px0], [py0, py0, py1, py1, py0]
        )
        n = (i1 - i0 + 1) * (j1 - j0 + 1)
        self.ax.set_title(
            f"region rows {i0}-{i1}, cols {j0}-{j1} ({n} patches)  |  "
            f"mode: {self.agg} (press 'm' to toggle)"
        )

    def show(self):
        plt.show()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "motorcycle_crop.jpg"
    print(f"loading {path} on {DEVICE} ...")
    BoxCosineExplorer(path).show()
