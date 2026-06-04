"""
dinov3_cosine_interactive.py
----------------------------
Click anywhere on the image to set the reference patch; the cosine-similarity
heatmap to all other patches updates live. The backbone runs ONCE when the image
loads, so each click only recomputes a fast dot product.

Install:
  pip install torch transformers pillow matplotlib numpy

Run:
  python dinov3_cosine_interactive.py path/to/motorcycle_crop.jpg

Interactivity needs a GUI matplotlib backend:
  - As a script: backends like TkAgg / Qt5Agg / MacOSX work out of the box.
  - In Jupyter: put `%matplotlib widget` (needs ipympl) at the top of a cell;
    the default inline backend is NOT clickable.
"""

import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from transformers import AutoImageProcessor, AutoModel

# ----------------------------- Config ---------------------------------------
MODEL_NAME = "facebook/dinov3-vith16plus-pretrain-lvd1689m"  # vitb16 / vitl16 for sharper maps
IMG_SIZE = 1088           # must be a multiple of the patch size (16)
CLAMP_NEGATIVE = True    # clamp similarity at 0 for cleaner contrast; False shows anti-correlation
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------- Model -----------------------------------------
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
PATCH = model.config.patch_size                  # 16
N_SKIP = 1 + model.config.num_register_tokens    # drop 1 CLS + register tokens


@torch.inference_mode()
def extract_features(image_path):
    """Return (feats[gh,gw,D], pil_image)."""
    image = Image.open(image_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    inputs = processor(images=image, return_tensors="pt", do_resize=False).to(DEVICE)
    last = model(**inputs).last_hidden_state[0]   # [seq, D]
    H, W = inputs.pixel_values.shape[-2:]
    gh, gw = H // PATCH, W // PATCH
    patches = last[N_SKIP:]
    assert patches.shape[0] == gh * gw, (
        f"Expected {gh*gw} patch tokens, got {patches.shape[0]}. "
        f"Make sure IMG_SIZE is a multiple of {PATCH}."
    )
    return patches.reshape(gh, gw, -1), image


class CosineExplorer:
    """Click-to-pick reference patch; live cosine heatmap overlay."""

    def __init__(self, image_path):
        feats, self.image = extract_features(image_path)
        self.gh, self.gw = feats.shape[:2]
        self.fn = F.normalize(feats, dim=-1)      # precompute normalized features once

        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        extent = [0, IMG_SIZE, IMG_SIZE, 0]       # shared pixel coordinate frame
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
        j = min(int(x / IMG_SIZE * self.gw), self.gw - 1)
        i = min(int(y / IMG_SIZE * self.gh), self.gh - 1)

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