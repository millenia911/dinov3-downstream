"""Frozen DINOv3 backbone wrapper.

Loads a DINOv3 ViT from a local Meta `.pth` checkpoint via the vendored
`facebookresearch/dinov3` submodule, freezes it, and exposes dense per-patch
features as spatial maps suitable for downstream task heads.

Design notes
------------
* The backbone is loaded through the submodule's own factory functions
  (``dinov3.hub.backbones``) rather than ``torch.hub.load``, which would execute
  ``hubconf.py`` and pull in segmentor/detector deps (torchmetrics, ...) we
  don't need.
* "Frozen" means: all parameters have ``requires_grad=False`` and the module is
  pinned to ``eval()`` mode (``train()`` is a no-op) so it never updates and its
  norm layers stay in inference mode even when the parent head is training.
* For detection we want a *feature pyramid*: DINOv3's
  ``get_intermediate_layers(x, n=[...], reshape=True)`` returns per-block feature
  maps of shape ``[B, D, gh, gw]``. We expose that as :meth:`forward_pyramid`.
"""

from __future__ import annotations

import os
import sys
from typing import Sequence

import torch
import torch.nn as nn

# repo root = two levels up from this file (dinotasks/backbone/ -> repo root)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# the facebookresearch/dinov3 git submodule lives at <repo root>/dinov3
DINOV3_REPO = os.path.join(_REPO_ROOT, "dinov3")

# arch name -> (hub factory function name, embed_dim). All ViT variants use
# patch_size 16 and 4 storage/register tokens; embed_dim is needed by heads to
# size their input projection without instantiating the model first.
DINOV3_ARCHS = {
    "vits16": ("dinov3_vits16", 384),
    "vits16plus": ("dinov3_vits16plus", 384),
    "vitb16": ("dinov3_vitb16", 768),
    "vitl16": ("dinov3_vitl16", 1024),
    "vitl16plus": ("dinov3_vitl16plus", 1024),
    "vith16plus": ("dinov3_vith16plus", 1280),
    "vit7b16": ("dinov3_vit7b16", 4096),
}


def _import_dinov3_backbones():
    """Import the submodule's backbone factory module, adding it to sys.path."""
    if DINOV3_REPO not in sys.path:
        sys.path.insert(0, DINOV3_REPO)
    from dinov3.hub import backbones  # noqa: WPS433 (local import by design)

    return backbones


class FrozenDinoV3Backbone(nn.Module):
    """A frozen DINOv3 ViT exposing dense patch features.

    Parameters
    ----------
    arch:
        One of :data:`DINOV3_ARCHS` (e.g. ``"vith16plus"``).
    weights:
        Path (or URL) to the Meta ``.pth`` checkpoint for this arch.
    out_layers:
        Which transformer blocks to tap for the feature pyramid, as a sequence
        of (possibly negative) block indices. Defaults to the last block only.
        Provide e.g. ``[-4, -3, -2, -1]`` to get a 4-level pyramid for an FPN.
    """

    def __init__(
        self,
        arch: str = "vith16plus",
        weights: str | None = None,
        out_layers: Sequence[int] = (-1,),
    ):
        super().__init__()
        if arch not in DINOV3_ARCHS:
            raise ValueError(f"Unknown arch {arch!r}. Choices: {list(DINOV3_ARCHS)}")
        factory_name, embed_dim = DINOV3_ARCHS[arch]

        backbones = _import_dinov3_backbones()
        factory = getattr(backbones, factory_name)
        model = factory(weights=weights) if weights is not None else factory(pretrained=False)

        self.model = model
        self.arch = arch
        self.embed_dim = embed_dim
        self.patch_size = int(model.patch_size)
        # get_intermediate_layers only matches positive block indices against the
        # loop counter, so normalize any negative indices against the depth.
        n_blocks = len(model.blocks)
        self.out_layers = tuple(idx % n_blocks for idx in out_layers)
        # one out_channels entry per tapped layer, for head construction
        self.out_channels = [embed_dim] * len(self.out_layers)

        self._freeze()

    def _freeze(self) -> None:
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

    def train(self, mode: bool = True):  # noqa: D401 - keep backbone frozen
        """Override: the backbone never leaves eval mode."""
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward_pyramid(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return a list of feature maps ``[B, D, gh, gw]``, one per ``out_layers``."""
        feats = self.model.get_intermediate_layers(
            x, n=self.out_layers, reshape=True, norm=True
        )
        return list(feats)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the last tapped layer's feature map ``[B, D, gh, gw]``."""
        return self.forward_pyramid(x)[-1]

    def grid_size(self, image_hw: tuple[int, int]) -> tuple[int, int]:
        """Patch-grid (gh, gw) for an input image of size (H, W)."""
        h, w = image_hw
        return h // self.patch_size, w // self.patch_size
