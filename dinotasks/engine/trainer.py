"""Head-agnostic training loop.

Because every head implements the same :class:`DetectionHead` contract
(``forward`` -> ``loss`` returning named scalars), this loop works unchanged for
DETR or YOLO. Only the frozen backbone's *non*-parameters are skipped by the
optimizer (it has none requiring grad), so we only ever optimize head params.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader


def trainable_parameters(model) -> list[torch.nn.Parameter]:
    """Only head params require grad; the backbone is frozen."""
    return [p for p in model.parameters() if p.requires_grad]


def move_targets(targets: list[dict], device) -> list[dict]:
    return [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in targets]


def train_one_epoch(
    model,
    loader: DataLoader,
    optimizer,
    device,
    scaler: torch.cuda.amp.GradScaler | None = None,
    log_every: int = 50,
) -> dict[str, float]:
    model.train()  # head -> train; backbone stays eval via its train() override
    running: dict[str, float] = {}

    for step, (images, targets) in enumerate(loader):
        images = images.to(device)
        targets = move_targets(targets, device)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            outputs = model(images)
            losses = model.head.loss(outputs, targets)
            total = sum(losses.values())

        if scaler is not None:
            scaler.scale(total).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            total.backward()
            optimizer.step()

        for k, v in losses.items():
            running[k] = running.get(k, 0.0) + float(v)
        if step % log_every == 0:
            msg = " ".join(f"{k}={float(v):.4f}" for k, v in losses.items())
            print(f"  step {step}/{len(loader)}  total={float(total):.4f}  {msg}")

    return {k: v / max(len(loader), 1) for k, v in running.items()}
