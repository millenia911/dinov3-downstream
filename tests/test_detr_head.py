"""Fast smoke test for the DETR head: it should overfit a fixed synthetic batch.

No backbone / weights needed -- feeds the head a fixed random feature map, so it
runs in a few seconds on CPU. Validates the matcher + criterion + postprocess.

Run:  PYTHONPATH=. python tests/test_detr_head.py   (or: pytest tests/)
"""

import torch

from dinotasks.detection.heads.detr import DetrHead


def test_detr_overfits_synthetic_batch():
    torch.manual_seed(0)
    head = DetrHead(in_channels=[1280], num_classes=3, image_size=224,
                    num_queries=20, hidden_dim=64, nheads=4, dec_layers=2)

    feat = torch.randn(2, 1280, 14, 14)
    targets = [
        {"boxes": torch.tensor([[10., 10, 80, 80], [100, 100, 180, 200]]), "labels": torch.tensor([0, 2])},
        {"boxes": torch.tensor([[30., 40, 120, 160]]), "labels": torch.tensor([1])},
    ]

    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    first = None
    for step in range(250):
        losses = head.loss(head([feat]), targets)
        total = sum(losses.values())
        opt.zero_grad(); total.backward(); opt.step()
        if step == 0:
            first = float(total.detach())
    final = float(total.detach())

    # loss should collapse on a memorizable batch
    assert final < 0.1 * first, f"DETR head failed to overfit: {first:.3f} -> {final:.3f}"

    # and recover the right per-image detection counts
    head.eval()
    res = head.postprocess(head([feat]), image_sizes=[(224, 224), (224, 224)], score_thresh=0.3)
    assert len(res[0]["boxes"]) == 2
    assert len(res[1]["boxes"]) == 1


if __name__ == "__main__":
    test_detr_overfits_synthetic_batch()
    print("ok")
