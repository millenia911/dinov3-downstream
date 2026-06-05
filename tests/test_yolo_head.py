"""Fast smoke test for the YOLO head: overfit a fixed synthetic batch.

No backbone/weights -- feeds a fixed random feature map. Validates assignment +
loss + NMS postprocess on CPU in a few seconds.

Run:  PYTHONPATH=. python tests/test_yolo_head.py   (or: pytest tests/)
"""

import torch

from dinotasks.detection.heads.yolo import YoloHead


def test_yolo_overfits_synthetic_batch():
    torch.manual_seed(0)
    head = YoloHead(in_channels=[256], num_classes=3, image_size=224, hidden_dim=64, n_stem_convs=2)

    feat = torch.randn(2, 256, 14, 14)   # stride = 224/14 = 16
    targets = [
        {"boxes": torch.tensor([[20., 20, 90, 90], [120, 130, 200, 210]]), "labels": torch.tensor([0, 2])},
        {"boxes": torch.tensor([[40., 50, 150, 180]]), "labels": torch.tensor([1])},
    ]

    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    first = None
    for step in range(300):
        losses = head.loss(head([feat]), targets)
        total = sum(losses.values())
        opt.zero_grad(); total.backward(); opt.step()
        if step == 0:
            first = float(total.detach())
    final = float(total.detach())
    print(f"loss {first:.3f} -> {final:.3f}")
    assert final < 0.3 * first, f"YOLO head failed to overfit: {first:.3f} -> {final:.3f}"

    # postprocess should recover the right number of objects per image
    res = head.postprocess(head([feat]), image_sizes=[(224, 224), (224, 224)], score_thresh=0.3)
    print("dets:", [len(r["boxes"]) for r in res], "labels:", [r["labels"].tolist() for r in res])
    assert len(res[0]["boxes"]) >= 2 and len(res[1]["boxes"]) >= 1


if __name__ == "__main__":
    test_yolo_overfits_synthetic_batch()
    print("ok")
