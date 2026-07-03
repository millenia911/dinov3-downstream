"""Multi-level YOLO (SimpleFeaturePyramid + FCOS size-range assignment).

Feeds a fixed stride-16 map through the neck to get 3 levels (strides 8/16/32),
then overfits a synthetic batch with both small and large boxes (which should
route to different levels). CPU, a few seconds.
"""

import torch

from dinotasks.detection.neck import SimpleFeaturePyramid
from dinotasks.detection.heads.yolo import YoloHead


def test_yolo_fpn_overfits():
    torch.manual_seed(0)
    neck = SimpleFeaturePyramid(in_channels=256, hidden_dim=64, in_stride=16, out_strides=(8, 16, 32))
    head = YoloHead(in_channels=neck.out_channels, num_classes=3, image_size=224, hidden_dim=64, n_stem_convs=2)

    feat = torch.randn(2, 256, 14, 14)            # stride-16 map (224/16)
    levels = neck(feat)
    assert [f.shape[-1] for f in levels] == [28, 14, 7], [f.shape for f in levels]

    targets = [
        {"boxes": torch.tensor([[20., 20, 45, 45], [60, 60, 200, 200]]), "labels": torch.tensor([0, 2])},  # small+large
        {"boxes": torch.tensor([[30., 40, 90, 120]]), "labels": torch.tensor([1])},
    ]
    opt = torch.optim.AdamW(list(neck.parameters()) + list(head.parameters()), lr=1e-2)
    first = None
    for step in range(300):
        out = head(neck(feat))
        losses = head.loss(out, targets)
        total = sum(losses.values())
        opt.zero_grad(); total.backward(); opt.step()
        if step == 0:
            first = float(total.detach())
    final = float(total.detach())
    print(f"FPN loss {first:.3f} -> {final:.3f}")
    assert final < 0.3 * first, f"multi-level YOLO failed to overfit: {first:.3f} -> {final:.3f}"

    res = head.postprocess(head(neck(feat)), image_sizes=[(224, 224), (224, 224)], score_thresh=0.3)
    print("dets:", [len(r["boxes"]) for r in res])
    assert len(res[0]["boxes"]) >= 2 and len(res[1]["boxes"]) >= 1


if __name__ == "__main__":
    test_yolo_fpn_overfits()
    print("ok")
