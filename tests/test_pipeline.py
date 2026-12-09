"""轻量自检（不依赖 pytest）：`python tests/test_pipeline.py`

覆盖三件最容易在改动中悄悄坏掉的事：
1. 划分清单的口径（数量、无泄漏）；
2. 预处理与训练时是否一致（形状、归一化）；
3. 采样器是否真的按脸采样（步数、跨 epoch 换视角）。
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fer import (  # noqa: E402
    Config,
    GroupedEpochSampler,
    build_loaders,
    build_transforms,
    check_no_leakage,
    read_manifest,
)
from fer.metrics import bootstrap_ci, top1_metrics  # noqa: E402


def test_manifest() -> None:
    cfg = Config()
    splits = read_manifest(cfg)
    check_no_leakage(splits)

    assert len({s.base for s in splits["val"]}) == 1000, "val 应为 1000 张脸"
    assert len({s.base for s in splits["test"]}) == 1000, "test 应为 1000 张脸"

    for split in ("val", "test"):
        per_class = defaultdict(int)
        for s in splits[split]:
            per_class[s.label] += 1
        assert set(per_class.values()) == {250}, f"{split} 每类应各 250 条，实际 {dict(per_class)}"
        assert len(splits[split]) == 1000, f"{split} 应是单视角（1000 条记录）"

    labels = {s.label for s in splits["train"]}
    assert labels == {0, 1, 2, 3}, "train 应含 4 类"
    print(f"[ok] manifest: train {len(splits['train'])} 条 / val {len(splits['val'])} / test {len(splits['test'])}")


def test_transforms() -> None:
    cfg = Config()
    train_tf, eval_tf = build_transforms(cfg)
    img = Image.open(read_manifest(cfg)["test"][0].path).convert("RGB")

    a = np.asarray(train_tf(img))
    b = np.asarray(eval_tf(img))
    assert a.shape == (3, cfg.img_size, cfg.img_size), f"train 形状不对: {a.shape}"
    assert b.shape == (3, cfg.img_size, cfg.img_size), f"eval 形状不对: {b.shape}"
    assert -3.0 < float(b.min()) < float(b.max()) < 3.5, "归一化后的取值范围不像 ImageNet 标准化"
    print(f"[ok] transforms: shape {a.shape}, eval 范围 [{b.min():.2f}, {b.max():.2f}]")


def test_sampler() -> None:
    cfg = Config()
    train = read_manifest(cfg)["train"]
    faces = {s.base for s in train}

    s1 = GroupedEpochSampler(train, views=1, seed=0)
    assert len(s1) == len(faces), f"views=1 时应等于脸数 {len(faces)}，实际 {len(s1)}"
    s2 = GroupedEpochSampler(train, views=6, seed=0)
    assert len(s2) == len(faces) * 6, "views=6 时步数应为 6 倍脸数"

    s2.set_epoch(0)
    e0 = list(s2)
    s2.set_epoch(1)
    e1 = list(s2)
    assert len(e0) == len(e1) and all(0 <= i < len(train) for i in e0), "采样下标越界"
    assert e0 != e1, "不同 epoch 应抽到不同视角"
    print(f"[ok] sampler: {len(faces)} 张脸, views=1 -> {len(s1)} 步, views=6 -> {len(s2)} 步")


def test_loader_batches_mixed() -> None:
    """回归测试：DataLoader 出来的一批里必须混着 4 个类别。

    Paddle 的 ``BatchSampler(dataset, sampler, ...)`` 第一个位置参数是 dataset。
    曾经写成 ``BatchSampler(sampler, ...)``，自定义采样器被当成数据集包进
    ``SequenceSampler``，采样顺序悄悄退化成「按清单顺序」——清单按类别排序，
    于是每个 batch 全是同一类，训练直接塌成「全预测一个类」。
    """
    cfg = Config(num_workers=0, batch_size=32)
    _, train_loader, _, _, _ = build_loaders(cfg)
    seen = 0
    for x, y, _ in train_loader:
        labels = set(np.asarray(y).ravel().tolist())
        assert labels == {0, 1, 2, 3}, f"batch 里只有 {sorted(labels)} 类，采样顺序被破坏"
        seen += 1
        if seen >= 4:
            break
    print(f"[ok] loader: 前 {seen} 个 batch 都混含 4 类（每批 {x.shape[0]} 张）")


def test_metrics() -> None:
    probs = np.array([[0.9, 0.05, 0.03, 0.02], [0.02, 0.9, 0.05, 0.03], [0.05, 0.05, 0.85, 0.05]])
    y = np.array([0, 1, 2])
    m = top1_metrics(y, probs)
    assert abs(m["acc"] - 1.0) < 1e-9, m["acc"]
    # 第 4 类没有样本，macro-F1 会把它算成 0 -> 3/4
    assert abs(m["macro_f1"] - 0.75) < 1e-6, m["macro_f1"]
    assert m["per_class"][0]["support"] == 1
    lo, hi = bootstrap_ci(y, m["y_pred"], n_boot=200)
    assert lo <= 1.0 <= hi + 1e-9
    print(f"[ok] metrics: acc {m['acc']:.3f}, ece {m['ece']:.3f}, CI [{lo:.2f}, {hi:.2f}]")


def main() -> int:
    for fn in (test_manifest, test_transforms, test_sampler, test_loader_batches_mixed, test_metrics):
        fn()
    print("\n全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
