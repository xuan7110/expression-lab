"""可视化：训练曲线、混淆矩阵、每类指标、数据分布、样本网格、校准曲线。

所有函数都是「给一个输出路径就存图」，notebook 里只负责调用，逻辑留在包里。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 中文字体：Windows 上基本是雅黑；找不到就退回默认（英文标签仍可读）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {"train": "#2b6cb0", "val": "#dd6b20", "ema": "#2f855a", "test": "#6b46c1"}
CLASS_CN = {"angry": "生气", "happy": "高兴", "sad": "悲伤", "surprised": "惊讶"}


def _save(fig, path, tight: bool = True) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _style(ax, n_points: int) -> None:
    """点数很少时加点标记，否则一条竖线看不出来。"""
    if n_points <= 5:
        for ln in ax.get_lines():
            ln.set_marker("o")
            ln.set_markersize(5)


def plot_training_curves(history: List[Dict], path, title: str = "训练曲线") -> str:
    """2×2：loss / acc / macro-F1 / lr。raw 与 EMA 两条线，一眼看出泛化差距。"""
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(title, fontsize=14)

    axes[0, 0].plot(ep, [h["train_loss"] for h in history], color=COLORS["train"], label="train")
    axes[0, 0].plot(ep, [h["val_raw"]["loss"] for h in history], color=COLORS["val"], label="val (raw)")
    axes[0, 0].plot(ep, [h["val_ema"]["loss"] for h in history], color=COLORS["ema"], label="val (EMA)")
    axes[0, 0].set_title("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(ep, [h["train_acc"] for h in history], color=COLORS["train"], label="train")
    axes[0, 1].plot(ep, [h["val_raw"]["acc"] for h in history], color=COLORS["val"], label="val (raw)")
    axes[0, 1].plot(ep, [h["val_ema"]["acc"] for h in history], color=COLORS["ema"], label="val (EMA)")
    axes[0, 1].set_title("Accuracy")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(ep, [h["val_raw"]["macro_f1"] for h in history], color=COLORS["val"], label="val (raw)")
    axes[1, 0].plot(ep, [h["val_ema"]["macro_f1"] for h in history], color=COLORS["ema"], label="val (EMA)")
    axes[1, 0].set_title("Macro-F1")
    axes[1, 0].set_xlabel("epoch")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    lrs = [h.get("lr") for h in history]
    if all(v is not None for v in lrs):
        axes[1, 1].plot(ep, lrs, color="#4a5568")
    axes[1, 1].set_title("Learning rate")
    axes[1, 1].set_xlabel("epoch")
    axes[1, 1].grid(alpha=0.3)

    for ax in axes.ravel():
        _style(ax, len(ep))
    return _save(fig, path)


def plot_confusion(cm: Sequence[Sequence[int]], classes: Sequence[str], path, title: str = "混淆矩阵") -> str:
    cm = np.asarray(cm, dtype=float)
    row = cm.sum(1, keepdims=True)
    norm = np.divide(cm, np.clip(row, 1, None), out=np.zeros_like(cm), where=row > 0)

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center",
                    fontsize=9, color="white" if norm[i, j] > 0.5 else "#1a202c")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("行归一化比例", fontsize=8)
    return _save(fig, path)


def plot_per_class(per_class: List[Dict], classes: Sequence[str], path, title: str = "每类指标") -> str:
    x = np.arange(len(classes))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for k, (key, label, color) in enumerate(
        [("precision", "Precision", "#2b6cb0"), ("recall", "Recall", "#dd6b20"), ("f1", "F1", "#2f855a")]
    ):
        vals = [per_class[i][key] for i in range(len(classes))]
        bars = ax.bar(x + (k - 1) * w, vals, w, label=label, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, [f"{c}\n({CLASS_CN.get(c, c)})" for c in classes])
    ax.set_ylim(0, 1.12)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def plot_dataset_overview(table, path, title: str = "数据划分：每类每 split 的脸数") -> str:
    """table 来自 data.split_table()：列 split/class/faces/..."""
    import pandas as pd

    df = pd.DataFrame(table)
    piv = df.pivot_table(index="class", columns="split", values="faces", aggfunc="sum").fillna(0)
    order = [c for c in ("train", "val", "test") if c in piv.columns]
    piv = piv[order]
    ax = piv.plot(kind="bar", figsize=(9, 4.6), color=["#2b6cb0", "#dd6b20", "#2f855a"][: len(order)])
    ax.set_title(title)
    ax.set_xlabel("类别")
    ax.set_ylabel("脸数（去重视角）")
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=0)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.0f", fontsize=8, padding=2)
    return _save(ax.get_figure(), path)


def plot_source_mix(table, path, title: str = "各 split 的来源构成（AffectNet vs 原始）") -> str:
    import pandas as pd

    df = pd.DataFrame(table)
    g = df.groupby("split")[["affectnet", "original"]].sum()
    g = g.reindex([s for s in ("train", "val", "test") if s in g.index])
    ax = g.plot(kind="barh", stacked=True, figsize=(8, 3.6), color=["#805ad5", "#38a169"])
    ax.set_title(title)
    ax.set_xlabel("脸数")
    ax.grid(axis="x", alpha=0.3)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.0f", label_type="center", fontsize=8, color="white")
    return _save(ax.get_figure(), path)


def plot_samples(samples, path, n: int = 12, title: str = "样本预览") -> str:
    """samples: 可迭代的 Sample（有 .path / .label / .source）。"""
    from PIL import Image

    samples = list(samples)[:n]
    cols = min(6, max(1, len(samples)))
    rows = int(np.ceil(len(samples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.6))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, s in zip(axes.ravel(), samples):
        ax.imshow(Image.open(s.path).convert("RGB"))
        ax.set_title(f"{s.label} / {s.source}", fontsize=8, pad=3)
        ax.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.subplots_adjust(hspace=0.32, wspace=0.04, top=0.9)
    return _save(fig, path, tight=False)


def plot_reliability(y_true, probs, path, n_bins: int = 10, title: str = "置信度校准") -> str:
    """对角线 = 完美校准。曲线在对角线下方 = 过度自信（label smoothing 训练常见）。"""
    probs = np.asarray(probs)
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == np.asarray(y_true)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
            ns.append(int(m.sum()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot([0, 1], [0, 1], "--", color="#a0aec0", label="完美校准")
    ax1.plot(xs, ys, "o-", color="#2b6cb0", label="模型")
    ax1.set_xlabel("平均置信度")
    ax1.set_ylabel("实际准确率")
    ax1.set_title(title)
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.bar(xs, ns, width=0.08, color="#805ad5")
    ax2.set_xlabel("置信度")
    ax2.set_ylabel("样本数")
    ax2.set_title("置信度分布")
    ax2.grid(alpha=0.3)
    return _save(fig, path)


def plot_lr_schedule(cfg, steps_per_epoch: int, path, title: str = "学习率调度") -> str:
    """按当前 Config 画出 warmup + cosine 的学习率曲线，训练前先确认超参对不对。"""
    from .engine import lr_at

    total = cfg.epochs * steps_per_epoch
    warm = cfg.warmup_epochs * steps_per_epoch
    lrs = [lr_at(s, total, warm, cfg.lr) for s in range(total)]
    xs = np.arange(total) / max(1, steps_per_epoch)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(xs, lrs, color="#2b6cb0")
    ax.axvline(cfg.warmup_epochs, color="#a0aec0", ls="--", lw=1, label="warmup 结束")
    ax.set_xlabel("epoch")
    ax.set_ylabel("lr")
    ax.set_title(f"{title}（峰值 {cfg.lr:g}，最低 {cfg.lr * 0.01:g}）")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_augmentations(image_path, transform, path, n: int = 8, title: str = "训练增强效果", seed: int = 0) -> str:
    """同一张图连续过 n-1 次 train transform：用来确认增强没把表情毁掉。

    参数 ``transform`` 是 ``build_transforms(cfg)[0]``，输出已归一化的 (3,H,W) 张量。
    """
    import random

    from PIL import Image

    from .data import IMAGENET_MEAN, IMAGENET_STD

    mean = np.array(IMAGENET_MEAN, dtype="float32").reshape(3, 1, 1)
    std = np.array(IMAGENET_STD, dtype="float32").reshape(3, 1, 1)
    random.seed(seed)
    np.random.seed(seed)

    base = Image.open(image_path).convert("RGB")
    tiles = [("原图", np.asarray(base))]
    for i in range(max(0, n - 1)):
        t = np.asarray(transform(base), dtype="float32") * std + mean
        tiles.append((f"增强 {i + 1}", np.clip(t, 0, 1).transpose(1, 2, 0)))

    cols = min(4, len(tiles))
    rows = int(np.ceil(len(tiles) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.6))
    flat = np.atleast_1d(axes).ravel()
    for ax in flat:
        ax.axis("off")
    for ax, (label, arr) in zip(flat, tiles):
        ax.imshow(arr)
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.subplots_adjust(hspace=0.28, wspace=0.05, top=0.9)
    return _save(fig, path, tight=False)


def plot_model_comparison(rows: List[Dict], path, title: str = "模型对比") -> str:
    """rows: [{"name":..., "acc":..., "macro_f1":...}]，用于新旧模型/不同主干的横向对比。"""
    names = [r["name"] for r in rows]
    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(names)), 4.2))
    b1 = ax.bar(x - w / 2, [r["acc"] for r in rows], w, label="Accuracy", color="#2b6cb0")
    b2 = ax.bar(x + w / 2, [r["macro_f1"] for r in rows], w, label="Macro-F1", color="#dd6b20")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.3f}",
                    ha="center", fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(ncols=2)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)
