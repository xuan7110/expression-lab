"""评估指标：准确率 / macro-F1 / 每类 P·R·F1 / ECE / bootstrap 置信区间 / 分域报告。

这些指标都是「报告里要写的那几个数」，所以单独成模块，方便训练时和最终评估时共用。
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def top1_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, object]:
    """一次算齐常用指标。probs 形状 (N, C)，未归一化也行（这里会归一化）。"""
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / np.clip(probs.sum(1, keepdims=True), 1e-12, None)
    y_true = np.asarray(y_true).astype(int)
    y_pred = probs.argmax(1)

    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0, labels=list(range(probs.shape[1]))
    )
    return {
        "acc": float((y_pred == y_true).mean()),
        "macro_f1": float(f1.mean()),
        "loss_ce": float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, None)).mean()),
        "ece": expected_calibration_error(y_true, probs),
        "per_class": [
            {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i in range(len(f1))
        ],
        "confusion": confusion_matrix(y_true, y_pred, labels=list(range(probs.shape[1]))).tolist(),
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
    }


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """ECE：把置信度分箱，比较「平均置信度」和「实际准确率」。label smoothing 会让模型偏自信。"""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str = "acc",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """bootstrap 95% 置信区间。1000 张测试样本时宽度约 ±2%，这就是「涨 1 个点算不算涨」的判据。"""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_pred[idx]
        if metric == "acc":
            vals[b] = (yt == yp).mean()
        else:
            vals[b] = precision_recall_fscore_support(
                yt, yp, average="macro", zero_division=0, labels=list(range(int(max(yt.max(), yp.max())) + 1))
            )[2].mean()
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def domain_report(
    metrics: Dict[str, object], sources: Sequence[str], order: Sequence[str] = ("affectnet", "original")
) -> list[dict]:
    """按数据来源拆分指标：AffectNet 自动标注噪声大，原始自建集人工校验过，分开报才诚实。"""
    y_true = np.asarray(metrics["y_true"])
    y_pred = np.asarray(metrics["y_pred"])
    sources = np.asarray(sources)
    rows = []
    for src in order:
        m = sources == src
        if not m.any():
            continue
        p, r, f1, _ = precision_recall_fscore_support(y_true[m], y_pred[m], average="macro", zero_division=0)
        rows.append(
            {
                "source": src,
                "n": int(m.sum()),
                "acc": float((y_true[m] == y_pred[m]).mean()),
                "macro_f1": float(f1),
                "macro_precision": float(p),
                "macro_recall": float(r),
            }
        )
    return rows
