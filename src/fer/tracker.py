"""实验记录：每次训练往 ``experiments.csv`` 追加一行，跨实验对比不用引额外依赖。

没有 MLflow / TensorBoard 时，这是最轻的替代：超参 + 最优轮 + test 指标一行一条，
用 Excel 或 pandas 打开就能比「哪组超参更好」。
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .config import Config

FIELDS = [
    "time", "fingerprint", "note",
    "manifest", "arch", "img_size", "batch_size", "views_per_face", "num_workers",
    "epochs", "lr", "weight_decay", "warmup_epochs", "label_smoothing", "ema_decay",
    "grad_clip", "dropout", "pretrained", "seed",
    "best_epoch", "best_val_score", "val_acc", "test_acc", "test_macro_f1", "test_ece",
]


def append_experiment(cfg: Config, metrics: Optional[Dict[str, Any]] = None, note: str = "") -> Path:
    """把这次实验追加到 ``cfg.out_path/experiments.csv``。

    ``metrics`` 里可以放 best_epoch / best_val_score / val_acc / test_acc / test_macro_f1 / test_ece，
    没给的列留空。
    """
    path = cfg.out_path / "experiments.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    row: Dict[str, Any] = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fingerprint": cfg.fingerprint(),
        "note": note,
        "manifest": cfg.manifest,
        "arch": cfg.arch,
        "img_size": cfg.img_size,
        "batch_size": cfg.batch_size,
        "views_per_face": cfg.views_per_face,
        "num_workers": cfg.num_workers,
        "epochs": cfg.epochs,
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
        "warmup_epochs": cfg.warmup_epochs,
        "label_smoothing": cfg.label_smoothing,
        "ema_decay": cfg.ema_decay,
        "grad_clip": cfg.grad_clip,
        "dropout": cfg.dropout,
        "pretrained": int(cfg.pretrained),
        "seed": cfg.seed,
    }
    row.update(metrics or {})
    exists = path.exists() and path.stat().st_size > 0
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})
    return path
