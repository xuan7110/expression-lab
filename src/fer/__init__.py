"""fer —— 人脸表情识别（四类）的可复用训练包。

用法::

    from fer import Config, build_loaders, build_model, fit, load_best, evaluate

    cfg = Config()
    splits, train_loader, val_loader, test_loader, sampler = build_loaders(cfg)
    model = build_model(cfg)
    fit(cfg, model, {"train": train_loader, "val": val_loader}, sampler)
"""

from .config import Config
from .data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ImageList,
    Sample,
    GroupedEpochSampler,
    build_loaders,
    build_transforms,
    check_no_leakage,
    read_manifest,
    split_table,
)
from .engine import (
    EMA,
    evaluate,
    fit,
    load_best,
    lr_at,
    select_score,
    train_one_epoch,
)
from .metrics import bootstrap_ci, domain_report, expected_calibration_error, top1_metrics
from .model import build_model, count_parameters, summary
from .tracker import append_experiment

__all__ = [
    "Config",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "ImageList",
    "Sample",
    "GroupedEpochSampler",
    "build_loaders",
    "build_transforms",
    "check_no_leakage",
    "read_manifest",
    "split_table",
    "EMA",
    "evaluate",
    "fit",
    "load_best",
    "lr_at",
    "select_score",
    "train_one_epoch",
    "append_experiment",
    "bootstrap_ci",
    "domain_report",
    "expected_calibration_error",
    "top1_metrics",
    "build_model",
    "count_parameters",
    "summary",
]

__version__ = "0.3.0"
