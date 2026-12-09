"""训练入口（配置驱动）。

推荐用法：超参写在 YAML 里，命令行只做覆盖::

    # 小组自采数据集
    python train.py --config configs/team.yaml
    python train.py --config configs/team.yaml --set lr=0.0001 epochs=60

    # AffectNet（项目里已训好的那个模型）
    python train.py --config configs/affectnet.yaml

    # 冒烟测试：只用 200 张脸、跑 2 个 epoch，验证整条流水线能通
    python train.py --config configs/affectnet.yaml --set epochs=2 img_size=96 batch_size=16 --limit 200 --no-pretrained

优先级：YAML < 命令行显式参数 < ``--set``。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import paddle

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fer import (  # noqa: E402
    Config,
    append_experiment,
    build_loaders,
    build_model,
    evaluate,
    fit,
    load_best,
    split_table,
)
from fer import viz  # noqa: E402
from fer.metrics import bootstrap_ci, domain_report  # noqa: E402
from fer.model import count_parameters  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="人脸表情识别训练")
    p.add_argument("--config", default=None, help="YAML 配置文件，如 configs/team.yaml")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="临时覆盖配置，如 --set lr=0.0001 epochs=60")
    p.add_argument("--root", default=None, help="项目根（manifest 里的 relpath 相对它）")
    p.add_argument("--manifest", default=None, help="划分清单")
    p.add_argument("--out-dir", default=None, help="输出目录")
    p.add_argument("--arch", default=None, choices=["resnet18", "resnet34", "mobilenet_v3_large"])
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--views", type=int, default=None, help="每轮每张脸采样几个视角")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--warmup-epochs", type=int, default=None)
    p.add_argument("--label-smoothing", type=float, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--no-pretrained", action="store_true", help="不加载 ImageNet 预训练权重（离线环境）")
    p.add_argument("--no-resume", action="store_true", help="忽略已有断点，从头训练")
    p.add_argument("--tta", action="store_true", help="测试时做水平翻转 TTA")
    p.add_argument("--limit", type=int, default=0, help="每类最多取 N 张脸，仅用于冒烟测试")
    p.add_argument("--note", default="", help="写进 experiments.csv 的备注，方便以后认这次实验")
    return p.parse_args()


def coerce(value: str, default: Any) -> Any:
    """把 ``--set`` 的字符串转成和默认值同类型。"""
    if isinstance(default, bool):
        return value.lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, tuple):
        return tuple(float(x) for x in value.split(","))
    return value


def build_config(args: argparse.Namespace) -> Config:
    """YAML 打底 → 命令行显式参数覆盖 → ``--set`` 最后覆盖。"""
    cfg = Config.from_yaml(args.config) if args.config else Config()
    known = {f.name for f in fields(Config)}

    overrides: dict[str, Any] = {}
    for key, attr in (
        ("root", "root"), ("manifest", "manifest"), ("out_dir", "out_dir"), ("arch", "arch"),
        ("img_size", "img_size"), ("batch_size", "batch_size"), ("num_workers", "num_workers"),
        ("views", "views_per_face"), ("epochs", "epochs"), ("lr", "lr"),
        ("weight_decay", "weight_decay"), ("warmup_epochs", "warmup_epochs"),
        ("label_smoothing", "label_smoothing"), ("dropout", "dropout"), ("patience", "patience"),
    ):
        value = getattr(args, key)
        if value is not None:
            overrides[attr] = value
    if args.no_pretrained:
        overrides["pretrained"] = False

    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"--set 要写成 KEY=VALUE，收到 {item!r}")
        key, value = item.split("=", 1)
        if key not in known:
            raise SystemExit(f"--set 里有不认识的字段 {key!r}，可选 {sorted(known)}")
        overrides[key] = coerce(value, getattr(cfg, key))

    return replace(cfg, **overrides)


def limit_splits(splits, per_class: int):
    """冒烟测试用：每个 split 的每类只留 per_class 张脸（同脸多视角一起保留）。"""
    if per_class <= 0:
        return splits
    out = {}
    for split, samples in splits.items():
        by_class, faces, kept = {}, set(), []
        for s in samples:
            if s.base in faces:
                kept.append(s)
                continue
            if by_class.get(s.label, 0) >= per_class:
                continue
            faces.add(s.base)
            by_class[s.label] = by_class.get(s.label, 0) + 1
            kept.append(s)
        out[split] = kept
    return out


def main() -> int:
    args = parse_args()
    cfg = build_config(args)

    device = "gpu" if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0 else "cpu"
    paddle.set_device(device)
    paddle.seed(cfg.seed)
    np.random.seed(cfg.seed)
    print(f"设备: {device} | 主干: {cfg.arch} | 输入: {cfg.img_size}px")
    print("配置:\n" + cfg.describe())

    splits, train_loader, val_loader, test_loader, sampler = build_loaders(cfg)
    if args.limit:
        splits = limit_splits(splits, args.limit)
        _, train_loader, val_loader, test_loader, sampler = build_loaders(cfg, splits=splits)
        print(f"[smoke] 每类每 split 限 {args.limit} 张脸")

    table = split_table(splits, cfg.classes)
    print(table.to_string(index=False))
    print(f"\n每轮步数: {len(train_loader)} | 每类: {', '.join(cfg.classes)}")

    model = build_model(cfg)
    print(f"参数: {count_parameters(model)['total_m']}M（可训练 {count_parameters(model)['trainable'] / 1e6:.2f}M）")

    result = fit(cfg, model, {"train": train_loader, "val": val_loader}, sampler, resume=not args.no_resume)

    # ── 最终评估 ─────────────────────────────────────────────
    load_best(cfg, model)
    crit = paddle.nn.CrossEntropyLoss()
    test_m = evaluate(model, test_loader, crit, tta=args.tta)
    val_m = evaluate(model, val_loader, crit, tta=args.tta)

    test_samples = splits["test"]
    idx = np.asarray(test_m["index"]).astype(int)
    sources = [test_samples[i].source if i < len(test_samples) else "unknown" for i in idx]

    lo, hi = bootstrap_ci(test_m["y_true"], test_m["y_pred"], "acc")
    domain = domain_report(test_m, sources)

    print("\n── test ──")
    print(f"acc {test_m['acc']:.4f} (95%CI {lo:.4f}~{hi:.4f}) | macro-F1 {test_m['macro_f1']:.4f} | ECE {test_m['ece']:.4f}")
    for row in domain:
        print(f"  {row['source']:<10} n={row['n']:<5} acc {row['acc']:.4f} macro-F1 {row['macro_f1']:.4f}")

    out = cfg.out_path
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "config": cfg.to_dict(),
        "device": device,
        "best_epoch": result["best_epoch"],
        "best_val_score": result["best_score"],
        "val": {k: val_m[k] for k in ("acc", "macro_f1", "loss", "ece", "per_class", "confusion")},
        "test": {k: test_m[k] for k in ("acc", "macro_f1", "loss", "ece", "per_class", "confusion")},
        "test_acc_ci95": [lo, hi],
        "domain": domain,
        "tta": bool(args.tta),
    }
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 出图 ─────────────────────────────────────────────────
    fig = out / "figures"
    viz.plot_training_curves(result["history"], fig / "curves.png", f"{cfg.arch} @ {cfg.img_size}px")
    viz.plot_confusion(test_m["confusion"], cfg.classes, fig / "confusion_test.png", "test 混淆矩阵")
    viz.plot_confusion(val_m["confusion"], cfg.classes, fig / "confusion_val.png", "val 混淆矩阵")
    viz.plot_per_class(test_m["per_class"], cfg.classes, fig / "per_class_test.png", "test 每类指标")
    viz.plot_reliability(test_m["y_true"], test_m["probs"], fig / "reliability.png")
    viz.plot_samples(splits["test"], fig / "samples_test.png", n=12, title="test 样本")

    # ── 实验记录：跨实验对比用 ────────────────────────────────
    exp = append_experiment(
        cfg,
        {
            "best_epoch": result["best_epoch"],
            "best_val_score": round(result["best_score"], 4),
            "val_acc": round(val_m["acc"], 4),
            "test_acc": round(test_m["acc"], 4),
            "test_macro_f1": round(test_m["macro_f1"], 4),
            "test_ece": round(test_m["ece"], 4),
        },
        note=args.note,
    )
    print(f"\n已保存：{out}/metrics.json、{fig}/ 6 张图、{exp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
