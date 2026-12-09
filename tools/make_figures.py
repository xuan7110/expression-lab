"""生成报告用的数据可视化图（不训练、不需要 GPU）。

用法::

    python tools/make_figures.py            # 图存到 docs/figures/
    python tools/make_figures.py --history models/affectnet/history.json

产出
----
* 01_dataset_overview.png  —— 每类每 split 的脸数
* 02_source_mix.png        —— 各 split 的 AffectNet / 原始构成
* 03_views_per_face.png    —— 每张脸的视角数分布（为什么必须按脸采样）
* 04_samples_train.png     —— train 样本网格
* 05_curves.png            —— 当前划分的训练曲线（读 models/affectnet/history.json）
* 06_lr_schedule.png       —— 学习率调度（warmup + cosine）
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fer import viz  # noqa: E402
from fer.data import Sample  # noqa: E402
from fer.config import Config  # noqa: E402


def load_rows(manifest: Path):
    with open(manifest, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def table_from_rows(rows, data_root: Path):
    """复刻 data.split_table 的统计口径，但不依赖 paddle（这里只要 pandas + csv）。"""
    import pandas as pd

    classes = ["angry", "happy", "sad", "surprised"]
    out = []
    for split in ("train", "val", "test"):
        sub = [r for r in rows if r["split"] == split]
        for ci, cname in enumerate(classes):
            faces = {r["base_id"] for r in sub if r["label"] == cname}
            out.append(
                {
                    "split": split,
                    "class": cname,
                    "faces": len(faces),
                    "files": sum(1 for r in sub if r["label"] == cname),
                    "affectnet": len({r["base_id"] for r in sub if r["label"] == cname and r["source"] == "affectnet"}),
                    "original": len({r["base_id"] for r in sub if r["label"] == cname and r["source"] == "original"}),
                }
            )
    return pd.DataFrame(out)


def plot_views_per_face(rows, path) -> str:
    import matplotlib.pyplot as plt

    seen = defaultdict(set)
    for r in rows:
        seen[r["base_id"]].add(r["relpath"])
    faces = defaultdict(int)
    images = defaultdict(int)
    for group in seen.values():
        faces[len(group)] += 1
        images[len(group)] += len(group)

    xs = sorted(faces)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.9))
    b1 = ax1.bar(xs, [faces[x] for x in xs], color="#2b6cb0", width=0.6)
    ax1.set_xticks(xs)
    ax1.bar_label(b1, fontsize=9)
    ax1.set_title(f"每张脸有几个视角（共 {sum(faces.values())} 张脸）")
    ax1.set_xlabel("视角数")
    ax1.set_ylabel("脸数")
    ax1.grid(axis="y", alpha=0.3)

    total_img = sum(images.values())
    b2 = ax2.bar(xs, [100 * images[x] / total_img for x in xs], color="#dd6b20", width=0.6)
    ax2.set_xticks(xs)
    ax2.bar_label(b2, fmt="%.0f%%", fontsize=9)
    ax2.set_title(f"这些脸占全部图片的比例（共 {total_img} 张）")
    ax2.set_xlabel("视角数")
    ax2.set_ylabel("图片占比 %")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("多视角近重复：少数脸贡献了大量图片 → 必须按脸采样", fontsize=12)
    return viz._save(fig, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "models" / "affectnet" / "splits" / "splits_v3_files.csv"))
    ap.add_argument("--data-root", default=str(ROOT))
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures"))
    ap.add_argument("--history", default=str(ROOT / "models" / "affectnet" / "history.json"))
    ap.add_argument("--n-samples", type=int, default=12)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(Path(args.manifest))
    data_root = Path(args.data_root)

    table = table_from_rows(rows, data_root)
    viz.plot_dataset_overview(table, out / "01_dataset_overview.png")
    viz.plot_source_mix(table, out / "02_source_mix.png")
    plot_views_per_face(rows, out / "03_views_per_face.png")

    random.seed(42)
    train_rows = [r for r in rows if r["split"] == "train"]
    picked = random.sample(train_rows, min(args.n_samples, len(train_rows)))
    samples = [
        Sample(path=str(data_root / r["relpath"]), label=r["label"], base=r["base_id"], source=r["source"])
        for r in picked
    ]
    viz.plot_samples(samples, out / "04_samples_train.png", n=len(samples), title="train 样本（含多视角）")

    hist_path = Path(args.history)
    if hist_path.exists():
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        cfg_hist = hist.get("config", {})
        arch, size = cfg_hist.get("arch", "resnet18"), cfg_hist.get("img_size", 224)
        viz.plot_training_curves(
            hist["history"], out / "05_curves.png", f"{arch} @ {size}px（{len(hist['history'])} 轮）"
        )
        print(f"本次 run：best epoch {hist.get('best_epoch')}，best score {hist.get('best_score'):.4f}")
    else:
        print(f"[跳过] 找不到 {hist_path}，先跑一次 train.py")

    # 按新配置画学习率调度，训练前先确认超参
    train_faces = len({r["base_id"] for r in train_rows})
    cfg = Config()
    steps_per_epoch = max(1, train_faces // cfg.batch_size)
    viz.plot_lr_schedule(cfg, steps_per_epoch, out / "06_lr_schedule.png")
    print(f"train 脸数 {train_faces} → 每轮约 {steps_per_epoch} 步，共 {cfg.epochs * steps_per_epoch} 步")

    print(f"图已生成：{out}")
    for p in sorted(out.glob("*.png")):
        print(f"  {p.name}  {p.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
