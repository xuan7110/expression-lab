"""数据管道：清单 → Dataset → Sampler → DataLoader。

设计要点
--------
1. **清单驱动**：split 由 ``models/affectnet/splits/splits_v3_files.csv`` 决定，训练代码不再自己扫目录、
   也不再自己切分；换一份清单就换一次实验。
2. **按脸采样**：同一张脸的 v00~v05 是近重复增强版本。``GroupedEpochSampler``
   每轮每张脸只抽 ``views_per_face`` 个，避免模型「背同一张脸」把 train 刷到 99%。
3. **评估单视角**：val / test 在清单里每张脸只有 1 条记录，这里不做任何抗拒。
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import paddle
import paddle.vision.transforms as T
from PIL import Image
from paddle.io import BatchSampler, DataLoader, Dataset, Sampler

from .config import Config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Sample:
    path: str
    label: int
    base: str        # 基座脸 ID，如 "angry/298"
    source: str      # affectnet | original


# ── 清单 ──────────────────────────────────────────────────────
def read_manifest(cfg: Config) -> Dict[str, List[Sample]]:
    """读划分清单，返回 {"train": [...], "val": [...], "test": [...]}。"""
    path = cfg.manifest_path
    if not path.exists():
        raise FileNotFoundError(
            f"找不到划分清单 {path}。\n"
            f"  当前 cfg.root = {cfg.root!r}（相对路径会按「运行目录」解析，notebook 在 notebooks/ 下跑时要覆盖成项目根）\n"
            f"  当前 cfg.manifest = {cfg.manifest!r}\n"
            "  清单生成：AffectNet 用 `python tools/make_split_v3.py`，小组数据用 `python tools/team_prepare.py`。"
        )
    out: Dict[str, List[Sample]] = defaultdict(list)
    idx = {c: i for i, c in enumerate(cfg.classes)}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["split"]].append(
                Sample(
                    path=str(cfg.root_path / row["relpath"]),
                    label=idx[row["label"]],
                    base=row["base_id"],
                    source=row["source"],
                )
            )
    for split in ("train", "val", "test"):
        out.setdefault(split, [])
    return dict(out)


def check_no_leakage(splits: Dict[str, List[Sample]]) -> None:
    """同一张脸绝不能出现在两个 split 里（同一 split 内多视角是允许的）。"""
    owner: Dict[str, str] = {}
    for split, rows in splits.items():
        for s in rows:
            prev = owner.setdefault(s.base, split)
            if prev != split:
                raise AssertionError(f"数据泄漏：{s.base} 同时在 {prev} 和 {split}")
    if not splits["train"] or not splits["val"] or not splits["test"]:
        raise AssertionError("某个 split 是空的，检查清单")


# ── 变换 ──────────────────────────────────────────────────────
def build_transforms(cfg: Config) -> tuple[T.Compose, T.Compose]:
    train_tf = T.Compose(
        [
            T.RandomResizedCrop(cfg.img_size, scale=(cfg.rrc_scale_min, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(cfg.rotation, fill=124),
            T.ColorJitter(*cfg.jitter),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            # 擦除放在归一化之后、用 0 填充：归一化空间里的 0 就是「平均肤色灰」，不是黑块。
            # 若在归一化前擦除再填 0，会得到 -2.1 的纯黑方块，和真实图像分布差得太远。
            T.RandomErasing(prob=cfg.erasing_prob, scale=(0.02, 0.12), value=0.0),
        ]
    )
    eval_tf = T.Compose(
        [T.Resize((cfg.img_size, cfg.img_size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    )
    return train_tf, eval_tf


# ── Dataset ───────────────────────────────────────────────────
class ImageList(Dataset):
    """把 [(路径, 标签)] 变成张量。返回 (image, label, index)，index 用于回查元数据。"""

    def __init__(self, samples: Sequence[Sample], transform):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        with Image.open(s.path) as im:
            img = self.transform(im.convert("RGB"))
        return img, np.int64(s.label), np.int64(i)


# ── Sampler ───────────────────────────────────────────────────
class GroupedEpochSampler(Sampler):
    """每轮为每张脸抽 ``views`` 个视角，打散后喂给 DataLoader。

    - 与「按图片 shuffle」的区别：按图片 shuffle 时一张脸的 6 个近重复版本会同时出现在
      同一个 epoch，等于把训练集放大 6 倍的同义重复，模型很快背下来。
    - ``set_epoch`` 让不同 epoch 抽到不同视角，等价于线下增强 + 线上增强的组合。
    """

    def __init__(self, samples: Sequence[Sample], views: int = 1, seed: int = 42):
        groups: Dict[str, List[int]] = defaultdict(list)
        for i, s in enumerate(samples):
            groups[s.base].append(i)
        self.groups = sorted(groups.items())   # 排序保证可复现
        self.views = max(1, int(views))
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.groups) * self.views

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        picked: List[int] = []
        for _, idxs in self.groups:
            if self.views <= len(idxs):
                picked.extend(rng.sample(idxs, self.views))     # 一轮内不重复
            else:
                picked.extend(rng.choices(idxs, k=self.views))
        rng.shuffle(picked)
        return iter(picked)


# ── Loader ────────────────────────────────────────────────────
def build_loaders(cfg: Config, splits: Dict[str, List[Sample]] | None = None):
    """返回 (splits, train_loader, val_loader, test_loader, train_sampler)。

    ``splits`` 传入已有的划分（冒烟测试用），None 时从清单读。
    """
    if splits is None:
        splits = read_manifest(cfg)
    check_no_leakage(splits)
    train_tf, eval_tf = build_transforms(cfg)

    train_set = ImageList(splits["train"], train_tf)
    val_set = ImageList(splits["val"], eval_tf)
    test_set = ImageList(splits["test"], eval_tf)

    sampler = GroupedEpochSampler(splits["train"], views=cfg.views_per_face, seed=cfg.seed)
    # paddle 的 DataLoader 只接受 batch_sampler，不接受 sampler，这里包一层。
    # 注意 BatchSampler 的第一个位置参数是 dataset，不是 sampler：写成位置参数会把
    # 自定义采样器当成数据集，悄悄退化成 SequenceSampler（顺序取样、按类别聚簇）。
    train_loader = DataLoader(
        train_set,
        batch_sampler=BatchSampler(sampler=sampler, batch_size=cfg.batch_size, drop_last=False),
        num_workers=cfg.num_workers,
        return_list=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, return_list=True
    )
    test_loader = DataLoader(
        test_set, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, return_list=True
    )
    return splits, train_loader, val_loader, test_loader, sampler


def split_table(splits: Dict[str, List[Sample]], classes: Iterable[str]) -> "object":
    """统计表：行 = 类别，列 = train/val/test 的脸数，附带来源拆分，供 EDA 用。"""
    import pandas as pd

    rows = []
    for split in ("train", "val", "test"):
        faces = defaultdict(set)
        for s in splits[split]:
            faces[s.label].add(s.base)
        for ci, cname in enumerate(classes):
            rows.append(
                {
                    "split": split,
                    "class": cname,
                    "faces": len(faces[ci]),
                    "files": sum(1 for s in splits[split] if s.label == ci),
                    "affectnet": len({s.base for s in splits[split] if s.label == ci and s.source == "affectnet"}),
                    "original": len({s.base for s in splits[split] if s.label == ci and s.source == "original"}),
                }
            )
    return pd.DataFrame(rows)
