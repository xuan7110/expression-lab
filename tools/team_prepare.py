"""小组自采数据集的准备脚本（纯飞桨，不依赖 OpenCV）：裁剪 → 按组划分 → 训练集离线增强 → 生成清单。

为什么需要它
------------
``models/team/data/`` 里是手机原图（最高 4896×6528），不是裁好的脸；而 ``src/fer`` 的数据管道
（见 ``data.py``）只吃「已经裁好的脸 + 一份清单」。所以这一步把原图变成训练能直接用的样子。

产出目录（标准数据集结构，训练 / 验证 / 测试集各一个文件夹）::

    models/team/dataset/
    ├── train/{angry,happy,sad,surprised}/   原图 + 离线增强副本
    ├── val/{angry,happy,sad,surprised}/     只有原图
    └── test/{angry,happy,sad,surprised}/    只有原图

流程
----
1. **裁剪**：自拍构图里脸基本都在画面中间偏上，所以取一个以 (宽/2, 高×0.44) 为中心的正方形，
   边长 = ``--crop-scale`` × 短边（默认 0.86），再缩到 256×256。
   没有用人脸检测器：数据集只有 4 个人、构图一致，加检测器反而引入额外依赖和失败样本；
   如果之后想换成 PaddleHub 的 ``ultra_light_fast_generic_face_detector_1mb_640x640``，
   只需要替换 ``crop_face`` 一个函数。
2. **按组划分**：先按感知哈希（dHash）把近重复的照片（连拍、同一姿势）并成组，
   再按「组」做分层划分 train / val / test —— 同一组绝不跨 split，避免精度虚高。
3. **离线增强**：**只对 train** 做，把每类补到 ``--target-per-class`` 张（默认 250，四类合计 1000）。
   增强用 ``paddle.vision.transforms``，和 ``src/fer/data.py`` 里线上增强同一套手法。
   val / test 保持原图，一张都不增强。增强副本在清单里和原图共用同一个 ``base_id``，
   训练时的 ``GroupedEpochSampler`` 会把它们当成同一张脸的不同视角，每轮只抽一部分。
4. **写清单**：``models/team/splits/team_files.csv``（训练真正读的那份）、
   ``team_base.csv``（一行一张脸）、``team_stats.csv``、``prepare_report.json``。

用法::

    python tools/team_prepare.py                        # 默认：每类补到 250 张
    python tools/team_prepare.py --target-per-class 300 --seed 7
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import paddle.vision.transforms as T
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TEAM = ROOT / "models" / "team"
RAW = TEAM / "data"          # 手机原图（只读，不动）
DATASET = TEAM / "dataset"   # 训练真正用的图片：按 train / val / test 分文件夹
SPLITS = TEAM / "splits"     # 划分清单

CLASSES = ("angry", "happy", "sad", "surprised")
IMG = 256  # 裁剪后的边长；训练时管道会再 resize 到 cfg.img_size


# ── 裁剪 ──────────────────────────────────────────────────────
def crop_face(im: Image.Image, scale: float, center_y: float = 0.44) -> Image.Image:
    """取一个正方形裁剪框（脸在画面中间偏上），越界时把框挪回画面内。"""
    w, h = im.size
    side = int(round(min(w, h) * scale))
    side = min(side, w, h)
    x0 = int(round(w / 2 - side / 2))
    y0 = int(round(h * center_y - side / 2))
    x0 = max(0, min(x0, w - side))
    y0 = max(0, min(y0, h - side))
    return im.crop((x0, y0, x0 + side, y0 + side)).resize((IMG, IMG), Image.LANCZOS)


# ── 近重复分组 ────────────────────────────────────────────────
def dhash(gray: np.ndarray) -> np.ndarray:
    """8×8 差分哈希：同一姿势的连拍会得到几乎一样的哈希。"""
    small = np.asarray(Image.fromarray(gray).resize((9, 8), Image.BILINEAR))
    return (small[:, 1:] > small[:, :-1]).flatten()


def group_near_duplicates(hashes: dict[str, np.ndarray], threshold: int = 10) -> dict[str, str]:
    """并查集：dHash 汉明距离 ≤ threshold 的照片归为同一组。"""
    keys = sorted(hashes)
    parent = {k: k for k in keys}

    def find(a: str) -> str:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if int(np.count_nonzero(hashes[a] != hashes[b])) <= threshold:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    return {k: find(k) for k in keys}


# ── 离线增强 ──────────────────────────────────────────────────
def build_augment() -> T.Compose:
    """和 src/fer/data.py 的线上增强同一套手法（裁剪缩放 / 翻转 / 旋转 / 色彩抖动）。

    随机擦除（RandomErasing）只在线上做：它要在归一化之后填 0，离线存图没法做。
    """
    return T.Compose(
        [
            T.RandomResizedCrop(IMG, scale=(0.78, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(12, fill=124),
            T.ColorJitter(0.25, 0.25, 0.25, 0.05),
        ]
    )


# ── 主流程 ────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description="小组自采数据集准备（纯飞桨）")
    ap.add_argument("--target-per-class", type=int, default=250, help="训练集每类目标张数（含原图）")
    ap.add_argument("--crop-scale", type=float, default=0.86, help="裁剪正方形边长 = 该比例 × 短边")
    ap.add_argument("--center-y", type=float, default=0.44, help="裁剪框中心的高度比例")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dup-threshold", type=int, default=10, help="dHash 汉明距离 ≤ 该值算近重复")
    args = ap.parse_args()

    # 每次重跑都从干净目录开始，避免上次残留的图片混进清单
    if DATASET.exists():
        shutil.rmtree(DATASET)
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            (DATASET / split / cls).mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)

    # 1) 裁剪（先放内存，等划分确定后再落盘）
    records = []
    seen_md5: dict[str, str] = {}
    duplicates = []
    for cls in CLASSES:
        src_dir = RAW / cls
        if not src_dir.is_dir():
            print(f"[warn] 缺少类别目录 {src_dir}")
            continue
        for path in sorted(src_dir.iterdir()):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest in seen_md5:
                duplicates.append(f"{cls}/{path.name} == {seen_md5[digest]}")
                continue
            seen_md5[digest] = f"{cls}/{path.name}"
            try:
                with Image.open(path) as im:
                    crop = crop_face(im.convert("RGB"), args.crop_scale, args.center_y)
            except Exception as exc:  # 坏图跳过并记录，不要让整条流水线断掉
                print(f"[warn] 读不出 {path}: {exc}")
                continue
            records.append(
                {
                    "cls": cls,
                    "stem": path.stem,
                    "base_id": f"{cls}/{path.stem}",
                    "crop": np.asarray(crop),
                    "hash": dhash(np.asarray(crop.convert("L"))),
                }
            )
    print(f"裁剪完成：{len(records)} 张")
    for d in duplicates:
        print(f"  跳过完全重复: {d}")

    # 2) 近重复分组 + 按组分层划分
    #    注意：同一个组可能跨类别（同一个人拍了好几种情绪），所以按「组」整体分配 split，
    #    分配时看这个组里各类别的数量，让三个 split 的类别分布尽量贴近 70/15/15。
    group_of = group_near_duplicates({r["base_id"]: r["hash"] for r in records}, args.dup_threshold)
    group_members = defaultdict(list)
    for r in records:
        r["group"] = group_of[r["base_id"]]
        group_members[r["group"]].append(r)

    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    total_per_class = Counter(r["cls"] for r in records)
    want = {s: {c: total_per_class[c] * k for c in CLASSES} for s, k in ratios.items()}
    have = {s: Counter() for s in ratios}
    split_of = {}
    for group, members in sorted(group_members.items(), key=lambda kv: -len(kv[1])):
        cls_count = Counter(m["cls"] for m in members)

        def deficit(s: str) -> float:
            return sum(have[s][c] - want[s][c] for c in cls_count)

        pick = min(ratios, key=deficit)  # 离目标最远的那个 split
        split_of[group] = pick
        have[pick].update(cls_count)
    for r in records:
        r["split"] = split_of[r["group"]]

    # 3) 原图落盘 + 训练集离线增强
    augment = build_augment()
    rng = random.Random(args.seed)
    files_rows = []
    for r in records:
        rel = f"models/team/dataset/{r['split']}/{r['cls']}/{r['stem']}.jpg"
        Image.fromarray(r["crop"]).save(ROOT / rel, quality=92)
        r["relpath"] = rel
        files_rows.append(
            {
                "split": r["split"],
                "label": r["cls"],
                "orig_class": r["cls"],
                "source": "team",
                "base_id": r["base_id"],
                "relpath": rel,
                "view": 0,
            }
        )

    for cls in CLASSES:
        train_recs = [r for r in records if r["cls"] == cls and r["split"] == "train"]
        if not train_recs:
            continue
        need = max(0, args.target_per_class - len(train_recs))
        per = int(np.ceil(need / len(train_recs)))
        made = 0
        for r in train_recs:
            for k in range(1, per + 1):
                if made >= need:
                    break
                seed = rng.randrange(2**31 - 1)
                random.seed(seed)
                np.random.seed(seed)
                img = augment(r["crop"])
                rel = f"models/team/dataset/train/{cls}/{r['stem']}_aug{k:02d}.jpg"
                Image.fromarray(np.asarray(img).astype(np.uint8)).save(ROOT / rel, quality=92)
                files_rows.append(
                    {
                        "split": "train",
                        "label": cls,
                        "orig_class": cls,
                        "source": "team",
                        "base_id": r["base_id"],
                        "relpath": rel,
                        "view": k,
                    }
                )
                made += 1
        print(f"  {cls:<10} train 原图 {len(train_recs):3d} → 增强后 {len(train_recs) + made:4d} 张")

    # 4) 写清单
    header = ["split", "label", "orig_class", "source", "base_id", "relpath", "view"]

    def dump(name: str, head: list[str], rows: list[dict]) -> None:
        with open(SPLITS / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=head)
            w.writeheader()
            w.writerows(rows)

    dump("team_files.csv", header, files_rows)
    dump(
        "team_base.csv",
        ["split", "label", "source", "base_id", "group", "n_files"],
        [
            {
                "split": r["split"],
                "label": r["cls"],
                "source": "team",
                "base_id": r["base_id"],
                "group": r["group"],
                "n_files": sum(1 for x in files_rows if x["base_id"] == r["base_id"]),
            }
            for r in records
        ],
    )
    stats = [
        {
            "split": split,
            "class": cls,
            "faces": len({x["base_id"] for x in files_rows if x["split"] == split and x["label"] == cls}),
            "files": sum(1 for x in files_rows if x["split"] == split and x["label"] == cls),
        }
        for split in ("train", "val", "test")
        for cls in CLASSES
    ]
    dump("team_stats.csv", ["split", "class", "faces", "files"], stats)

    # 泄漏自检：同一张脸 / 同一个近重复组不能跨 split
    seen: dict[str, str] = {}
    for r in records:
        for key in (r["base_id"], "group:" + r["group"]):
            prev = seen.setdefault(key, r["split"])
            assert prev == r["split"], f"数据泄漏：{key} 同时在 {prev} 和 {r['split']}"

    report = {
        "raw_images": len(records),
        "exact_duplicates_skipped": duplicates,
        "groups": len({r["group"] for r in records}),
        "train_files": sum(1 for x in files_rows if x["split"] == "train"),
        "val_files": sum(1 for x in files_rows if x["split"] == "val"),
        "test_files": sum(1 for x in files_rows if x["split"] == "test"),
        "total_files": len(files_rows),
        "target_per_class": args.target_per_class,
        "crop_scale": args.crop_scale,
        "center_y": args.center_y,
        "seed": args.seed,
        "dup_threshold": args.dup_threshold,
    }
    (SPLITS / "prepare_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n图片目录：{DATASET}")
    print(f"清单已写：{SPLITS / 'team_files.csv'}")
    print(
        f"train {report['train_files']} / val {report['val_files']} / test {report['test_files']}"
        f"，合计 {report['total_files']} 张；近重复组 {report['groups']} 个"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
