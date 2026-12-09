# -*- coding: utf-8 -*-
"""按「脸」(base group) 重新划分 train / val / test，并应用 labels_override。

设计要点
--------
1. 以 base_id = "<class>/<num>" 为最小单位；同一张脸的所有增强视角整体进同一 split，
   杜绝 v00 在 train、v03 在 test 的泄漏。
2. 先剔除 labels_override.csv 中 action=drop 的 401 个坏样本组（全部来自 AffectNet），
   再应用 10 条 relabel 修正标签。
3. val / test 每类 250 张 = 200 AffectNet + 50 原始自建脸，使域比例贴近训练集；
   每张脸只取 1 个视角（优先 v00），其余增强视角不参与评估。
4. train 保留每张脸的全部视角文件，训练时每轮每张脸只采 1 个视角（在线增强）。
5. 结果只写清单 CSV，不移动 / 不复制 / 不删除任何图片。

用法
----
    python tools/make_split_v3.py

输出
----
    models/affectnet/splits/splits_v3_base.csv   一行一张脸：split,label,orig_class,source,base_id,n_files
    models/affectnet/splits/splits_v3_files.csv  一行一个图片文件：split,label,orig_class,source,base_id,relpath
    models/affectnet/splits/splits_v3_stats.csv  统计汇总
"""
from __future__ import annotations

import csv
import glob
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(ROOT, "models", "affectnet", "data")
OUT_DIR = os.path.join(ROOT, "models", "affectnet", "splits")  # 清单跟着模型走
CLASSES = ["angry", "happy", "sad", "surprised"]
SPLITS = ["train", "val", "test"]
SEED = 42

# 每类 val / test 的目标构成：200 张 AffectNet + 50 张原始脸
VAL_AFF, VAL_ORIG = 200, 50
TEST_AFF, TEST_ORIG = 200, 50

RE_VIEW = re.compile(r"^(.+)_(\d+)_v(\d+)\.jpg$", re.I)
RE_PLAIN = re.compile(r"^(\d+)\.jpg$", re.I)


def base_id_of(cls: str, filename: str) -> str | None:
    """angry_298_v03.jpg -> angry/298 ; 473.jpg -> angry/473"""
    m = RE_VIEW.match(filename)
    if m:
        return f"{cls}/{m.group(2)}"
    m = RE_PLAIN.match(filename)
    if m:
        return f"{cls}/{m.group(1)}"
    return None


def view_no_of(filename: str) -> int:
    m = RE_VIEW.match(filename)
    return int(m.group(3)) if m else -1


def load_labels_override():
    """首列列名被 Excel 写坏了（三重 BOM），所以不按列名读，直接按位置取。"""
    path = os.path.join(DATASET, "labels_override.csv")
    drops, relabels = set(), {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if len(row) < 5:
                continue
            _split, rel, _old, new_label, action = row[0], row[1], row[2], row[3], row[4]
            cls, fname = rel.split("/", 1)
            bid = base_id_of(cls, fname)
            if bid is None:
                continue
            action = action.strip().lower()
            if action == "drop":
                drops.add(bid)
            elif action == "relabel":
                relabels[bid] = new_label.strip()
    return drops, relabels


def main():
    # ---- 1. 扫描全部图片，按 base 聚合 ----
    groups = defaultdict(lambda: {"files": []})  # bid -> {"files": [(split, relpath, view)]}
    for split in SPLITS:
        for cls in CLASSES:
            for path in glob.glob(os.path.join(DATASET, split, cls, "*.jpg")):
                fname = os.path.basename(path)
                bid = base_id_of(cls, fname)
                if bid is None:
                    raise RuntimeError(f"无法解析文件名: {path}")
                rel = os.path.relpath(path, ROOT).replace("\\", "/")
                groups[bid]["files"].append((split, rel, view_no_of(fname)))

    drops, relabels = load_labels_override()

    # ---- 2. 建池：排除 drop 组，应用 relabel ----
    pools = defaultdict(list)  # (label, source) -> [bid]
    label_of, source_of = {}, {}
    for bid, g in groups.items():
        g["files"].sort(key=lambda t: (t[2] != 0, t[2]))  # v00 优先
        if bid in drops:
            continue
        orig_cls = bid.split("/")[0]
        num = int(bid.split("/")[1])
        label = relabels.get(bid, orig_cls)
        if label not in CLASSES:
            raise RuntimeError(f"relabel 目标类别非法: {bid} -> {label}")
        source = "affectnet" if num >= 9_000_000 else "original"
        label_of[bid], source_of[bid] = label, source
        pools[(label, source)].append(bid)

    # ---- 3. 按类分层抽样 ----
    rng = random.Random(SEED)
    assigned = {}  # bid -> split

    def take(label, source, n, split):
        avail = sorted(pools[(label, source)])
        rng.shuffle(avail)
        chosen = [b for b in avail if b not in assigned][:n]
        for b in chosen:
            assigned[b] = split
        return len(chosen)

    for cls in CLASSES:
        for split, n_aff, n_orig in (("val", VAL_AFF, VAL_ORIG), ("test", TEST_AFF, TEST_ORIG)):
            got_aff = take(cls, "affectnet", n_aff, split)
            got_orig = take(cls, "original", n_orig, split)
            short = (n_aff + n_orig) - (got_aff + got_orig)
            if short > 0:  # 某类来源不够时用另一来源补齐，保持每类 250
                if got_aff < n_aff:
                    take(cls, "original", short, split)
                else:
                    take(cls, "affectnet", short, split)

    for bid in groups:
        if bid in drops:
            continue
        assigned.setdefault(bid, "train")

    # ---- 4. 落盘 ----
    os.makedirs(OUT_DIR, exist_ok=True)
    base_rows, file_rows = [], []
    stats = defaultdict(lambda: [0, 0])  # (label, split, source) -> [n_bases, n_files]

    for bid in sorted(groups):
        if bid in drops:
            continue
        split = assigned[bid]
        label, source = label_of[bid], source_of[bid]
        files = groups[bid]["files"]
        # val/test 只取单视角（v00 优先），其余增强视角不参与评估
        used = files[:1] if split != "train" else files
        base_rows.append([split, label, bid.split("/")[0], source, bid, len(used)])
        for _old_split, rel, _v in used:
            file_rows.append([split, label, bid.split("/")[0], source, bid, rel])
        key = (label, split, source)
        stats[key][0] += 1
        stats[key][1] += len(used)

    def dump(name, header, rows):
        path = os.path.join(OUT_DIR, name)
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        return path

    p1 = dump("splits_v3_base.csv", ["split", "label", "orig_class", "source", "base_id", "n_files"], base_rows)
    p2 = dump("splits_v3_files.csv", ["split", "label", "orig_class", "source", "base_id", "relpath"], file_rows)
    stat_rows = [[lab, sp, src, v[0], v[1]]
                 for (lab, sp, src), v in sorted(stats.items())]
    p3 = dump("splits_v3_stats.csv", ["label", "split", "source", "n_bases", "n_files"], stat_rows)

    # ---- 5. 自检 ----
    per_split = defaultdict(set)
    for bid, sp in assigned.items():
        if bid not in drops:
            per_split[sp].add(bid)
    assert not (per_split["train"] & per_split["val"]), "train/val 有重叠脸"
    assert not (per_split["train"] & per_split["test"]), "train/test 有重叠脸"
    assert not (per_split["val"] & per_split["test"]), "val/test 有重叠脸"
    assert len(per_split["train"]) + len(per_split["val"]) + len(per_split["test"]) == len(label_of)

    print(f"drop 坏样本组: {len(drops)}    relabel: {len(relabels)}    可用脸: {len(label_of)}")
    print(f"\n{'class':<11}{'split':<7}{'bases':>7}{'files':>8}{'  (aff/orig)'}")
    for cls in CLASSES:
        for sp in SPLITS:
            na, fa = stats[(cls, sp, "affectnet")]
            no, fo = stats[(cls, sp, "original")]
            print(f"{cls:<11}{sp:<7}{na+no:>7}{fa+fo:>8}   {na}/{no}")
        print()
    total = {sp: len(per_split[sp]) for sp in SPLITS}
    print(f"合计(脸): train={total['train']}  val={total['val']}  test={total['test']}  总={sum(total.values())}")
    print(f"合计(文件): {len(file_rows)}")
    for p in (p1, p2, p3):
        print("written:", os.path.relpath(p, ROOT))


if __name__ == "__main__":
    main()
