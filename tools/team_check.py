"""小组自采数据集校验：数量 / 尺寸 / 损坏 / EXIF 方向 / 完全重复 / 近重复 / 类别平衡。

只依赖 PIL + numpy，任何 Python 都能跑（不需要飞桨）。

用法::

    python tools/team_check.py
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "models" / "team" / "data"
CLASSES = ("angry", "happy", "sad", "surprised")


def dhash(gray: np.ndarray) -> np.ndarray:
    small = np.asarray(Image.fromarray(gray).resize((9, 8), Image.BILINEAR))
    return (small[:, 1:] > small[:, :-1]).flatten()


def main() -> int:
    rows = []
    for cls in CLASSES:
        d = RAW / cls
        if not d.is_dir():
            print(f"[warn] 缺少类别目录 {d}")
            continue
        for path in sorted(d.iterdir()):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            row = {"cls": cls, "name": path.name, "path": path, "ok": True}
            try:
                with Image.open(path) as im:
                    im.load()
                    row["size"] = im.size
                    row["mode"] = im.mode
                    row["bytes"] = path.stat().st_size
                    row["md5"] = hashlib.md5(path.read_bytes()).hexdigest()
                    exif = im.getexif()
                    row["orient"] = exif.get(0x0112, 1)  # EXIF Orientation
                    row["hash"] = dhash(np.asarray(im.convert("L").resize((64, 64))))
            except Exception as exc:
                row["ok"] = False
                row["err"] = str(exc)[:60]
            rows.append(row)

    ok = [r for r in rows if r["ok"]]
    bad = [r for r in rows if not r["ok"]]

    print("=" * 68)
    print(f"文件总数 {len(rows)}，可读 {len(ok)}，损坏 {len(bad)}")
    for r in bad:
        print(f"  损坏: {r['cls']}/{r['name']}  {r['err']}")

    print("\n── 每类数量与平衡 ──")
    cnt = Counter(r["cls"] for r in ok)
    for cls in CLASSES:
        print(f"  {cls:<10} {cnt.get(cls, 0):4d} 张")
    if cnt:
        lo, hi = min(cnt.values()), max(cnt.values())
        print(f"  最多/最少 = {hi}/{lo} = {hi / max(1, lo):.2f} 倍"
              f"（>1.5 建议增强时按类补齐）")

    print("\n── 尺寸 / 模式 ──")
    ws = [r["size"][0] for r in ok]
    hs = [r["size"][1] for r in ok]
    print(f"  宽 {min(ws)}~{max(ws)}，高 {min(hs)}~{max(hs)}")
    print(f"  模式: {dict(Counter(r['mode'] for r in ok))}")
    big = [r for r in ok if r["size"][0] * r["size"][1] > 8_000_000]
    print(f"  超过 800 万像素的照片 {len(big)} 张（预处理时要先缩小，否则很慢）")

    print("\n── EXIF 方向（1 = 正常，其余需要 ImageOps.exif_transpose 摆正）──")
    print(f"  {dict(Counter(r['orient'] for r in ok))}")

    print("\n── 完全重复（md5 相同）──")
    by_md5 = defaultdict(list)
    for r in ok:
        by_md5[r["md5"]].append(r)
    dups = {k: v for k, v in by_md5.items() if len(v) > 1}
    print(f"  重复组 {len(dups)} 个，涉及 {sum(len(v) for v in dups.values())} 张")
    for v in list(dups.values())[:3]:
        print("   ", " / ".join(f"{r['cls']}/{r['name']}" for r in v))

    print("\n── 近重复（dHash 汉明距离 ≤ 10，疑似连拍）──")
    keys = [r for r in ok]
    parent = list(range(len(keys)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    near = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if int(np.count_nonzero(keys[i]["hash"] != keys[j]["hash"])) <= 10:
                near += 1
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    groups = len({find(i) for i in range(len(keys))})
    print(f"  近重复对 {near} 组；按近重复合并后共有 {groups} 个独立样本组")
    print("  （划分时要按「组」切，否则同一张脸同时进 train 和 test，精度会虚高）")

    print("\n── 文件名来源 ──")
    for cls in CLASSES:
        sub = [r for r in ok if r["cls"] == cls]
        numbered = sum(1 for r in sub if r["name"].split(".")[0].isdigit())
        print(f"  {cls:<10} 编号命名 {numbered:3d} 张 / 哈希命名 {len(sub) - numbered:3d} 张")

    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
