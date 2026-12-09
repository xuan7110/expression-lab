"""人脸表情识别 · 训练配置。

一个 dataclass 装下所有超参，支持 YAML / JSON 存读、命令行覆盖，以及用于断点续训的一致性指纹。

推荐用法：把超参写进 ``configs/*.yaml``，代码里只读配置、不写死数字::

    cfg = Config.from_yaml("configs/team.yaml")
    cfg = Config.from_yaml("configs/team.yaml", lr=1e-4, epochs=60)   # 临时覆盖
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Tuple


@dataclass
class Config:
    # ── 数据 ──────────────────────────────────────────────────
    root: str = "."
    manifest: str = "models/affectnet/splits/splits_v3_files.csv"
    classes: Tuple[str, ...] = ("angry", "happy", "sad", "surprised")
    img_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    views_per_face: int = 1          # 每轮每张脸抽几个视角

    # ── 数据增强 ──────────────────────────────────────────────
    rrc_scale_min: float = 0.78      # RandomResizedCrop 面积下限
    rotation: int = 12
    jitter: Tuple[float, ...] = (0.25, 0.25, 0.25, 0.05)
    erasing_prob: float = 0.25

    # ── 模型 ──────────────────────────────────────────────────
    arch: str = "resnet18"
    dropout: float = 0.45
    pretrained: bool = True

    # ── 优化 ──────────────────────────────────────────────────
    epochs: int = 30
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    select_metric: str = "macro_f1"  # loss | acc | macro_f1
    patience: int = 10
    seed: int = 42

    # ── 输出 ──────────────────────────────────────────────────
    out_dir: str = "models/affectnet"

    # ── 派生 ──────────────────────────────────────────────────
    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def root_path(self) -> Path:
        return Path(self.root).resolve()

    @property
    def manifest_path(self) -> Path:
        return self.root_path / self.manifest

    @property
    def out_path(self) -> Path:
        return self.root_path / self.out_dir

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    # ── YAML ─────────────────────────────────────────────────
    @classmethod
    def from_yaml(cls, path: str | Path, **overrides: Any) -> "Config":
        """读 YAML 配置；``overrides`` 用来接命令行 / notebook 的临时覆盖。

        写错的字段名会直接报错，而不是被悄悄忽略 —— 配置写错是最难查的一类 bug。
        """
        import yaml

        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"{path} 里有不认识的字段: {sorted(unknown)}")
        raw.update(overrides)
        for key in ("classes", "jitter"):  # YAML 里是列表，dataclass 里是元组
            if key in raw and isinstance(raw[key], list):
                raw[key] = tuple(raw[key])
        return cls(**raw)

    def to_yaml(self, path: str | Path) -> Path:
        import yaml

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.to_dict().items()}
        path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return path

    def describe(self) -> str:
        """把配置排成一张对齐的表，notebook / 日志里一眼能看清每个超参。"""
        rows = [(f.name, str(getattr(self, f.name))) for f in fields(self)]
        width = max(len(n) for n, _ in rows)
        return "\n".join(f"  {n:<{width}}  {v}" for n, v in rows)

    def fingerprint(self) -> str:
        """决定「这份 history / 权重能不能续训」的指纹。

        只包含会改变训练结果的部分：换 epoch 数、换输出目录不算换实验。
        """
        payload = self.to_dict()
        for k in ("epochs", "out_dir", "num_workers", "patience"):
            payload.pop(k, None)
        payload["classes"] = list(payload["classes"])
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]
