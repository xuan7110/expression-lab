"""模型构建：主干 + 分类头，参数量统计。

默认 resnet18：ImageNet 预训练、约 11M 参数，ONNX int8 量化后 ~11MB，
能在浏览器 WASM 后端跑起来（这是选它而不是更大主干的原因）。
"""

from __future__ import annotations

import paddle
import paddle.nn as nn

from .config import Config

# 主干名 → (构造函数, 分类头输入维度)
_BACKBONES = {
    "resnet18": (lambda pretrained, num_classes: paddle.vision.models.resnet18(
        pretrained=pretrained, num_classes=num_classes), 512),
    "resnet34": (lambda pretrained, num_classes: paddle.vision.models.resnet34(
        pretrained=pretrained, num_classes=num_classes), 512),
    "mobilenet_v3_large": (lambda pretrained, num_classes: paddle.vision.models.mobilenet_v3_large(
        pretrained=pretrained, num_classes=num_classes), 960),
}


def build_model(cfg: Config) -> nn.Layer:
    if cfg.arch not in _BACKBONES:
        raise ValueError(f"不支持的主干: {cfg.arch}，可选 {list(_BACKBONES)}")
    factory, feat_dim = _BACKBONES[cfg.arch]
    try:
        model = factory(cfg.pretrained, cfg.num_classes)
    except Exception as exc:          # 离线 / 权重下载失败时退回随机初始化，不让整条流水线挂掉
        print(f"[warn] 预训练权重加载失败（{exc}），改为随机初始化")
        model = factory(False, cfg.num_classes)

    # 换成 "Dropout + Linear" 头：原版 resnet.fc 只有一层 Linear，正则不足
    model.fc = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(feat_dim, cfg.num_classes))
    return model


def count_parameters(model: nn.Layer) -> dict:
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if not p.stop_gradient)
    return {"total": total, "trainable": trainable, "total_m": round(total / 1e6, 2)}


def summary(model: nn.Layer) -> str:
    info = count_parameters(model)
    return f"{type(model).__name__}: {info['total_m']}M 参数（可训练 {info['trainable'] / 1e6:.2f}M）"
