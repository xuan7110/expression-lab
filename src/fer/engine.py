"""训练引擎：EMA、单轮训练、评估、带断点续训的训练主循环。

和 notebook 里那版的主要区别
----------------------------
* 学习率用手写 warmup+cosine 函数（按全局 step 计算），断点续训时不会跑偏；
* 每轮落盘 ``last.pdparams`` + ``state.json``，训练中断后 ``resume=True`` 能接着跑；
* 日志同时写 stdout 和 ``logs/train.log``，长时间训练可以在外面 tail；
* 早停、best 权重、history 都是一等公民，不再只存在于 notebook 的内存里；
* loss 出现 NaN/Inf 立刻中止并报错，不让它悄悄跑完 40 轮；
* 每轮指标额外写一份 ``logs/metrics.csv``，方便拿 Excel / pandas 跨实验对比。
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict

import numpy as np
import paddle
import paddle.nn as nn

from .config import Config
from .metrics import top1_metrics
from .model import count_parameters


# ── EMA ──────────────────────────────────────────────────────
class EMA:
    """权重指数滑动平均。后期 EMA 通常比 raw 稳 0.5~1 个点，代价是每步一次全参数拷贝。"""

    def __init__(self, model: nn.Layer, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.clone() for k, v in model.state_dict().items()}

    @paddle.no_grad()
    def update(self, model: nn.Layer) -> None:
        for k, v in model.state_dict().items():
            if paddle.is_floating_point(v):
                self.shadow[k] = self.shadow[k] * self.decay + v * (1.0 - self.decay)
            else:
                self.shadow[k] = v.clone()

    def state_dict(self) -> Dict[str, paddle.Tensor]:
        return self.shadow


# ── 学习率 ────────────────────────────────────────────────────
def lr_at(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float = 0.01) -> float:
    """线性 warmup + 余弦退火，输入全局 step，输出该 step 的 lr。"""
    min_lr = base_lr * min_ratio
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (0.1 + 0.9 * step / warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


# ── 评估 ──────────────────────────────────────────────────────
@paddle.no_grad()
def evaluate(model: nn.Layer, loader, crit: nn.Layer, tta: bool = False) -> Dict[str, object]:
    """评估并返回指标。tta=True 时原图与水平翻转的概率取平均。"""
    model.eval()
    ys, ps, idxs, loss_sum = [], [], [], 0.0
    for x, y, idx in loader:
        logits = model(x)
        prob = nn.functional.softmax(logits, axis=1)
        if tta:
            prob = (prob + nn.functional.softmax(model(paddle.flip(x, axis=[3])), axis=1)) / 2.0
        ps.append(prob.numpy())
        ys.append(y.numpy())
        idxs.append(idx.numpy())
        loss_sum += float(crit(logits, y)) * int(y.shape[0])
    model.train()
    out = top1_metrics(np.concatenate(ys), np.concatenate(ps))
    out["loss"] = loss_sum / max(1, len(np.concatenate(ys)))
    out["index"] = np.concatenate(idxs)
    return out


def select_score(metrics: Dict[str, object], metric: str) -> float:
    if metric == "loss":
        return -float(metrics["loss"])
    if metric == "acc":
        return float(metrics["acc"])
    return float(metrics["macro_f1"])


# ── 训练 ──────────────────────────────────────────────────────
def train_one_epoch(model, loader, crit, opti, ema: EMA, cfg: Config, step0: int, total_steps: int):
    model.train()
    loss_sum, correct, seen, step = 0.0, 0, 0, step0
    warmup_steps = cfg.warmup_epochs * max(1, len(loader))
    for x, y, _ in loader:
        opti.set_lr(lr_at(step, total_steps, warmup_steps, cfg.lr))
        logits = model(x)
        loss = crit(logits, y)
        loss.backward()
        opti.step()          # 梯度裁剪由优化器的 grad_clip 完成
        opti.clear_grad()
        ema.update(model)
        value = float(loss)
        if not math.isfinite(value):
            raise RuntimeError(
                f"第 {step} 步 loss = {value}（NaN/Inf），训练中止。检查学习率、数据归一化、是否除以 0"
            )
        loss_sum += value * int(y.shape[0])
        correct += int((logits.argmax(1) == y).sum())
        seen += int(y.shape[0])
        step += 1
    return loss_sum / max(1, seen), correct / max(1, seen), step


def fit(cfg: Config, model, loaders, sampler, resume: bool = True, on_epoch=None) -> Dict[str, object]:
    """完整训练流程，返回 {history, best_epoch, best_score, test?}。

    ``on_epoch(history)``：每轮结束回调一次（notebook 里用来实时刷新曲线）。
    """
    train_loader, val_loader = loaders["train"], loaders["val"]
    out = cfg.out_path
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    state_path = out / "checkpoints" / "state.json"
    log_path = out / "logs" / "train.log"

    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    grad_clip = paddle.nn.ClipGradByGlobalNorm(cfg.grad_clip) if cfg.grad_clip and cfg.grad_clip > 0 else None
    opti = paddle.optimizer.AdamW(
        learning_rate=cfg.lr, parameters=model.parameters(), weight_decay=cfg.weight_decay, grad_clip=grad_clip
    )
    ema = EMA(model, cfg.ema_decay)
    steps_per_epoch = len(train_loader)
    total_steps = cfg.epochs * steps_per_epoch
    csv_path = out / "logs" / "metrics.csv"
    csv_header = not (csv_path.exists() and csv_path.stat().st_size > 0)

    history, best_score, best_epoch, bad, start_epoch, step = [], -1e9, -1, 0, 1, 0
    if resume and state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("fingerprint") == cfg.fingerprint() and (out / "checkpoints" / "last.pdparams").exists():
                model.set_state_dict(paddle.load(str(out / "checkpoints" / "last.pdparams")))
                if (out / "checkpoints" / "opt.pdparams").exists():
                    opti.set_state_dict(paddle.load(str(out / "checkpoints" / "opt.pdparams")))
                if (out / "checkpoints" / "ema.pdparams").exists():
                    ema.shadow = paddle.load(str(out / "checkpoints" / "ema.pdparams"))
                history = state["history"]
                best_score, best_epoch = state["best_score"], state["best_epoch"]
                bad, start_epoch, step = state["bad"], state["epoch"] + 1, state["step"]
                print(f"[resume] 从第 {start_epoch} 轮继续（已完成 {len(history)} 轮，best={best_score:.4f}）")
            else:
                print("[resume] 指纹不一致或权重缺失，从头训练")
        except Exception as exc:          # 状态文件坏了就重训，不要让训练卡在启动阶段
            print(f"[resume] 读取断点失败（{exc}），从头训练")

    info = count_parameters(model)
    print(f"每轮 {steps_per_epoch} 步 × {cfg.epochs} 轮 = {total_steps} 步 | 参数 {info['total_m']}M")
    t0 = time.time()

    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n===== run {time.strftime('%Y-%m-%d %H:%M:%S')} fp={cfg.fingerprint()} =====\n")

    for epoch in range(start_epoch, cfg.epochs + 1):
        sampler.set_epoch(epoch)
        t_ep = time.time()
        train_loss, train_acc, step = train_one_epoch(model, train_loader, crit, opti, ema, cfg, step, total_steps)
        raw_m = evaluate(model, val_loader, crit)
        raw_state = {k: v.clone() for k, v in model.state_dict().items()}
        model.set_state_dict(ema.state_dict())
        ema_m = evaluate(model, val_loader, crit)
        model.set_state_dict(raw_state)

        cand_m, cand = (ema_m, "ema") if select_score(ema_m, cfg.select_metric) > select_score(raw_m, cfg.select_metric) else (raw_m, "raw")
        score = select_score(cand_m, cfg.select_metric)
        history.append(
            {
                "epoch": epoch,
                "lr": float(opti.get_lr()),
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_raw": {k: raw_m[k] for k in ("acc", "macro_f1", "loss", "ece")},
                "val_ema": {k: ema_m[k] for k in ("acc", "macro_f1", "loss", "ece")},
                "chosen": cand,
                "seconds": round(time.time() - t_ep, 1),
            }
        )
        line = (
            f"epoch {epoch:02d}/{cfg.epochs} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
            f"val {raw_m['acc']:.4f}/{raw_m['macro_f1']:.4f} | ema {ema_m['acc']:.4f}/{ema_m['macro_f1']:.4f} | "
            f"best {cfg.select_metric}={score:.4f} ({cand}) | {history[-1]['seconds']}s"
        )
        print(line)
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(line + "\n")
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if csv_header:
                w.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1",
                            "ema_loss", "ema_acc", "ema_macro_f1", "val_ece", "chosen", "seconds"])
                csv_header = False
            w.writerow([epoch, f"{history[-1]['lr']:.6g}", f"{train_loss:.4f}", f"{train_acc:.4f}",
                        f"{raw_m['loss']:.4f}", f"{raw_m['acc']:.4f}", f"{raw_m['macro_f1']:.4f}",
                        f"{ema_m['loss']:.4f}", f"{ema_m['acc']:.4f}", f"{ema_m['macro_f1']:.4f}",
                        f"{raw_m['ece']:.4f}", cand, history[-1]["seconds"]])

        improved = score > best_score
        if improved:
            best_score, best_epoch, bad = score, epoch, 0
            paddle.save({k: v.clone() for k, v in (ema.state_dict() if cand == "ema" else model.state_dict()).items()},
                        str(out / "checkpoints" / "best.pdparams"))
        else:
            bad += 1

        paddle.save(model.state_dict(), str(out / "checkpoints" / "last.pdparams"))
        paddle.save(opti.state_dict(), str(out / "checkpoints" / "opt.pdparams"))
        paddle.save(ema.state_dict(), str(out / "checkpoints" / "ema.pdparams"))
        state_path.write_text(
            json.dumps(
                {
                    "fingerprint": cfg.fingerprint(),
                    "epoch": epoch,
                    "step": step,
                    "history": history,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "bad": bad,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (out / "history.json").write_text(
            json.dumps({"config": cfg.to_dict(), "history": history, "best_epoch": best_epoch,
                        "best_score": best_score}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if on_epoch is not None:      # notebook 里用来实时重画曲线
            on_epoch(history)

        if bad >= cfg.patience:
            print(f"早停：连续 {cfg.patience} 轮没有提升（best 在第 {best_epoch} 轮）")
            break

    print(f"训练结束：best {cfg.select_metric}={best_score:.4f} @ epoch {best_epoch}，用时 {(time.time() - t0) / 60:.1f} 分钟")
    return {"history": history, "best_epoch": best_epoch, "best_score": best_score}


def load_best(cfg: Config, model) -> None:
    path = cfg.out_path / "checkpoints" / "best.pdparams"
    if not path.exists():
        raise FileNotFoundError(f"没有 best 权重：{path}，先训练")
    model.set_state_dict(paddle.load(str(path)))
    model.eval()  # 推理前必须切评估模式：否则 dropout(0.45) 还开着，概率会乱七八糟
