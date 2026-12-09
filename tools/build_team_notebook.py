"""生成小组自采数据集的训练 notebook：notebooks/team_train.ipynb。

流程和代码风格对齐 notebooks/人脸表情识别_训练.ipynb（自包含、14 节、能读懂全过程），
训练配置沿用小组模型那一套（ResNet-18 / 224px / batch 32 / 40 轮 / lr 3e-4 ...）。

和 tools/build_train_notebook.py 一样，用代码拼 JSON，避免手写 .ipynb 时转义出错。
改完 notebook 内容后重新跑一遍本脚本即可。

用法::

    python tools/build_team_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "team_train.ipynb"

CELLS = [
    (
        "md",
        """# 人脸表情识别 · 小组自采数据集（4 类：angry / happy / sad / surprised）

ResNet-18 分辨四种表情，输入 224×224 的人脸方形裁图。训练数据是**小组自己拍的照片**。

**数据**：`models/team/splits/team_files.csv`，一行一张图（split、label、来源、脸 ID、相对路径）。
图片按 `models/team/dataset/{train,val,test}/{类别}/` 存放：train 每类 250 张（165 张原图 + 离线增强副本），
val / test 只有原图。同一个近重复组（连拍、同一姿势）被刻意关在同一个 split 里，所以 val/test 的数字可信。

**怎么跑**：从上往下依次运行。第 1 个 cell 里 `SMOKE = True` 时只用每类 40 张、2 轮、96px，
先确认环境和数据没问题（1~2 分钟）；确认不报错后改回 `False` 正式训练（GPU 约 10 分钟）。

> 这份 notebook 放在 `notebooks/` 目录下也能跑：第 1 个 cell 会自动往上找一级定位项目根。""",
    ),
    (
        "md",
        """## 1. 导入与公共变量""",
    ),
    (
        "code",
        """import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import paddle
import paddle.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
import paddle.vision.transforms as T
from paddle.vision.models import resnet18

# 中文字体，不然图里的中文会变成方框
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------- 公共变量 ----------------
# notebook 在 notebooks/ 目录下打开，所以要往上找一级才是项目根
ROOT = Path.cwd()
if not (ROOT / "models" / "team" / "splits").exists():
    ROOT = ROOT.parent
SPLIT_CSV = ROOT / "models" / "team" / "splits" / "team_files.csv"

SMOKE = False               # ← 改成 True：每类 40 张、2 轮、96px，先确认整条流程能通
CLASSES = ["angry", "happy", "sad", "surprised"]
CLASS_CN = {"angry": "生气", "happy": "高兴", "sad": "悲伤", "surprised": "惊讶"}

IMG_SIZE = 96 if SMOKE else 224
BATCH_SIZE = 16 if SMOKE else 32
EPOCHS = 2 if SMOKE else 40
LR = 3e-4
LIMIT_PER_CLASS = 40 if SMOKE else 0           # SMOKE 时每个 split 每类只取这么多张
OUT_DIR = ROOT / ("models/team/notebook_smoke" if SMOKE else "models/team/notebook")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MEAN = [0.485, 0.456, 0.406]                   # ImageNet 统计量，与预训练权重匹配
STD = [0.229, 0.224, 0.225]

# 固定随机种子，保证可复现
paddle.seed(42)
np.random.seed(42)

# 有 GPU 就用 GPU
paddle.set_device("gpu" if paddle.device.cuda.device_count() > 0 else "cpu")
print("paddle:", paddle.__version__, "| 设备:", paddle.get_device())
print("项目根:", ROOT)
print("SMOKE:", SMOKE, "| 输入尺寸:", IMG_SIZE, "| 轮数:", EPOCHS)""",
    ),
    (
        "md",
        """## 2. 读数据清单

清单里一行是一张图，同一个 `base_id` 的多张图是同一张脸的增强副本（`view` 列：0 是原图，1、2… 是增强）。
所以「有多少张脸」要按 `base_id` 去重统计，否则会把 1000 张训练图当成 1000 个独立样本。""",
    ),
    (
        "code",
        """# 读清单，并把类别名转成 0~3 的编号
df = pd.read_csv(SPLIT_CSV)
df["label_id"] = df["label"].map({c: i for i, c in enumerate(CLASSES)})

print("图片数：")
print(df.groupby(["split", "label"]).size().unstack(fill_value=0))

print("\\n脸数（按 base_id 去重）：")
print(df.drop_duplicates(["split", "base_id"]).groupby(["split", "label"]).size().unstack(fill_value=0))

print("\\n原图 / 增强副本：")
print(df.assign(kind=np.where(df["view"] == 0, "原图", "增强")).groupby(["split", "kind"]).size().unstack(fill_value=0))

# 同一张脸绝不能同时出现在两个 split（清单生成时已保证，这里再校验一次）
face_split = df.groupby("base_id")["split"].nunique()
print("\\n跨 split 重复的脸数:", int((face_split > 1).sum()), "（必须是 0）")""",
    ),
    (
        "md",
        """## 3. 预处理

训练时做数据增强（随机裁剪、翻转、旋转、颜色抖动、随机遮挡），评估时只做缩放 + 归一化。

注意 `RandomErasing` 放在 `Normalize` **之后**、`value=0`：这样遮挡块是「平均肤色」的灰，
而不是归一化前的纯黑（纯黑归一化后是 -2.1，会变成很扎眼的异常值）。""",
    ),
    (
        "code",
        """# 训练：增强
train_transforms = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.78, 1.0)),   # 轻微缩放+裁剪，模拟人脸位置/尺度变化
    T.RandomHorizontalFlip(),                           # 左右翻转
    T.RandomRotation(12),                               # 小角度旋转
    T.ColorJitter(0.25, 0.25, 0.25, 0.05),              # 亮度/对比度/饱和度/色调
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
    T.RandomErasing(prob=0.25, scale=(0.02, 0.12), value=0.0),
])

# 评估：只缩放 + 归一化
eval_transforms = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])
print("预处理定义完成")""",
    ),
    (
        "md",
        """## 4. 数据读取器""",
    ),
    (
        "code",
        """class FaceDataset(paddle.io.Dataset):
    # 读取清单里的一个 split，返回 (图像, 标签)

    def __init__(self, rows, transform):
        # rows: 清单里属于这个 split 的行（DataFrame）；transform: 训练或评估的预处理
        self.paths = rows["relpath"].tolist()
        self.labels = rows["label_id"].tolist()
        self.transform = transform

    def __getitem__(self, index):
        # 用 PIL 打开：路径里带中文时 cv2.imread 会读不到
        img = Image.open(ROOT / self.paths[index])
        if img.mode != "RGB":              # 统一成三通道
            img = img.convert("RGB")
        img = self.transform(img)
        return np.asarray(img, dtype="float32"), np.int64(self.labels[index])

    def __len__(self):
        return len(self.paths)


def pick_rows(name):
    # 取某个 split 的行；SMOKE 模式下每个 split 每类只留前 N 张
    rows = df[df["split"] == name]
    if LIMIT_PER_CLASS:
        rows = rows.groupby("label_id").head(LIMIT_PER_CLASS)
    return rows.reset_index(drop=True)


train_rows, val_rows, test_rows = pick_rows("train"), pick_rows("val"), pick_rows("test")
train_dataset = FaceDataset(train_rows, train_transforms)
val_dataset = FaceDataset(val_rows, eval_transforms)
test_dataset = FaceDataset(test_rows, eval_transforms)
print("train / val / test 图片数:", len(train_dataset), len(val_dataset), len(test_dataset))""",
    ),
    (
        "md",
        """## 5. 加载数据（DataLoader）

每个 epoch 会把 train 的 **1000 张图片全部过一遍**（165 张原图 + 835 张增强副本），
所以一轮是 `ceil(1000 / batch_size)` 步。

想更快、更接近工程版的做法：按 `base_id` 分组，每轮每张脸只抽 4 个视角（`train.py` 就是这么做的，
一轮 660 张）。这里为了好读，保留「全部过一遍」。""",
    ),
    (
        "code",
        """# num_workers 保持 0：Windows 上 Paddle 的多进程 DataLoader 不可用，开了也会退回单进程
train_loader = paddle.io.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = paddle.io.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = paddle.io.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# 取一个 batch 看看形状对不对
for img_batch, label_batch in train_loader:
    print("图像 shape:", img_batch.shape)          # [B, 3, H, W]
    print("标签 shape:", label_batch.shape)        # [B]
    print("标签前 10 个:", label_batch.numpy()[:10])
    break""",
    ),
    (
        "md",
        """## 6. 模型

paddle 自带的 ResNet-18（ImageNet 预训练），把最后的全连接层换成 4 类。

预训练权重第一次会自动下载到 `~/.cache/paddle`；没网就改成 `pretrained=False`（准确率会低很多）。""",
    ),
    (
        "code",
        """model = resnet18(pretrained=True)                    # 先按 ImageNet 的 1000 类建
in_features = model.fc.weight.shape[0]               # 512
model.fc = nn.Sequential(                            # 换掉分类头
    nn.Dropout(0.45),
    nn.Linear(in_features, len(CLASSES)),
)

n_param = sum(p.numel() for p in model.parameters())
print("分类头:", model.fc)
print(f"参数量: {n_param/1e6:.2f}M（fp32 约 {n_param*4/1e6:.0f}MB）")""",
    ),
    (
        "md",
        """## 7. 损失函数、优化器、学习率

- `CrossEntropyLoss(label_smoothing=0.1)`：不让概率被推到 1.0，泛化更稳。
- 学习率先线性热身 5 轮（避免一上来把预训练权重冲坏），再余弦衰减到峰值的 1%。""",
    ),
    (
        "code",
        """loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

# 余弦衰减 + 线性热身
scheduler = paddle.optimizer.lr.CosineAnnealingDecay(learning_rate=LR, T_max=EPOCHS, eta_min=LR * 0.01)
scheduler = paddle.optimizer.lr.LinearWarmup(scheduler, warmup_steps=min(5, EPOCHS), start_lr=LR * 0.1, end_lr=LR)

optimizer = paddle.optimizer.AdamW(
    learning_rate=scheduler,
    parameters=model.parameters(),
    weight_decay=0.05,
)
print("优化器: AdamW | 峰值 lr:", LR, "| warmup 轮数:", min(5, EPOCHS))""",
    ),
    (
        "md",
        """## 8. 训练

每轮：训练一遍 → 在 val 上算 acc 和 macro-F1 → 记录 → F1 创新高就存一份权重。

macro-F1 是自己算的（没用 sklearn）：四类等权重，某一类完全没预测对时它会把总平均拉下来，
比单纯看 acc 更容易发现「偏科」。""",
    ),
    (
        "code",
        """def macro_f1(y_true, y_pred, n_class=4):
    # 四类各自的 F1 取平均
    f1_list = []
    for c in range(n_class):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1_list.append(2 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    return float(np.mean(f1_list))


# 画图用的记录
train_loss_list, train_acc_list = [], []
val_loss_list, val_acc_list, val_f1_list = [], [], []

best_f1, best_epoch = 0.0, 0
t_start = time.time()

for epoch in range(EPOCHS):
    # ---------------- 训练 ----------------
    model.train()
    total_loss, correct, total_samples = 0.0, 0, 0

    for img_batch, label_batch in train_loader:
        pred = model(img_batch)
        loss = loss_fn(pred, label_batch)

        loss.backward()
        optimizer.step()
        optimizer.clear_grad()

        # loss 是 batch 内的平均值，乘回样本数再累加
        total_loss += float(loss) * label_batch.shape[0]
        pred_cls = paddle.argmax(pred, axis=1)
        correct += int(paddle.sum(pred_cls == label_batch))
        total_samples += label_batch.shape[0]

    train_loss = total_loss / total_samples
    train_acc = correct / total_samples

    # ---------------- 验证 ----------------
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    val_preds, val_gts = [], []

    with paddle.no_grad():
        for img_batch, label_batch in val_loader:
            pred = model(img_batch)
            loss = loss_fn(pred, label_batch)

            val_loss += float(loss) * label_batch.shape[0]
            pred_cls = paddle.argmax(pred, axis=1)
            val_correct += int(paddle.sum(pred_cls == label_batch))
            val_total += label_batch.shape[0]
            val_preds.append(pred_cls.numpy())
            val_gts.append(label_batch.numpy())

    val_loss /= val_total
    val_acc = val_correct / val_total
    val_f1 = macro_f1(np.concatenate(val_gts), np.concatenate(val_preds), len(CLASSES))

    # ---------------- 记录 ----------------
    train_loss_list.append(train_loss)
    train_acc_list.append(train_acc)
    val_loss_list.append(val_loss)
    val_acc_list.append(val_acc)
    val_f1_list.append(val_f1)

    # val macro-F1 创新高就存权重
    if val_f1 > best_f1:
        best_f1, best_epoch = val_f1, epoch + 1
        paddle.save(model.state_dict(), str(OUT_DIR / "best.pdparams"))

    scheduler.step()        # 每轮结束更新学习率

    print(f"Epoch {epoch+1:2d}/{EPOCHS} | train loss {train_loss:.4f} acc {train_acc:.4f} "
          f"| val loss {val_loss:.4f} acc {val_acc:.4f} f1 {val_f1:.4f} "
          f"| lr {optimizer.get_lr():.2e} | {time.time()-t_start:.0f}s")

# 最后一轮也存一份，方便对比「最后」和「最好」
paddle.save(model.state_dict(), str(OUT_DIR / "last.pdparams"))
print(f"\\n训练完成：best val macro-F1 = {best_f1:.4f} @ epoch {best_epoch}，"
      f"用时 {(time.time()-t_start)/60:.1f} 分钟")""",
    ),
    (
        "md",
        """## 9. 画训练曲线""",
    ),
    (
        "code",
        """def draw_process(title, color, iters, data, label, ylabel=None):
    # 画一条训练曲线（标题、颜色、x 轴、y 轴、图例名）
    plt.title(title, fontsize=14)
    plt.xlabel("epoch")
    plt.ylabel(label if ylabel is None else ylabel)
    plt.plot(iters, data, color=color, marker="o", label=label)
    plt.legend()
    plt.grid(True, alpha=.3)


epoch_x = list(range(1, len(train_loss_list) + 1))

# 1) loss：训练 + 验证画在一起
plt.figure(figsize=(10, 4))
draw_process("Loss", "red", epoch_x, train_loss_list, "train_loss", ylabel="loss")
plt.plot(epoch_x, val_loss_list, color="orange", marker="o", label="val_loss")
plt.legend()
plt.show()

# 2) accuracy：训练 + 验证
plt.figure(figsize=(10, 4))
draw_process("Accuracy", "green", epoch_x, train_acc_list, "train_acc", ylabel="accuracy")
plt.plot(epoch_x, val_acc_list, color="teal", marker="o", label="val_acc")
plt.legend()
plt.show()

# 3) 验证集 macro-F1
plt.figure(figsize=(10, 4))
draw_process("Val Macro-F1", "purple", epoch_x, val_f1_list, "val_macro_f1")
plt.show()

gap = train_acc_list[-1] * 100 - val_acc_list[-1] * 100
print(f"最后一轮 train/val 的 acc 差距: {gap:.1f} 个百分点（越大越像在背训练集）")""",
    ),
    (
        "md",
        """## 10. 在 test 上评估""",
    ),
    (
        "code",
        """# 载入 val 上最好的一轮
model.set_state_dict(paddle.load(str(OUT_DIR / "best.pdparams")))
model.eval()

all_preds, all_gts, all_probs = [], [], []
test_loss, test_correct, test_total = 0.0, 0, 0

with paddle.no_grad():
    for img_batch, label_batch in test_loader:
        pred = model(img_batch)
        loss = loss_fn(pred, label_batch)

        test_loss += float(loss) * label_batch.shape[0]
        pred_cls = paddle.argmax(pred, axis=1)
        test_correct += int(paddle.sum(pred_cls == label_batch))
        test_total += label_batch.shape[0]

        all_preds.append(pred_cls.numpy())
        all_gts.append(label_batch.numpy())
        all_probs.append(paddle.nn.functional.softmax(pred, axis=1).numpy())

y_pred = np.concatenate(all_preds)
y_true = np.concatenate(all_gts)
probs = np.concatenate(all_probs)

test_acc = test_correct / test_total
test_f1 = macro_f1(y_true, y_pred, len(CLASSES))

# 95% 置信区间（bootstrap 重采样 1000 次）
rng = np.random.default_rng(0)
boot = [np.mean(y_pred[idx] == y_true[idx])
        for idx in (rng.integers(0, len(y_true), len(y_true)) for _ in range(1000))]
ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

# 置信度校准误差 ECE：按置信度分 10 桶，看「说的概率」与「实际准确率」差多少
conf = probs.max(axis=1)
ece = 0.0
for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
    mask = (conf > lo) & (conf <= hi)
    if mask.sum():
        ece += mask.mean() * abs(np.mean(y_pred[mask] == y_true[mask]) - conf[mask].mean())

print(f"test 准确率: {test_acc:.4f}（95%CI {ci_low:.4f} ~ {ci_high:.4f}）")
print(f"test macro-F1: {test_f1:.4f}")
print(f"test loss: {test_loss/test_total:.4f} | ECE: {ece:.4f}")
print("（test 只有 35 张，CI 会很宽，别把几个点的提升当结论）")""",
    ),
    (
        "md",
        """## 11. 混淆矩阵与每类指标""",
    ),
    (
        "code",
        """# 混淆矩阵：行是真实类别，列是预测类别
cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
for t, p in zip(y_true, y_pred):
    cm[t, p] += 1

fig, ax = plt.subplots(figsize=(5.6, 4.6))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(CLASSES)))
ax.set_xticklabels([f"{c}\\n{CLASS_CN[c]}" for c in CLASSES])
ax.set_yticks(range(len(CLASSES)))
ax.set_yticklabels([f"{c}\\n{CLASS_CN[c]}" for c in CLASSES])
ax.set_xlabel("预测")
ax.set_ylabel("真实")
ax.set_title(f"test 混淆矩阵（n={len(y_true)}）")
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.show()

# 每类的 precision / recall / F1
rows = []
for c in range(len(CLASSES)):
    tp = np.sum((y_pred == c) & (y_true == c))
    fp = np.sum((y_pred == c) & (y_true != c))
    fn = np.sum((y_pred != c) & (y_true == c))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    rows.append({"类别": CLASSES[c], "中文": CLASS_CN[CLASSES[c]], "precision": precision,
                 "recall": recall, "f1": f1, "support": int(np.sum(y_true == c))})

display(pd.DataFrame(rows).style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}))
print("F1 最低的那类就是下一步的瓶颈（通常是 angry 与 sad 互错）")""",
    ),
    (
        "md",
        """## 12. 保存结果""",
    ),
    (
        "code",
        """result = {
    "classes": CLASSES,
    "img_size": IMG_SIZE,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "lr": LR,
    "best_epoch": best_epoch,
    "best_val_f1": best_f1,
    "history": {
        "train_loss": train_loss_list, "train_acc": train_acc_list,
        "val_loss": val_loss_list, "val_acc": val_acc_list, "val_f1": val_f1_list,
    },
    "test": {
        "acc": test_acc, "macro_f1": test_f1, "ece": ece,
        "ci95": [float(ci_low), float(ci_high)], "confusion": cm.tolist(),
    },
}
with open(OUT_DIR / "result.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print("已保存：")
print("  权重:", OUT_DIR / "best.pdparams")
print("  结果:", OUT_DIR / "result.json")""",
    ),
    (
        "md",
        """## 13. 用训练好的模型检测单张图片

改下面 cell 里的 `PREDICT_IMAGE` 就能换图片（相对路径从项目根开始，也可以写绝对路径）。
这个 cell 是自包含的：只要 `models/team/notebook/best.pdparams` 存在，新开内核单独运行它也能出结果。

喂进去的图应该是**已经裁好的一张脸**（像 `models/team/dataset/` 里的 256×256 裁图）。
直接给一张生活照，背景占比和脸的大小都不对，分数会明显变低——那种情况要先做人脸检测 + 方形裁剪
（网页版用的是 MediaPipe，训练这边用的是 `tools/team_prepare.py` 里的居中裁剪）。""",
    ),
    (
        "code",
        """# ✏️ 改这里：要检测的图片（相对路径按项目根算，也可以写绝对路径）
PREDICT_IMAGE = "models/team/dataset/test/happy/120560e4da7e889064d323aee704ce5f.jpg"

# ---------------- 下面不用改 ----------------
# 这一段自己把需要的变量和库都准备好：新开内核、只跑这一个 cell 也能出结果
import numpy as np
import paddle
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from paddle import nn
from paddle.vision.models import resnet18

# notebook 在 notebooks/ 目录下打开时往上找一级；万一找不到就退回写死的路径
ROOT = Path.cwd()
if not (ROOT / "models" / "team" / "splits").exists():
    ROOT = ROOT.parent
if not (ROOT / "models" / "team" / "splits").exists():
    ROOT = Path(r"D:\\deep-learning\\综合项目")
# SMOKE 模式训练的权重存在 models/team/notebook_smoke，正式训练存 models/team/notebook
OUT_DIR = ROOT / ("models/team/notebook_smoke" if globals().get("SMOKE", False) else "models/team/notebook")
IMG_SIZE = 224
CLASSES = ["angry", "happy", "sad", "surprised"]
CLASS_CN = {"angry": "生气", "happy": "高兴", "sad": "悲伤", "surprised": "惊讶"}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
paddle.set_device("gpu" if paddle.device.cuda.device_count() > 0 else "cpu")


def load_image(img_path):
    # 和评估时完全一样的预处理：打开 → 缩放 → CHW → 归一化
    img = Image.open(img_path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    img = np.array(img, dtype="float32").transpose((2, 0, 1)) / 255.0
    # dtype 必须显式写 float32：np.array(MEAN) 本身是 float64，减法会把整张图算成 float64，模型直接报 dtype 错
    img = (img - np.array(MEAN, dtype="float32")[:, None, None]) / np.array(STD, dtype="float32")[:, None, None]
    return img


# 图片路径：相对路径按项目根解析，绝对路径直接用
img_path = Path(PREDICT_IMAGE)
if not img_path.is_absolute():
    img_path = ROOT / img_path
if not img_path.exists():
    raise FileNotFoundError(f"找不到图片：{img_path}")

# 单独建一个模型并载入权重，这样这个 cell 不依赖前面的训练代码
predict_model = resnet18(pretrained=False)
predict_model.fc = nn.Sequential(nn.Dropout(0.45), nn.Linear(predict_model.fc.weight.shape[0], len(CLASSES)))
predict_model.set_state_dict(paddle.load(str(OUT_DIR / "best.pdparams")))
predict_model.eval()

x = load_image(img_path)[np.newaxis, :, :, :]        # (1, 3, H, W)
with paddle.no_grad():
    logits = predict_model(paddle.to_tensor(x)).numpy()[0]

# softmax 转概率（自己算，不依赖 scipy）
probs_one = np.exp(logits - logits.max())
probs_one = probs_one / probs_one.sum()
order = probs_one.argsort()[::-1]
top = int(order[0])
low_conf = probs_one[top] < 0.45                      # 置信度太低就当「不确定」

print(f"图片: {img_path}")
print(f"预测: {CLASSES[top]}（{CLASS_CN[CLASSES[top]]}）  p={probs_one[top]:.3f}"
      + ("   ← 置信度低，判为「不确定」" if low_conf else ""))
for i in order:
    print(f"    {CLASSES[int(i)]:<10}{CLASS_CN[CLASSES[int(i)]]:<4}{probs_one[int(i)]:6.3f}")

# 左边原图，右边概率条
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
axes[0].imshow(Image.open(img_path).convert("RGB"))
axes[0].axis("off")
axes[0].set_title(f"{CLASSES[top]} ({CLASS_CN[CLASSES[top]]})  {probs_one[top]:.1%}",
                  fontsize=11, color="#c53030" if low_conf else "#2f855a")

names = [f"{CLASSES[int(i)]} {CLASS_CN[CLASSES[int(i)]]}" for i in order]
values = probs_one[order]
axes[1].barh(names[::-1], values[::-1], color=["#cbd5e0"] * (len(order) - 1) + ["#3182ce"])
axes[1].set_xlim(0, 1)
axes[1].set_xlabel("概率")
axes[1].set_title("4 类概率")
axes[1].grid(axis="x", alpha=.3)
for yi, v in enumerate(values[::-1]):
    axes[1].text(min(v + 0.02, 0.92), yi, f"{v:.2f}", va="center", fontsize=9)
plt.tight_layout()
plt.show()""",
    ),
    (
        "md",
        """## 14. 训练完的检查清单

1. **过拟合差距**：`train_acc − val_acc` 超过 10 个点就是在背训练集——先加强增强，再考虑换更小的模型。
2. **val 与 test 的差**：超过 5 个点说明划分或数据分布有问题，先查数据再调模型。
3. **每类 F1**：最低的那类是瓶颈（通常是 angry 与 sad 互错，这两种表情本来就容易混）。
4. **ECE > 0.08**：概率过度自信，网页上不要直接显示「92%」，要先做温度标定。
5. **置信区间**：test 只有 35 张，CI 会很宽，别把几个点的提升当结论。

### 读这份结果时必须知道的三件事

1. **1000 张训练图不是 1000 个独立样本**。它们来自 165 张原图的增强副本，独立人脸只有 165 个。
2. **精度会偏高**。划分按「近重复组」切，同一组不跨 split，但**同一个人可能同时出现在 train 和 test**
   （4 个人的照片没有按人划分）。真正的泛化能力要靠「不参与训练的人」来测。
3. **只有 4 类、没有「中性」**。表情不到位时模型会硬判成其中一种，置信度却可能很高。

### 和 `train.py`（工程版）的差别

这份 notebook 是「能读懂全过程」的版本，和 `train.py` 有几处刻意的差别：
每轮遍历全部 1000 张图（工程版按脸采样 660 张）、没有 EMA 权重滑动平均、没有梯度裁剪和早停。
所以这里的数字会和 `models/team/metrics.json` 里的不完全一样，属于正常差异，不是 bug。""",
    ),
]


def build() -> None:
    cells = []
    for kind, source in CELLS:
        lines = source.strip("\n").split("\n")
        src = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
        if kind == "md":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": src})
        else:
            cells.append(
                {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}
            )
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3 (DL_GPU)", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已生成 {OUT}（{len(cells)} 个单元格）")


if __name__ == "__main__":
    build()
