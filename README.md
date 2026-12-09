# 人脸表情识别（4 类）· 课程综合实践

摄像头前的四种表情分类：`angry / happy / sad / surprised`（不含 neutral）。ResNet-18，224×224，纯前端部署。

**现在的状态**

| | |
|---|---|
| 数据 | 已按「脸」重新切分：train 7,999 脸 / val 1,000 / test 1,000（`models/affectnet/splits/`，seed=42，可复跑） |
| 模型 | 已在新划分上训练完成：test acc **0.8670**（95%CI 0.847~0.886）、macro-F1 **0.8666**、ECE 0.0266 |
| 代码 | 两条训练入口：`notebooks/人脸表情识别_训练.ipynb`（自包含，照着能读懂全过程）/ `train.py`+`src/fer/`（同一套逻辑的工程版）；`export_onnx.py` 负责导出 |
| 前端 | 已跑通：`web/` 上传照片 → MediaPipe 检脸 → 20% margin 裁方形 → 浏览器内 int8 推理 → 概率条，单张 45 ms（纯 WASM 单线程） |
| 下一步 | P2 自采验证集做失败分析 / P3 模型卡与录屏 |

## 目录结构

```
综合项目/
├── train.py                 # 训练 CLI（长跑/后台/断点续训），依赖 src/fer/
├── export_onnx.py           # 导出 ONNX + 校验数值一致 + 写前端元信息
├── src/fer/                 # config / data / model / metrics / engine / viz（两个模型共用）
├── tests/test_pipeline.py   # 自检：清单口径 / 预处理 / 采样器 / 批次混类 / 指标
├── tools/
│   ├── make_split_v3.py     # 生成划分清单
│   ├── make_figures.py      # 生成报告用图（不训练）
│   ├── build_train_notebook.py  # 按模板重建训练 notebook
│   ├── pack_web.py          # 打包成可发给别人的一键包（生成 dist/ 与 releases/）
│   ├── serve_web.py / serve_web.js  # 本地静态服务器（起 demo 用）
│   └── check_web.js         # 无头浏览器自检：跑 4 张样例，读回结果表
├── models/                  # 每个模型一个文件夹
│   ├── affectnet/           # 现有模型（AffectNet + 自建）
│   │   ├── data/            # 原始数据 train/val/test + 3 个数据清单（不入库）
│   │   ├── splits/          # 划分清单（唯一数据事实来源，必须入库）
│   │   ├── checkpoints/     # best / ema / last / opt .pdparams + state.json（不入库）
│   │   ├── logs/            # 训练日志
│   │   └── metrics.json history.json *.png   # 那次训练的指标与图
│   └── team/                # 小组自采数据集的模型（骨架，拍照后往里放）
│       ├── data/{angry,happy,sad,surprised}/ # 自采照片
│       └── splits/ checkpoints/ logs/
├── web/                     # 前端：首页照片墙 + 上传/拍照识别 + 结果页
│   ├── model/affectnet/     # fer.onnx / fer_int8.onnx / fer_meta.json / fer_eval.json（不入库）
│   ├── model/team/          # 第二个模型的 onnx + meta（训好后放这里）
│   ├── src/                 # app / field（Three.js 照片墙）/ classifier / detector
│   ├── vendor/              # onnxruntime-web、MediaPipe、three.js 运行时（本地化，不依赖 CDN）
│   ├── samples/             # 自检用的 4 张图 + faces/（首页照片墙用的 48 张脸）
│   └── icons/               # favicon 与顶栏 logo
├── docs/                    # 设计/测试文档：前端实现说明.md、figures/（报告用图 01~06）
├── notebooks/               # 人脸表情识别_训练.ipynb（自包含的训练 notebook）
└── assets/                  # poster.png（图标原图）
```

## 快速开始

```bash
pip install -r requirements.txt     # 有 CUDA 时装 paddlepaddle-gpu

python tests/test_pipeline.py       # 1) 自检，5 项应全过
python tools/make_figures.py        # 2) 报告图（不训练，秒级）

# 3) 训练：打开 notebooks/人脸表情识别_训练.ipynb，先 SMOKE=True 跑通（每类 40 张 / 2 轮 / 96px，1~2 分钟）
#    确认不报错后改成 SMOKE=False 正式训（30 轮，GPU 约 20 分钟，权重写到 models/affectnet/notebook/）
#    或纯 CLI：python train.py --epochs 30 --batch-size 32   （产物写到 models/affectnet/）

python export_onnx.py --device gpu      # 4) 导出 fp32 + int8 + 校验 + test 集评估到 web/model/affectnet/（默认 static 量化）
```

中断后重跑同一条命令即续训（按配置指纹判断是否同一实验）。

```bash
# 本地起 demo（端口 8140）
python tools/serve_web.py 8140        # 或 node tools/serve_web.js 8140
```

## 打包发给别人（重要）

**不能直接双击 `index.html`**：页面用 ES module，浏览器在 `file://` 下会拦掉模块加载和模型 fetch，结果就是白屏或 `CORS`/`Failed to fetch`。必须经由本地 http 服务。

一键包用 `python tools/pack_web.py` 现场生成（约 15 MB zip，解压约 40 MB），产物在 `releases/`（不入库）

```
人脸表情识别_网页版/
├── 启动网页.bat        ← 双击这个：自动找 Python/Node，起服务并打开浏览器
├── 使用说明.txt        ← 给不懂技术的同学看
├── tools/serve_web.py  ← Python 版服务器（只用标准库，无需 pip install）
├── tools/serve_web.js  ← Node 版服务器（等价）
└── web/                ← 页面 + 模型(int8 10.8MB) + 运行时(29MB) + 4 张样例
```

对方只需要装 Python 3 **或** Node.js 其中一样。重新打包：

```bash
python tools/pack_web.py        # 生成 dist/ 与 releases/*.zip（这两个目录不入库）
```

两个容易踩的点（都已处理）：`.bat` 必须是 **CRLF** 换行（LF 会导致 `if (...)` 块解析失败，双击闪退）；包内只放 int8 模型（fp32 的 42 MB 只在本机换 WebGPU 时才需要）。

## 数据口径（改代码时不要破坏）

| split | 脸数 | 图片数 | 每类 | 来源 |
|---|---|---|---|---|
| train | 7,999 | 13,418 | 2037 / 2017 / 1995 / 1950 | AffectNet 6001 + 原始自建 1998 |
| val | 1,000 | 1,000 | 250 | 每类 AffectNet 200 + 原始 50 |
| test | 1,000 | 1,000 | 250 | 同上 |

1. **按「脸」切分**，不按图片：同一张脸的 5~6 个近重复视角整体进同一个 split。8754 张脸只有 1 视角，但 806 张有 5 个、439 张有 6 个——这 1245 张脸占 43% 的图片。
2. **val/test 单视角、无增强**；train 保留全部视角，由 `GroupedEpochSampler` 每轮每脸抽 1 个。
3. **清单驱动**：`models/affectnet/splits/splits_v3_files.csv` 决定一切，代码不扫目录、不自己切分；`labels_override.csv` 的 401 条 drop + 10 条 relabel 已固化进清单。

## 结果（models/affectnet）

RTX 5060 Laptop 8GB，30 轮 × 250 步，19.8 分钟，best = epoch 28。

| 指标 | val | test |
|---|---|---|
| acc | 0.8360 | **0.8670**（95%CI 0.8470~0.8860） |
| macro-F1 | 0.8353 | **0.8666** |
| ECE | — | 0.0266 |

- 分域：AffectNet 0.8675（n=800）/ 原始自建 0.8650（n=200），两个域持平，没有「只在 AffectNet 上好」。
- 每类 F1：happy 0.962 / surprised 0.882 / angry 0.829 / sad 0.794。混淆集中在 **angry↔sad 互错 12%**。
- 图：`models/affectnet/{curves,confusion_test,per_class_test,reliability,samples_test}.png`；明细 `models/affectnet/metrics.json`。

**notebook 版**（`models/affectnet/notebook/`，同一份数据、同样 30 轮）：历史结果 test acc 0.8330（CI 0.812~0.855）/ macro-F1 0.8333 / ECE 0.0460，35 分钟；权重已清理，需要时重跑 notebook。
比工程版低 3 个点的原因是两处刻意简化：每轮遍历全部 13,418 张图（工程版按脸采样 7,999 张），且没有 EMA 权重平均。
两个入口的数字不要混着报，写报告用 `train.py` 那组（0.8670）；notebook 用来讲清训练过程。

**评估口径**：任何报出来的数必须同时给 acc、macro-F1、每类 P/R/F1、ECE、bootstrap 95%CI、分域指标。1000 张 test 的 CI 约 ±2 个点——「涨 1 个点」不报区间就没有意义。

## 踩过的坑（别再踩）

- **`BatchSampler` 位置参数**：`paddle.io.BatchSampler` 第一个参数是 `dataset` 不是 `sampler`。写成 `BatchSampler(sampler, ...)` 时自定义采样器被当成数据集包进 `SequenceSampler`，顺序退化成按清单（= 按类别）取样，每个 batch 全是同一类，训练塌成「全预测一个类」（val 恒 0.25，且不报错）。必须写 `BatchSampler(sampler=sampler, ...)`；`test_loader_batches_mixed` 守着这条。
- **Windows 上 `num_workers > 0` 无效**：Paddle 多进程 DataLoader 不支持 Windows，会警告并退回单进程（所以 40 秒/轮）。Linux 上再调。
- **预训练权重缓存**：沙箱下 `C:\Users\<user>\.cache` 可能不可写，设 `$env:USERPROFILE=<项目>\.pcache` 让 Paddle 落到项目内。
- **推理假设「已裁好的正脸」**：训练数据是方形人脸裁图，摄像头画面必须先检测 + 20% margin 裁方形，否则分布不匹配——这是前端最容易翻车的地方。
- **paddle2onnx 只认 1.3.1**：2.1.0 的 C++ 扩展与 paddle 3.3.1 ABI 不兼容（`ImportError: DLL load failed ... paddle2onnx_cpp2py_export`）。装到项目内 `python -m pip install --target .pcache/p2o131 paddle2onnx==1.3.1`，`export_onnx.py` 会自动回退到这个目录。
- **导出的 ONNX 里权重是 Constant 不是 initializer**：1.3.1 导出的 resnet18 有 106 个 Constant、0 个 initializer，而 ORT 量化器只认 initializer → 量化会「成功但体积不变」。必须先折叠（`fold_constants()`，默认开启）。
- **opset 11 不能 per-channel 量化**：`DequantizeLinear` 的 `axis` 属性是 opset 13 才有的，per-channel 的 QDQ 在 opset 11 加载直接 `INVALID_GRAPH` → 用 per-tensor。
- **中文路径会坏两处**：paddle 导出时 `mkdir failed!`，onnx 的 shape-infer 静默写不出 `*-inferred.onnx`。所以导出和量化都在 ASCII 临时目录（`--tmp-dir`，默认 `%TEMP%/fer_export`）里做，最后再 move 回项目。
- **导出的输出张量名不是 `logits`**：实际叫 `linear_0.tmp_1`（Paddle 自动命名）。前端按 meta 里的名字取，取不到就退回 `session.outputNames[0]`；`export_onnx.py` 现在直接从模型里读出真实名字写进 meta。
- **`<span>` 设宽高无效**：概率条的填充元素若是 `span`，不写 `display:block` 就永远是宽度 0 的空槽，页面看着「有条没填充」。

## P0 产物：ONNX 模型（已完成）

`python export_onnx.py --device gpu` 约 3 分钟跑完，产出 `web/model/affectnet/`：

| 文件 | 大小 | 说明 |
|---|---|---|
| `fer.onnx` | 44.8 MB | fp32，opset 11，输出 logits（不含 softmax） |
| `fer_int8.onnx` | **11.3 MB** | 静态 QDQ 量化（校准 200 张 train 图），浏览器端用这个 |
| `fer_meta.json` | — | 预处理参数（尺寸/mean/std）、类别、温度、拒识阈值、文件清单 |
| `fer_eval.json` | — | 三个模型在 test 1000 张上的 acc / macro-F1 / 延迟 |

验证结果（test 1000 张）：

| 模型 | acc | macro-F1 | 单帧延迟 |
|---|---|---|---|
| paddle-gpu fp32（基准） | 0.8670 | 0.8666 | 0.55 ms |
| onnx fp32 | 0.8670 | 0.8666 | 0.80 ms（CUDA EP） |
| onnx int8 | 0.8660 | 0.8655 | 0.94 ms（CUDA EP）/ 10.6 ms（CPU 4 线程） |

- **数值一致性**：随机噪声 max\|diff\| = 1.67e-6、真实图片 3.10e-6、预测类别 100% 一致 → 导出没有精度损失。
- **int8 掉点 -0.1 个百分点**（要求 ≤1 个点）；体积压到 25%。
- CPU 上 int8 反而比 fp32 慢（QDQ 的 dequant 开销 > int8 卷积收益），**int8 的价值在下载体积**；浏览器里走 WASM 用 int8、走 WebGPU 用 fp32，两者都保留。

## 前端 demo（已完成，A+B 阶段）

```
上传照片 → MediaPipe BlazeFace 检脸 → 方框外扩 20% 取正方形（越界就平移回画面内）
        → 缩到 224×224 → 归一化 → onnxruntime-web(WASM) 跑 fer_int8.onnx
        → softmax → 概率条 + 拒识（<0.45 显示「不确定」）
```

```bash
python tools/serve_web.py 8140        # 或 node tools/serve_web.js 8140
# 浏览器打开 http://localhost:8140/            （自己选图，拖拽也行）
#             http://localhost:8140/?selftest=1（自动跑 4 张样例并填表）
node tools/check_web.js               # 无头浏览器自动跑一遍，打印结果表
```

实测（本机 Chrome 158，int8 + WASM 单线程，1280 宽视口）：

| 样例 | 人脸检测 | 裁剪方式 | 预测 | 概率 | 推理 |
|---|---|---|---|---|---|
| `models/affectnet/data/test/happy/156.jpg` | 0.88 | 已是方脸，跳过裁剪 | happy | 90.5% | 61 ms |
| `models/affectnet/data/test/sad/468.jpg`（人工改标成 angry） | 0.91 | 已是方脸，跳过裁剪 | angry | 91.4% | 44 ms |
| 自拍（未裁剪，中性脸） | 0.91 | 自动裁剪 margin 29% | sad | 82.7% | 45 ms |
| 自拍 2（未裁剪，微笑） | 0.97 | 自动裁剪 margin 29% | happy | 68.8% | 44 ms |

- 检测 95~105 ms 一次性付，推理稳定 44~61 ms/张（模型加载 0.7~0.9 s）。**不用多线程**是为了免掉 COOP/COEP 头；要更快就开线程或换 WebGPU。
- 「已是方脸就跳过裁剪」这条很关键：训练数据本身就是裁好的方脸，再按检测框裁一次会把脸切小、分布对不上（实测跳过后概率从 68% 涨到 90%）。
- 中性脸被判 sad 82.7% 是**可解释的**：只有 4 类没有 neutral，模型必须在「最接近的一个」里选，而 sad 的训练样本里有大量低唤醒的平脸。前端因此保留「不确定」兜底，报告里如实写。
- 页面截图：[docs/figures/web_demo.png](docs/figures/web_demo.png)

## 部署路线（纯前端）

```
best.pdparams → export_onnx.py → fer.onnx (+int8≈11MB) + fer_meta.json
                                   ↓
 web/index.html: 上传照片 → 人脸检测 + 方形裁剪 → onnxruntime-web(WASM)
                 → softmax(温度) → 拒识阈值 → 概率条
```

`fer_meta.json` 带 `img_size / mean / std / classes / resize / input_name / output_name`，前端不硬编码预处理；ONNX 输出 logits（不含 softmax），温度标定只改前端。

## 路线图（统一版，按顺序做）

| 优先级 | 任务 | 验收标准 | 预计 |
|---|---|---|---|
| ~~**P0**~~ ✅ | 导出 ONNX + int8 + 元信息 | 已达成：一致性 3.1e-6、int8 掉点 0.1 个点、11.3MB | 已完成 |
| ~~**P1**~~ ✅ | 前端 demo（核心交付物） | 已达成：上传照片→自动裁脸→浏览器内推理，4 张样例自检 2/2 通过，44~61ms/张 | 已完成 |
| **P2** | 真实验证集 + 失败分析 | 自采 100~200 张 webcam 图（4 类 × 25~50，含弱光/侧脸/戴眼镜），只做失败分析不进训练；产出一页「哪些场景会错」 | 半天 |
| **P3** | 交付文档与打包 | 模型卡（数据、指标、CI、已知失败场景、延迟）、demo 录屏、`README` 定稿；可选 Docker 跑 CPU 版 API | 1 天 |

P0 → P1 是主线，做完就是一个能演示、能讲清指标的完整项目；P2/P3 决定「看起来像不像真实项目」。

**明确不做的**：加 neutral 第 5 类（数据里没有）、换更大主干（8GB 显存 + 课程作业性价比低）、Mixup/CutMix 调参（当前瓶颈是 angry/sad 的标注噪声，不是容量）、Paddle Serving（已选纯前端路线）。
