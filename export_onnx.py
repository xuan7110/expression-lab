"""导出 ONNX（给 web 端用），并在真实 test 集上校验 fp32 / int8 的精度与延迟。

用法::

    python export_onnx.py                                    # 导出 fp32 + 一致性校验 + 评估
    python export_onnx.py --quantize static                  # 额外产出 int8（静态 QDQ，默认）
    python export_onnx.py --device gpu --quantize static      # Paddle 侧用 GPU 跑评估
    python export_onnx.py --no-eval                          # 只导出，不跑 test 集评估

两个容易踩的点（都已处理）：

* paddle2onnx 1.3.1 导出的图把权重放在 **Constant 节点**里、initializer 为 0 个，而
  onnxruntime 的量化器只认 initializer —— 不先把 Constant 折叠成 initializer，
  量化就是空操作（体积不变）。所以导出后默认做一次 `fold_constants()`。
* opset 11 不支持 per-channel 的 QDQ（DequantizeLinear 的 axis 属性是 opset 13 才有的），
  所以量化用 per-tensor。

产出的图里 **不含 softmax**（输出 logits），softmax 放前端做：这样温度标定不用改模型。
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import paddle

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fer import Config, build_model  # noqa: E402
from fer.data import IMAGENET_MEAN, IMAGENET_STD, build_transforms, read_manifest  # noqa: E402
from fer.metrics import top1_metrics  # noqa: E402


def ensure_paddle2onnx() -> str:
    """paddle2onnx 2.1.0 的 C++ 扩展和 paddle 3.3.1 ABI 不兼容（DLL load failed），
    1.3.1 可用，所以优先用 site-packages 里的版本，失败则挂上项目内 side 目录重试。"""
    try:
        import paddle2onnx  # noqa: F401

        if hasattr(paddle2onnx, "dygraph2onnx"):
            return f"site-packages ({paddle2onnx.__version__})"
    except ImportError:
        pass

    for name in [k for k in sys.modules if k.startswith("paddle2onnx")]:
        del sys.modules[name]
    side = ROOT / ".pcache" / "p2o131"
    if not side.exists():
        raise SystemExit(
            "paddle2onnx 不可用（2.1.0 与 paddle 3.3.1 ABI 不兼容）。\n"
            "修复：python -m pip install --target .pcache/p2o131 paddle2onnx==1.3.1"
        )
    sys.path.insert(0, str(side))
    import paddle2onnx  # noqa: F401

    return f"fallback {side} ({paddle2onnx.__version__})"


def work_dir(base: str | None) -> Path:
    """导出的中间目录必须是 ASCII 路径：paddle 在中文路径下 mkdir 会失败。"""
    d = Path(base) if base else Path(tempfile.gettempdir()) / "fer_export"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fold_constants(path: Path) -> int:
    """把 Constant 节点的张量搬进 graph.initializer（就地改写）。

    paddle2onnx 1.3.1 导出的 resnet18 有 106 个 Constant、0 个 initializer：
    推理没问题，但 onnxruntime 的量化器看不到权重，量化会静默变成空操作。
    """
    import onnx

    model = onnx.load(str(path))
    inits = {i.name: i for i in model.graph.initializer}
    kept, folded = [], 0
    for node in model.graph.node:
        if node.op_type == "Constant" and len(node.attribute) == 1 and node.attribute[0].name == "value":
            tensor = onnx.TensorProto()
            tensor.CopyFrom(node.attribute[0].t)
            tensor.name = node.output[0]
            inits[tensor.name] = tensor
            folded += 1
        else:
            kept.append(node)
    if not folded:
        return 0
    del model.graph.node[:]
    model.graph.node.extend(kept)
    del model.graph.initializer[:]
    model.graph.initializer.extend(inits.values())
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return folded


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="models/affectnet/checkpoints/best.pdparams")
    p.add_argument("--out", default="web/model/affectnet/fer.onnx")
    p.add_argument(
        "--manifest",
        default=None,
        help="划分清单（默认用 affectnet 的）；导出小组模型时传 models/team/splits/team_files.csv",
    )
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--arch", default="resnet18")
    p.add_argument("--ops", type=int, default=11)
    p.add_argument("--device", default="gpu", choices=["gpu", "cpu"], help="Paddle 侧评估用的设备")
    p.add_argument(
        "--quantize",
        default="static",
        choices=["static", "dynamic", "none"],
        help="int8 量化方式：static=带校准的 QDQ（体积真的会变小），dynamic 对卷积无效",
    )
    p.add_argument("--calib-per-class", type=int, default=50, help="静态量化的校准图片数（每类）")
    p.add_argument("--no-fold", action="store_true", help="不把 Constant 权重折叠成 initializer")
    p.add_argument("--no-check", action="store_true", help="跳过 Paddle/ONNX 数值一致性校验")
    p.add_argument("--no-eval", action="store_true", help="跳过 test 集评估")
    p.add_argument("--eval-limit", type=int, default=0, help="只评估前 N 张 test（0 = 全部 1000 张）")
    p.add_argument("--tmp-dir", default=None, help="导出中间目录（必须 ASCII 路径，默认 %%TEMP%%/fer_export）")
    return p.parse_args()


# ── 数据：与训练/评估完全一致的预处理 ─────────────────────────
def iter_test_batches(cfg: Config, batch_size: int, limit: int = 0):
    from PIL import Image

    splits = read_manifest(cfg)
    samples = splits["test"]
    if limit:
        samples = samples[:limit]
    _, eval_tf = build_transforms(cfg)

    for i in range(0, len(samples), batch_size):
        chunk = samples[i : i + batch_size]
        xs = []
        for s in chunk:
            with Image.open(cfg.root_path / s.path) as im:
                xs.append(np.asarray(eval_tf(im.convert("RGB")), dtype="float32"))
        yield np.stack(xs), np.asarray([s.label for s in chunk], dtype="int64"), [s.path for s in chunk]


def calib_array(cfg: Config, per_class: int) -> np.ndarray:
    """静态量化的校准集：train 里每类取 per_class 张，用与评估一致的预处理。"""
    from PIL import Image

    splits = read_manifest(cfg)
    _, eval_tf = build_transforms(cfg)
    xs = []
    for cls in range(len(cfg.classes)):
        for s in [x for x in splits["train"] if x.label == cls][:per_class]:
            with Image.open(cfg.root_path / s.path) as im:
                xs.append(np.asarray(eval_tf(im.convert("RGB")), dtype="float32"))
    return np.stack(xs)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def run_paddle(model, cfg: Config, batch_size: int, limit: int):
    probs, ys, lat = [], [], []
    for x, y, _ in iter_test_batches(cfg, batch_size, limit):
        t = paddle.to_tensor(x)
        t0 = time.perf_counter()
        with paddle.no_grad():
            out = model(t).numpy()
        lat.append((time.perf_counter() - t0) * 1000 / len(x))
        probs.append(softmax(out))
        ys.append(y)
    return np.concatenate(probs), np.concatenate(ys), statistics.median(lat)


def make_session(path: Path):
    import onnxruntime as ort

    avail = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
    sess = ort.InferenceSession(str(path), providers=providers)
    return sess, sess.get_providers()


def run_onnx(sess, cfg: Config, batch_size: int, limit: int, input_name: str = "x"):
    probs, ys, lat = [], [], []
    for x, y, _ in iter_test_batches(cfg, batch_size, limit):
        t0 = time.perf_counter()
        out = sess.run(None, {input_name: x})[0]
        lat.append((time.perf_counter() - t0) * 1000 / len(x))
        probs.append(softmax(out))
        ys.append(y)
    return np.concatenate(probs), np.concatenate(ys), statistics.median(lat)


def summarize(name: str, probs: np.ndarray, y: np.ndarray, latency: float) -> dict:
    m = top1_metrics(y, probs)
    return {
        "name": name,
        "acc": round(float(m["acc"]), 4),
        "macro_f1": round(float(m["macro_f1"]), 4),
        "latency_ms_per_image": round(float(latency), 2),
        "pred_hist": np.bincount(probs.argmax(1), minlength=probs.shape[1]).tolist(),
    }


def main() -> int:
    args = parse_args()
    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        print(f"找不到权重 {ckpt}；先训练，或改用 --checkpoint 指定")
        return 1

    device = args.device
    if device == "gpu" and not (paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0):
        print("[warn] 这个 paddle 没有可用 CUDA 设备，Paddle 侧退回 CPU")
        device = "cpu"
    paddle.set_device(device)

    cfg = Config(arch=args.arch, img_size=args.img_size, pretrained=False)
    if args.manifest:
        cfg.manifest = args.manifest
    model = build_model(cfg)
    model.set_state_dict(paddle.load(str(ckpt)))
    model.eval()
    print(f"权重 {ckpt}（{ckpt.stat().st_size / 1e6:.1f} MB）| Paddle 设备 {device}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # paddle 导出时会在目标目录里 mkdir，中文路径会失败（`mkdir failed!`），
    # 所以先导到 ASCII 临时目录，再整体挪回项目里。
    p2o = ensure_paddle2onnx()
    print(f"paddle2onnx: {p2o}")
    tmp = work_dir(args.tmp_dir)
    t0 = time.perf_counter()
    paddle.onnx.export(
        model,
        str(tmp / "fer"),
        input_spec=[paddle.static.InputSpec([None, 3, cfg.img_size, cfg.img_size], "float32", name="x")],
        opset_version=args.ops,
    )
    onnx_path = out.with_suffix(".onnx")
    shutil.move(str(tmp / "fer.onnx"), str(onnx_path))
    print(f"已导出 {onnx_path}（{onnx_path.stat().st_size / 1e6:.1f} MB，{time.perf_counter() - t0:.1f}s）")

    if not args.no_fold:
        n = fold_constants(onnx_path)
        print(f"已折叠 {n} 个 Constant 权重为 initializer（量化要它才能生效）")

    # ── 一致性校验：Paddle(CPU) vs ONNX(CPU EP) ────────────────
    # 两边都放 CPU：GPU 上的 cuDNN/TF32 会让 logits 抖动到 1e-3 量级，那是精度策略差异
    # 而不是导出错误，用它判定导出对不对会误报。
    if not args.no_check:
        import onnxruntime as ort

        paddle.set_device("cpu")
        model.to(device="cpu")
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0)
        noise = rng.standard_normal((4, 3, cfg.img_size, cfg.img_size)).astype("float32")
        x_real, y_real, _ = next(iter_test_batches(cfg, 32))
        with paddle.no_grad():
            ref_noise = model(paddle.to_tensor(noise)).numpy()
            ref_real = model(paddle.to_tensor(x_real)).numpy()
        out_noise = sess.run(None, {"x": noise})[0]
        out_real = sess.run(None, {"x": x_real})[0]
        d_noise = float(np.abs(ref_noise - out_noise).max())
        d_real = float(np.abs(ref_real - out_real).max())
        agree = float((ref_real.argmax(1) == out_real.argmax(1)).mean())
        print(f"一致性 CPU/CPU 随机噪声 max|diff| = {d_noise:.2e}")
        print(f"一致性 CPU/CPU 真实图片 max|diff| = {d_real:.2e}  ({len(x_real)} 张)")
        print(f"一致性 预测类别一致率 = {agree:.1%}")
        if max(d_noise, d_real) >= 1e-4:
            print("超出阈值 1e-4，导出可疑，停止")
            return 2
        paddle.set_device(device)
        model.to(device=device)

    q_path = None
    if args.quantize != "none":
        q_path = out.with_name(out.stem + "_int8.onnx")
        # ORT 量化内部会 mkdtemp + chmod 清理；受限沙箱里 chmod 被拒（WinError 5），
        # 而清理阶段报错时量化其实已完成，所以让 cleanup() 吞掉异常。
        import tempfile as _tf

        _orig_cleanup = _tf.TemporaryDirectory.cleanup

        def _cleanup_quiet(self):
            try:
                _orig_cleanup(self)
            except Exception:
                pass

        _tf.TemporaryDirectory.cleanup = _cleanup_quiet
        # 源模型也要放在 ASCII 目录：onnx 的 shape-infer 在中文路径下会静默失败
        src_ascii = tmp / "fer_src.onnx"
        shutil.copyfile(onnx_path, src_ascii)
        dst_ascii = tmp / "fer_int8.onnx"
        tempfile.tempdir = str(tmp)
        try:
            from onnxruntime.quantization import QuantType

            if args.quantize == "static":
                from onnxruntime.quantization import (
                    CalibrationDataReader,
                    CalibrationMethod,
                    QuantFormat,
                    quantize_static,
                )

                xc = calib_array(cfg, args.calib_per_class)
                print(f"静态量化：校准集 {xc.shape[0]} 张（train，每类 {args.calib_per_class}）")

                class _Reader(CalibrationDataReader):
                    def __init__(self, x, batch=16):
                        self.batches = [x[i : i + batch] for i in range(0, len(x), batch)]
                        self.i = 0

                    def get_next(self):
                        if self.i >= len(self.batches):
                            return None
                        self.i += 1
                        return {"x": self.batches[self.i - 1]}

                    def rewind(self):
                        self.i = 0

                quantize_static(
                    str(src_ascii),
                    str(dst_ascii),
                    _Reader(xc),
                    quant_format=QuantFormat.QDQ,  # 浏览器端 onnxruntime-web 认这个格式
                    weight_type=QuantType.QUInt8,
                    activation_type=QuantType.QUInt8,
                    per_channel=False,  # opset 11 的 DequantizeLinear 没有 axis，只能 per-tensor
                    calibrate_method=CalibrationMethod.MinMax,
                )
            else:
                from onnxruntime.quantization import quantize_dynamic

                print("动态量化：只作用于 MatMul，卷积主干不会被压小（仅作对照）")
                quantize_dynamic(str(src_ascii), str(dst_ascii), weight_type=QuantType.QUInt8)
        finally:
            _tf.TemporaryDirectory.cleanup = _orig_cleanup
        shutil.move(str(dst_ascii), str(q_path))
        print(
            f"已量化 {q_path}（{q_path.stat().st_size / 1e6:.1f} MB，"
            f"压缩到 fp32 的 {q_path.stat().st_size / onnx_path.stat().st_size:.0%}）"
        )

    # ── 真实 test 集评估 ──────────────────────────────────────
    report = {"checkpoint": str(ckpt).replace("\\", "/"), "opset": args.ops, "models": []}
    if not args.no_eval:
        bs = 32
        n = args.eval_limit or 1000
        print(f"\n评估 test 集（{n} 张，batch {bs}）")
        p_probs, y, p_lat = run_paddle(model, cfg, bs, args.eval_limit)
        rows = [summarize(f"paddle-{device}-fp32", p_probs, y, p_lat)]
        sess_fp32, _ = make_session(onnx_path)
        f_probs, _, f_lat = run_onnx(sess_fp32, cfg, bs, args.eval_limit)
        rows.append(summarize("onnx-fp32", f_probs, y, f_lat))
        if q_path is not None:
            sess_q, _ = make_session(q_path)
            q_probs, _, q_lat = run_onnx(sess_q, cfg, bs, args.eval_limit)
            rows.append(summarize("onnx-int8", q_probs, y, q_lat))
        report["models"] = rows
        report["n_eval"] = int(len(y))
        print(f"\n{'模型':<22}{'acc':>8}{'macro-F1':>10}{'ms/张':>9}")
        for r in rows:
            print(f"{r['name']:<22}{r['acc']:>8.4f}{r['macro_f1']:>10.4f}{r['latency_ms_per_image']:>9.2f}")
        base = rows[0]
        for r in rows[1:]:
            print(
                f"  {r['name']} 相对 paddle：acc {r['acc'] - base['acc']:+.4f} / "
                f"F1 {r['macro_f1'] - base['macro_f1']:+.4f}"
            )
        eval_path = out.with_name("fer_eval.json")
        eval_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写 {eval_path}")

    # ── 前端要用的元信息 ──────────────────────────────────────
    # 真实输入/输出张量名要从模型里读：Paddle 导出的是自动生成的名字（如 linear_0.tmp_1），
    # 硬编码成 "logits" 会让前端拿到 undefined，第一次踩过这个坑。
    import onnx as _onnx

    _graph = _onnx.load(str(q_path or onnx_path)).graph
    real_in, real_out = _graph.input[0].name, _graph.output[0].name

    meta = {
        "arch": cfg.arch,
        "img_size": cfg.img_size,
        "classes": list(cfg.classes),
        "class_names_cn": {"angry": "生气", "happy": "高兴", "sad": "悲伤", "surprised": "惊讶"},
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "input_name": real_in,
        "input_shape": [None, 3, cfg.img_size, cfg.img_size],
        "output_name": real_out,
        "output_shape": [None, len(cfg.classes)],
        "resize": "短边等比缩放到 img_size，再中心裁正方形（与训练 RandomResizedCrop 口径对齐）",
        "temperature": 1.0,
        "reject_threshold": 0.45,
        "files": {"fp32": onnx_path.name, "int8": q_path.name if q_path else None},
        "file_sizes_mb": {
            "fp32": round(onnx_path.stat().st_size / 1e6, 1),
            "int8": round(q_path.stat().st_size / 1e6, 1) if q_path else None,
        },
        "quantize": args.quantize if q_path else "none",
        "checkpoint": str(ckpt).replace("\\", "/"),
        "opset": args.ops,
        "eval": {r["name"]: {"acc": r["acc"], "macro_f1": r["macro_f1"]} for r in report["models"]},
    }
    meta_path = out.with_name("fer_meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写 {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
