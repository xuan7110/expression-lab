// 表情分类器：ONNX Runtime Web（wasm 后端）+ 和训练时完全一致的预处理
//
// 关键点：预处理必须和 Python 侧一模一样，否则数字对不上
//   PIL: resize((224,224), BILINEAR) → np.array/255 → (x-mean)/std → CHW
//   这里: canvas.drawImage 缩到 224 → /255 → (x-mean)/std → CHW

// 可切换的模型。默认是小组自采数据集训练的模型（team），AffectNet 那个留作对照。
export const MODELS = {
  team: {
    key: "team",
    label: "小组自采数据集",
    note: "默认 · 4 位同学自拍，1072 张",
    dir: "../model/team/",
    file: "fer_int8.onnx",
  },
  affectnet: {
    key: "affectnet",
    label: "AffectNet 公开集",
    note: "对照 · 公开数据集",
    dir: "../model/affectnet/",
    file: "fer_int8.onnx",
  },
};

export const DEFAULT_MODEL = "team";

const WASM_DIR = "../vendor/ort/";

// GitHub Pages 在国内下载大文件只有十几 KB/s，而 ort 的 wasm（14MB）+ 模型（11MB）
// 加起来近 26MB，会一直卡在「正在加载分类模型」。线上把大文件切到 jsDelivr 的
// gcore 节点（实测约 210KB/s，且支持 br 压缩）；本地/局域网仍读本地文件，开发调试不受影响。
const CDN_BASE = "https://gcore.jsdelivr.net/gh/xuan7110/expression-lab@main/docs/web/";
export const USE_CDN = location.hostname.endsWith("github.io");

export class Classifier {
  constructor(meta, session, spec) {
    this.meta = meta;
    this.session = session;
    this.key = spec.key;
    this.label = spec.label;
    this.classes = meta.classes;
    this.namesCN = meta.class_names_cn || {};
    this.size = meta.img_size;
    this.hasMeanStd = Array.isArray(meta.mean) && meta.mean.length === 3;
    this.mean = this.hasMeanStd ? meta.mean : [0.485, 0.456, 0.406];
    this.std = this.hasMeanStd ? meta.std : [0.229, 0.224, 0.225];
    this.reject = Number.isFinite(meta.reject_threshold) ? meta.reject_threshold : 0.45;

    // 预处理用的离屏画布，只建一次
    this.canvas = document.createElement("canvas");
    this.canvas.width = this.size;
    this.canvas.height = this.size;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
  }

  static async create({ model = DEFAULT_MODEL, threads = 1 } = {}) {
    const spec = MODELS[model] || MODELS[DEFAULT_MODEL];
    // 基准用 import.meta.url（本模块的地址），不能用 location.href：
    // 页面挂在子路径下（GitHub Pages 的 /仓库名/）时，按文档地址解析的 ../ 会跑出仓库。
    const base = USE_CDN
      ? CDN_BASE + spec.dir.replace(/^\.\.\//, "")
      : new URL(spec.dir, import.meta.url).href;
    const meta = await (await fetch(base + "fer_meta.json")).json();
    if (typeof ort === "undefined") throw new Error("onnxruntime-web 没加载成功");

    ort.env.wasm.wasmPaths = USE_CDN
      ? CDN_BASE + "vendor/ort/"
      : new URL(WASM_DIR, import.meta.url).href;
    ort.env.wasm.numThreads = threads;   // 单线程：不依赖 SharedArrayBuffer，普通静态服务器也能跑
    ort.env.wasm.simd = true;
    ort.env.logLevel = "error";

    const session = await ort.InferenceSession.create(base + spec.file, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    return new Classifier(meta, session, spec);
  }

  // 把「任意尺寸的图」画进 224×224，返回归一化后的 CHW Float32Array
  preprocess(src, srcRect) {
    const { ctx, size, mean, std } = this;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    if (srcRect) {
      ctx.drawImage(src, srcRect.x, srcRect.y, srcRect.w, srcRect.h, 0, 0, size, size);
    } else {
      ctx.drawImage(src, 0, 0, size, size);
    }
    const { data } = ctx.getImageData(0, 0, size, size);
    const px = size * size;
    const chw = new Float32Array(3 * px);
    for (let i = 0, p = 0; i < px; i++, p += 4) {
      chw[i] = (data[p] / 255 - mean[0]) / std[0];
      chw[px + i] = (data[p + 1] / 255 - mean[1]) / std[1];
      chw[2 * px + i] = (data[p + 2] / 255 - mean[2]) / std[2];
    }
    return chw;
  }

  // 推理一次。返回 {probs:[4], top, ms}
  async predict(src, srcRect) {
    const input = this.preprocess(src, srcRect);
    const tensor = new ort.Tensor("float32", input, [1, 3, this.size, this.size]);
    const t0 = performance.now();
    const out = await this.session.run({ [this.meta.input_name || "x"]: tensor });
    const ms = performance.now() - t0;

    // 输出张量名：先信 meta，对不上就用会话里第一个输出（Paddle 导出的名字是自动生成的，
    // 例如 linear_0.tmp_1，硬编码必错，所以这里一定要兜底）
    const key = this.session.outputNames.includes(this.meta.output_name)
      ? this.meta.output_name
      : this.session.outputNames[0];
    const logits = Array.from(out[key].data);

    // 数值稳定的 softmax（和 Python 的 scipy/手算一致）
    const mx = Math.max(...logits);
    const ex = logits.map((v) => Math.exp(v - mx));
    const sum = ex.reduce((a, b) => a + b, 0);
    const probs = ex.map((v) => v / sum);
    const top = probs.indexOf(Math.max(...probs));
    return { probs, logits, top, ms };
  }

  cn(i) { return this.namesCN[this.classes[i]] || this.classes[i]; }
}
