// 人脸检测 + 方形裁剪
//
// 为什么必须裁：模型训练时看的是 256×256 的方脸裁图（还做过 0.78~1.0 的随机裁），
// 直接拿整张生活照缩成 224 喂进去，脸只占画面一小块，分布完全不对 —— 会给出高置信度的错答案。
//
// 裁剪口径（和训练对齐）：
//   1) MediaPipe 给出人脸框
//   2) 取框的长边，四周各扩 20%（margin=0.2）
//   3) 从中心取正方形，越界就平移回画面内
//   4) 缩到 224×224

import { FilesetResolver, FaceDetector } from "../vendor/mediapipe/vision_bundle.mjs";

// 基准用 import.meta.url（本模块的地址），不能用 location.href：
// 页面挂在子路径下（GitHub Pages 的 /仓库名/）时，按文档地址解析的 ../ 会跑出仓库。
// 与 classifier.js 同理：线上把 MediaPipe 的 wasm（14MB）和模型切到 jsDelivr，
// 否则检测阶段同样会卡很久。
const CDN_BASE = "https://gcore.jsdelivr.net/gh/xuan7110/expression-lab@main/docs/web/";
const USE_CDN = location.hostname.endsWith("github.io");

const WASM_DIR = USE_CDN
  ? CDN_BASE + "vendor/mediapipe/"
  : new URL("../vendor/mediapipe/", import.meta.url).href;
const MODEL = USE_CDN
  ? CDN_BASE + "vendor/mediapipe/blaze_face_short_range.tflite"
  : new URL("../vendor/mediapipe/blaze_face_short_range.tflite", import.meta.url).href;

export class FaceCropper {
  constructor(detector) {
    this.detector = detector;
  }

  static async create() {
    const fileset = await FilesetResolver.forVisionTasks(WASM_DIR);
    const detector = await FaceDetector.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL, delegate: "CPU" },
      runningMode: "IMAGE",
      minDetectionConfidence: 0.4,
    });
    return new FaceCropper(detector);
  }

  // 返回 {face, count}；face 为 null 表示没检测到
  detect(src) {
    const res = this.detector.detect(src);
    const list = (res && res.detections) || [];
    if (!list.length) return { face: null, count: 0 };

    // 一张照片里多个人脸：取面积最大的（通常是主角）
    let best = null;
    for (const d of list) {
      const b = d.boundingBox;
      const box = { x: b.originX, y: b.originY, w: b.width, h: b.height };
      const score = d.categories && d.categories[0] ? d.categories[0].score : 0;
      const area = box.w * box.h;
      if (!best || area > best.area) best = { box, score, area };
    }
    return { face: { ...best.box, score: best.score }, count: list.length };
  }
}

// 正方形裁剪框（相对原因尺寸）
export function planCrop(imgW, imgH, box, margin = 0.2) {
  const side = Math.max(box.w, box.h) * (1 + 2 * margin);
  const s = Math.min(side, imgW, imgH);
  const cx = box.x + box.w / 2;
  const cy = box.y + box.h / 2;
  const x = Math.min(Math.max(cx - s / 2, 0), imgW - s);
  const y = Math.min(Math.max(cy - s / 2, 0), imgH - s);
  return { x: Math.round(x), y: Math.round(y), w: Math.round(s), h: Math.round(s) };
}

// 图片本身已经是「裁好的方脸」时不要再裁一刀，否则脸会越裁越小
export function isAlreadyCropped(imgW, imgH, box) {
  const cover = (box.w * box.h) / (imgW * imgH);
  const ar = imgW / imgH;
  return cover > 0.55 && ar > 0.75 && ar < 1.33;
}
