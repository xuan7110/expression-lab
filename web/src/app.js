// 表情识别 · 页面主流程
// 上传 / 拖拽 / 拍照 → 排队 → 逐张：解码 → 检脸 → 裁脸 → 推理 → 渲染
// 所有计算都在浏览器本地完成，照片不会离开这台电脑。

import { Classifier, MODELS, DEFAULT_MODEL } from "./classifier.js";
import { FaceCropper, planCrop, isAlreadyCropped } from "./detector.js";
import { initField } from "./field.js";

const $ = (sel, root = document) => root.querySelector(sel);

const MAX_ITEMS = 24;      // 一次最多处理多少张
const MAX_SIDE = 1600;     // 解码后长边上限：再大对识别没有帮助，只会拖慢检测

const pad = (n) => String(n).padStart(2, "0");
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const isImage = (f) =>
  !!f &&
  ((f.type && f.type.startsWith("image/")) ||
    /\.(jpe?g|png|webp|bmp|gif|avif)$/i.test(f.name || ""));

const state = {
  classifier: null,
  cropper: null,
  ready: false,
  modelKey: DEFAULT_MODEL,   // 当前用的模型，默认小组自采数据集
  switching: false,          // 正在换模型：期间不让再点
  items: [],          // 每张图一个条目
  selectedId: null,
  pumping: false,
  replaceId: null,    // 「重新上传」时记下要替换哪一张
  seq: 0,
};

const thumbEls = new Map();
const currentItem = () => state.items.find((it) => it.id === state.selectedId) || null;

// 四种情绪的线描小脸（外圈半透明，五官用情绪色）
const FACES = {
  angry:
    '<path d="M14 17.5l6 3"/><path d="M34 17.5l-6 3"/>' +
    '<circle cx="17.6" cy="23.6" r="1.7" fill="currentColor" stroke="none"/>' +
    '<circle cx="30.4" cy="23.6" r="1.7" fill="currentColor" stroke="none"/>' +
    '<path d="M17 33.6c2.2-2.4 4.6-3.5 7-3.5s4.8 1.1 7 3.5"/>',
  happy:
    '<path d="M15 20.5c1.2-2 3.2-2 4.4 0"/><path d="M28.6 20.5c1.2-2 3.2-2 4.4 0"/>' +
    '<path d="M15.5 29c2.3 3.8 5.4 5.6 8.5 5.6s6.2-1.8 8.5-5.6"/>',
  sad:
    '<path d="M14 20.5l6-2.6"/><path d="M34 20.5l-6-2.6"/>' +
    '<circle cx="17.6" cy="24.2" r="1.7" fill="currentColor" stroke="none"/>' +
    '<circle cx="30.4" cy="24.2" r="1.7" fill="currentColor" stroke="none"/>' +
    '<path d="M17 34c2.2-2.4 4.6-3.5 7-3.5s4.8 1.1 7 3.5"/>',
  surprised:
    '<circle cx="17.6" cy="20.5" r="2.1" fill="currentColor" stroke="none"/>' +
    '<circle cx="30.4" cy="20.5" r="2.1" fill="currentColor" stroke="none"/>' +
    '<ellipse cx="24" cy="31.5" rx="3.2" ry="4"/>',
  uncertain:
    '<circle cx="17.6" cy="21.5" r="1.7" fill="currentColor" stroke="none"/>' +
    '<circle cx="30.4" cy="21.5" r="1.7" fill="currentColor" stroke="none"/>' +
    '<path d="M16.5 31h15"/>',
};

const faceSvg = (emo) =>
  `<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">` +
  `<circle cx="24" cy="24" r="20" opacity=".26"/>${FACES[emo] || FACES.uncertain}</svg>`;

// ============================================================
// 初始化：加载模型
// ============================================================

async function init() {
  const t0 = performance.now();
  setStatus("loading", "正在加载分类模型…");
  try {
    state.classifier = await Classifier.create({ model: state.modelKey, threads: 1 });
    setStatus("loading", "正在初始化人脸检测…");
    state.cropper = await FaceCropper.create();

    const sec = ((performance.now() - t0) / 1000).toFixed(1);
    setStatus(
      "ready",
      readyText(),
      `加载耗时 ${sec}s，推理后端 WASM 单线程`
    );
    state.ready = true;
    syncModelUI();
  } catch (err) {
    console.error(err);
    setStatus("error", `加载失败：${err.message}`);
    toast("模型加载失败。请确认是通过本地服务器打开的页面（不能直接双击 index.html）。", "bad");
    return;
  }

  pump();
  if (new URLSearchParams(location.search).has("selftest")) runSelftest();
}

// 顶栏状态文字：模型名 + 结构 + 输入尺寸
function readyText() {
  const m = state.classifier.meta;
  return `模型就绪 · ${state.classifier.label} · ${String(m.arch).toUpperCase()} @ ${m.img_size}px · int8`;
}

// 换模型：重新建一个推理会话，再把队列里已有的图用新模型重跑一遍
async function switchModel(key) {
  if (state.switching || key === state.modelKey || !MODELS[key]) return;
  state.switching = true;
  syncModelUI();
  setStatus("loading", `正在切换到「${MODELS[key].label}」…`);
  try {
    const next = await Classifier.create({ model: key, threads: 1 });
    state.classifier = next;
    state.modelKey = key;
    // 旧结果作废：bmp 要关掉，否则解码出来的位图会一直占着显存
    for (const it of state.items) {
      if (it.result && it.result.bmp && it.result.bmp.close) it.result.bmp.close();
      it.result = null;
      it.error = null;
      it.status = "queued";
    }
    state.ready = true;
    setStatus("ready", readyText());
    toast(`已切换到「${next.label}」，正在用新模型重新识别。`, "info");
  } catch (err) {
    console.error(err);
    // 切换失败时旧模型还在用，把状态改回「就绪」，不然顶栏会一直停在报错上
    setStatus(state.classifier ? "ready" : "error", state.classifier ? readyText() : `加载失败：${err.message}`);
    toast(`切换到「${MODELS[key].label}」失败：${err.message}`, "bad");
  } finally {
    state.switching = false;
    syncModelUI();
    renderThumbs();
    renderSummary();
    renderDetail();
    pump();
  }
}

// 把「当前模型」同步到界面：切换按钮的选中态、结论卡标签、页脚说明
function syncModelUI() {
  const cls = state.classifier;
  document.querySelectorAll("#modelbar [data-model]").forEach((btn) => {
    const on = btn.dataset.model === state.modelKey;
    btn.classList.toggle("is-on", on);
    btn.setAttribute("aria-checked", String(on));
    btn.disabled = state.switching;
  });

  const m = cls && cls.meta;
  if (!m) return;
  const size = m.file_sizes_mb && m.file_sizes_mb.int8 ? `${m.file_sizes_mb.int8} MB` : "";
  $("#v-tag").textContent = `${String(m.arch).toUpperCase()} · INT8`;
  $("#foot-model").textContent =
    `${cls.label}：${String(m.arch).toUpperCase()} @${m.img_size}px，ONNX int8 量化${size ? `（${size}）` : ""}，` +
    `推理后端为 WASM 单线程。`;
}

function setStatus(name, text, title = "") {
  const el = $("#status");
  el.dataset.state = name;
  $("#meta").textContent = text;
  if (title) el.title = title;
}

// ============================================================
// 照片队列
// ============================================================

function makeItem(name, src, source) {
  return {
    id: `p${++state.seq}`,
    name,
    src,          // 缩略图用的地址（blob: 或相对路径）
    source,       // 推理用的来源（File 或地址）
    status: "queued", // queued → processing → done | error
    result: null,
    error: null,
  };
}

function addFiles(fileList, { replaceId = null, selectLast = false } = {}) {
  const files = Array.from(fileList || []).filter(isImage);
  if (!files.length) {
    toast("没有找到图片文件，换一张试试。", "warn");
    return;
  }
  if (replaceId) {
    replaceItem(replaceId, files[0]);
    return;
  }

  const room = MAX_ITEMS - state.items.length;
  if (room <= 0) {
    toast(`一次最多处理 ${MAX_ITEMS} 张，先清掉一些吧。`, "warn");
    return;
  }
  const use = files.slice(0, room);
  if (use.length < files.length) toast(`超出上限，只收下前 ${use.length} 张。`, "warn");

  for (const f of use) {
    state.items.push(makeItem(f.name || "未命名图片", URL.createObjectURL(f), f));
  }
  if (selectLast) state.selectedId = state.items[state.items.length - 1].id;
  else if (!state.selectedId) state.selectedId = state.items[0].id;
  afterListChange(selectLast);
}

function addSample(src) {
  if (state.items.length >= MAX_ITEMS) {
    toast(`一次最多处理 ${MAX_ITEMS} 张，先清掉一些吧。`, "warn");
    return;
  }
  state.items.push(makeItem(src.split("/").pop(), src, src));
  if (!state.selectedId) state.selectedId = state.items[0].id;
  afterListChange();
}

function replaceItem(id, file) {
  const it = state.items.find((x) => x.id === id);
  if (!it) return;
  disposeItem(it);
  it.name = file.name || it.name;
  it.src = URL.createObjectURL(file);
  it.source = file;
  it.status = "queued";
  it.error = null;
  state.selectedId = id;
  afterListChange(true);
}

function removeItem(id) {
  const i = state.items.findIndex((x) => x.id === id);
  if (i < 0) return;
  const [it] = state.items.splice(i, 1);
  disposeItem(it);
  if (state.selectedId === id) {
    const next = state.items[Math.min(i, state.items.length - 1)];
    state.selectedId = next ? next.id : null;
  }
  afterListChange();
}

function clearAll() {
  state.items.forEach(disposeItem);
  state.items = [];
  state.selectedId = null;
  afterListChange();
}

function disposeItem(it) {
  if (it.src && it.src.startsWith("blob:")) URL.revokeObjectURL(it.src);
  if (it.result && it.result.bmp && it.result.bmp.close) it.result.bmp.close();
  it.result = null;
}

function afterListChange(scroll = false) {
  const has = state.items.length > 0;
  document.body.classList.toggle("has-items", has);
  $("#board").hidden = !has;
  if (!has) {
    state.selectedId = null;
    resetDetail();
  }
  renderThumbs(scroll);
  renderSummary();
  renderDetail();
  pump();
}

function select(id) {
  if (id === state.selectedId) return;
  if (!state.items.some((it) => it.id === id)) return;
  state.selectedId = id;
  renderThumbs(true);
  renderDetail(true);
}

function step(d) {
  const i = state.items.findIndex((it) => it.id === state.selectedId);
  const next = state.items[i + d];
  if (next) select(next.id);
}

// ============================================================
// 识别流水线（一次一张，wasm 单线程）
// ============================================================

async function pump() {
  if (state.pumping || !state.ready) return;
  state.pumping = true;
  try {
    for (;;) {
      const it = state.items.find((x) => x.status === "queued");
      if (!it) break;
      await processItem(it);
      if (!state.items.includes(it)) continue; // 处理途中被删掉了
      renderThumbs();
      renderSummary();
      if (it.id === state.selectedId) renderDetail();
    }
  } finally {
    state.pumping = false;
    updateProgress();
  }
}

async function processItem(it) {
  it.status = "processing";
  it.error = null;
  renderThumbs();
  if (it.id === state.selectedId) renderDetail();

  const t0 = performance.now();
  try {
    const bmp = await toBitmap(it.source);

    // 1) 检脸
    const tDet = performance.now();
    const { face, count } = state.cropper.detect(bmp);
    const detMs = performance.now() - tDet;

    // 2) 决定怎么裁
    let rect = { x: 0, y: 0, w: bmp.width, h: bmp.height };
    let mode = "整幅画面";
    if (face) {
      if (isAlreadyCropped(bmp.width, bmp.height, face)) {
        mode = "已是方脸，跳过裁剪";
      } else {
        rect = planCrop(bmp.width, bmp.height, face);
        mode = `自动裁剪（外扩 ${Math.round((1 - Math.max(face.w, face.h) / rect.w) * 100)}%）`;
      }
    } else {
      mode = "未检测到人脸，整幅画面兜底";
    }

    // 3) 推理
    const pred = await state.classifier.predict(bmp, rect);

    if (!state.items.includes(it)) {
      bmp.close && bmp.close();
      return;
    }

    // 重新识别同一张（换模型 / 重新上传）时，先把上一次的位图关掉
    if (it.result && it.result.bmp && it.result.bmp.close) it.result.bmp.close();

    it.result = {
      bmp, face, count, rect, mode, detMs, pred,
      w: bmp.width, h: bmp.height,
      totalMs: performance.now() - t0,
    };
    it.status = "done";
  } catch (err) {
    console.error(err);
    it.status = "error";
    it.error = err && err.message ? err.message : String(err);
    toast(`「${it.name}」识别失败：${it.error}`, "bad");
  }
}

async function toBitmap(source) {
  let bmp;
  if (typeof source === "string") {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = source;
    await img.decode();
    bmp = await createImageBitmap(img);
  } else {
    bmp = await createImageBitmap(source);
  }

  // 超大图先等比缩小：检测器对 4000px 的图和 1600px 的图给出同样的框，但慢好几倍
  const side = Math.max(bmp.width, bmp.height);
  if (side > MAX_SIDE) {
    const k = MAX_SIDE / side;
    const small = await createImageBitmap(bmp, {
      resizeWidth: Math.round(bmp.width * k),
      resizeHeight: Math.round(bmp.height * k),
      resizeQuality: "high",
    });
    bmp.close && bmp.close();
    bmp = small;
  }
  return bmp;
}

// ============================================================
// 照片队列渲染
// ============================================================

function createThumb() {
  const el = document.createElement("div");
  el.className = "thumb";
  el.setAttribute("role", "option");
  el.tabIndex = 0;
  el.innerHTML = `
    <img alt="" />
    <span class="thumb-idx"></span>
    <span class="thumb-spin"></span>
    <div class="thumb-tools">
      <button class="tool" type="button" data-act="replace" title="重新上传这一张" aria-label="重新上传这一张">
        <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M13.2 8a5.2 5.2 0 1 1-1.7-3.85"/><path d="M13.4 2.6v3.2h-3.2"/></svg>
      </button>
      <button class="tool" type="button" data-act="remove" title="删除这一张" aria-label="删除这一张">
        <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 4l8 8M12 4l-8 8"/></svg>
      </button>
    </div>
    <span class="thumb-chip"><i></i><span></span><b></b></span>`;
  return el;
}

function updateThumb(el, it, i) {
  const img = el.querySelector("img");
  if (img.dataset.src !== it.src) {
    img.src = it.src;
    img.dataset.src = it.src;
  }
  img.alt = it.name;
  el.dataset.id = it.id;
  el.dataset.status = it.status;
  el.querySelector(".thumb-idx").textContent = pad(i + 1);

  const active = it.id === state.selectedId;
  el.classList.toggle("is-active", active);
  el.setAttribute("aria-selected", String(active));

  const label = el.querySelector(".thumb-chip span");
  const val = el.querySelector(".thumb-chip b");

  if (it.status === "done") {
    const cls = state.classifier;
    const r = it.result;
    const p = r.pred.probs[r.pred.top];
    const emo = emoOf(r);
    el.dataset.emotion = emo;
    label.textContent = emo === "uncertain" ? "不确定" : cls.cn(r.pred.top);
    val.textContent = `${Math.round(p * 100)}%`;
  } else if (it.status === "error") {
    el.dataset.emotion = "angry";
    label.textContent = "识别失败";
    val.textContent = "";
  } else {
    delete el.dataset.emotion;
    label.textContent = it.status === "processing" ? "识别中" : "排队中";
    val.textContent = "";
  }
}

function renderThumbs(scrollIntoView = false) {
  const track = $("#thumbs");
  const alive = new Set();

  state.items.forEach((it, i) => {
    let el = thumbEls.get(it.id);
    if (!el) {
      el = createThumb();
      thumbEls.set(it.id, el);
      track.appendChild(el);
    }
    updateThumb(el, it, i);
    alive.add(it.id);
  });

  for (const [id, el] of thumbEls) {
    if (!alive.has(id)) {
      el.remove();
      thumbEls.delete(id);
    }
  }

  $("#queue-count").textContent = `${state.items.length} 张`;
  updateProgress();

  if (scrollIntoView) {
    const active = thumbEls.get(state.selectedId);
    if (active) active.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "smooth" });
  }
}

function updateProgress() {
  const total = state.items.length;
  const done = state.items.filter((it) => it.status === "done" || it.status === "error").length;
  $("#queue-bar").style.width = total ? `${((done / total) * 100).toFixed(1)}%` : "0%";
}

// ============================================================
// 详情区渲染
// ============================================================

function emoOf(r) {
  const cls = state.classifier;
  return r.pred.probs[r.pred.top] < cls.reject ? "uncertain" : cls.classes[r.pred.top];
}

function renderDetail(animate = false) {
  const it = currentItem();
  if (!it) return;

  if (animate) {
    const bento = $("#bento");
    bento.classList.remove("swap");
    void bento.offsetWidth;
    bento.classList.add("swap");
  }

  const idx = state.items.indexOf(it) + 1;
  $("#v-idx").textContent = `${pad(idx)} / ${pad(state.items.length)}`;
  $("#v-name").textContent = it.name;
  $("#v-prev").disabled = idx <= 1;
  $("#v-next").disabled = idx >= state.items.length;

  const stage = $("#viewer");
  stage.dataset.status = it.status;
  $("#viewer-empty-text").textContent =
    it.status === "error"
      ? `识别失败：${it.error}`
      : it.status === "processing"
      ? "正在找脸、裁脸、推理…"
      : "排队中…";

  const r = it.result;
  if (!r) {
    const failed = it.status === "error";
    $("#viewer-card").dataset.emotion = "uncertain";
    $("#verdict-card").dataset.emotion = "uncertain";
    setWord(failed ? "失败" : "…", failed ? "FAILED" : "WORKING");
    setFace("uncertain");
    $("#verdict-note").textContent = failed
      ? "这张图没能解码或推理，换一张试试。"
      : "模型正在本机运行，稍等一下。";
    setRing(0, false);
    $("#bars").innerHTML = "";
    $("#detail").innerHTML = "";
    $("#overlay").innerHTML = "";
    $("#crop-note").textContent = "—";
    $("#v-dim").textContent = "—";
    resetCanvas($("#cv-orig"));
    resetCanvas($("#cv-crop"));
    return;
  }

  const emo = emoOf(r);
  $("#viewer-card").dataset.emotion = emo;
  $("#verdict-card").dataset.emotion = emo;

  drawViewer(r);
  drawCrop(r);
  renderOverlay(r);
  renderVerdict(r, emo);
  renderBars(r);
  renderMeta(r);
  $("#v-dim").textContent = `${r.w} × ${r.h}`;
  $("#crop-note").textContent = r.mode;
}

function resetCanvas(cv) {
  cv.width = cv.width; // 赋值即清空
  cv.style.width = "";
}

// 队列清空后把详情区也复位，免得下次打开还留着上一张的结论
function resetDetail() {
  $("#v-idx").textContent = "01 / 01";
  $("#v-name").textContent = "—";
  $("#v-dim").textContent = "—";
  $("#v-prev").disabled = true;
  $("#v-next").disabled = true;
  $("#viewer").dataset.status = "queued";
  $("#viewer-empty-text").textContent = "还没有照片";
  $("#viewer-card").dataset.emotion = "uncertain";
  $("#verdict-card").dataset.emotion = "uncertain";
  setWord("—", "");
  setFace("uncertain");
  $("#verdict-note").textContent = "";
  setRing(0, false);
  $("#bars").innerHTML = "";
  $("#detail").innerHTML = "";
  $("#overlay").innerHTML = "";
  $("#crop-note").textContent = "—";
  resetCanvas($("#cv-orig"));
  resetCanvas($("#cv-crop"));
}

function drawViewer(r) {
  const cv = $("#cv-orig");
  const k = Math.min(1, 1400 / r.w);
  cv.width = Math.round(r.w * k);
  cv.height = Math.round(r.h * k);
  const ctx = cv.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(r.bmp, 0, 0, cv.width, cv.height);
  layoutViewer(r);
}

// 让图在卡片里等比显示：既不超出宽度，也不至于把页面撑得太高
function layoutViewer(r) {
  const cv = $("#cv-orig");
  const avail = $("#viewer").clientWidth - 36;
  if (avail <= 0) return;
  const maxH = Math.max(300, Math.min(600, window.innerHeight * 0.6));
  const k = Math.min(avail / r.w, maxH / r.h);
  cv.style.width = `${Math.max(160, Math.round(r.w * k))}px`;
}

function drawCrop(r) {
  const cv = $("#cv-crop");
  const size = state.classifier.size;
  cv.width = size;
  cv.height = size;
  const ctx = cv.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(r.bmp, r.rect.x, r.rect.y, r.rect.w, r.rect.h, 0, 0, size, size);
}

// 检测框用 SVG 叠在画布上：这样框可以「画出来」，而不是一次性贴上去
function renderOverlay(r) {
  const cv = $("#cv-orig");
  const svg = $("#overlay");
  const W = cv.clientWidth;
  const H = cv.clientHeight;
  if (!W || !H) {
    svg.innerHTML = "";
    return;
  }
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const k = W / r.w;
  const f = (v) => (v * k).toFixed(1);

  let html = "";

  // 实际送去推理的方脸（虚线）
  const c = r.rect;
  html += `<rect class="ov-crop" x="${f(c.x)}" y="${f(c.y)}" width="${f(c.w)}" height="${f(c.h)}" rx="4" />`;
  if (c.w < r.w * 0.98) {
    html += `<text class="ov-label" x="${(c.x * k + 9).toFixed(1)}" y="${(c.y * k + 19).toFixed(1)}">224²</text>`;
  }

  // 检测到的人脸（四角准星）
  if (r.face) {
    const x = r.face.x * k;
    const y = r.face.y * k;
    const w = r.face.w * k;
    const h = r.face.h * k;
    const L = Math.max(9, Math.min(26, Math.min(w, h) * 0.22));
    const corners = [
      `M${x} ${y + L}V${y}H${x + L}`,
      `M${x + w - L} ${y}H${x + w}V${y + L}`,
      `M${x + w} ${y + h - L}V${y + h}H${x + w - L}`,
      `M${x + L} ${y + h}H${x}V${y + h - L}`,
    ];
    corners.forEach((d, i) => {
      html += `<path class="ov-face" d="${d}" pathLength="1" style="--d:${i}" />`;
    });
  }

  svg.innerHTML = html;
}

function setWord(cn, en) {
  const v = $("#verdict");
  v.textContent = cn;
  v.style.animation = "none";
  void v.offsetWidth;
  v.style.animation = "";
  $("#verdict-en").textContent = en;
}

function setFace(emo) {
  const el = $("#face");
  el.innerHTML = faceSvg(emo);
  el.style.animation = "none";
  void el.offsetWidth;
  el.style.animation = "";
}

function renderVerdict(r, emo) {
  const cls = state.classifier;
  const top = r.pred.top;
  const p = r.pred.probs[top];
  const rejected = emo === "uncertain";

  setWord(rejected ? "不确定" : cls.cn(top), rejected ? "UNCERTAIN" : cls.classes[top].toUpperCase());
  setFace(emo);
  $("#verdict-note").textContent = rejected
    ? `最高概率只有 ${(p * 100).toFixed(1)}%，低于拒识阈值 ${(cls.reject * 100).toFixed(0)}%。可能是侧脸、遮挡，或者这张脸并不属于这四类。`
    : `置信度 ${(p * 100).toFixed(1)}%，高于拒识阈值 ${(cls.reject * 100).toFixed(0)}%。`;
  setRing(p, true);
}

function setRing(p, animate) {
  const fg = $("#ring-fg");
  fg.style.transition = animate ? "" : "none";
  fg.style.strokeDashoffset = String(100 - p * 100);
  countUp($("#ring-num"), p * 100, animate ? 950 : 0, "");
}

function renderBars(r) {
  const cls = state.classifier;
  const order = r.pred.probs
    .map((_, i) => i)
    .sort((a, b) => r.pred.probs[b] - r.pred.probs[a]);

  $("#bars").innerHTML = order
    .map((i, n) => {
      const p = r.pred.probs[i];
      return `<div class="bar-row ${i === r.pred.top ? "is-top" : ""}" data-emotion="${cls.classes[i]}">
        <span class="bar-name">${cls.cn(i)}<small>${cls.classes[i].toUpperCase()}</small></span>
        <span class="bar-track"><span class="bar-fill" style="--w:${(p * 100).toFixed(1)}%;--d:${n * 70}ms"></span></span>
        <span class="bar-val" data-v="0">0.0%</span>
      </div>`;
    })
    .join("");

  order.forEach((i, n) => {
    const el = $("#bars").children[n].querySelector(".bar-val");
    countUp(el, r.pred.probs[i] * 100, 900 + n * 70, "%");
  });
}

function renderMeta(r) {
  const rows = [
    ["人脸数量", r.count ? `${r.count} 张` : "未检出"],
    ["检测置信度", r.face ? r.face.score.toFixed(3) : "—"],
    ["裁剪方式", r.mode],
    ["裁剪区域", `${r.rect.w}×${r.rect.h}（原图 ${r.w}×${r.h}）`],
    ["检测耗时", `${r.detMs.toFixed(0)} ms`],
    ["推理耗时", `${r.pred.ms.toFixed(1)} ms`],
    ["总耗时", `${r.totalMs.toFixed(0)} ms`],
  ];
  $("#detail").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
}

// ============================================================
// 批次概览
// ============================================================

function renderSummary() {
  const cls = state.classifier;
  const done = state.items.filter((it) => it.status === "done");
  const n = done.length;

  $("#sum-tag").textContent = `${n} / ${state.items.length} 张`;

  const buckets = { angry: 0, happy: 0, sad: 0, surprised: 0, uncertain: 0 };
  let conf = 0;
  let ms = 0;
  let faces = 0;
  for (const it of done) {
    const r = it.result;
    buckets[emoOf(r)]++;
    conf += r.pred.probs[r.pred.top];
    ms += r.totalMs;
    if (r.face) faces++;
  }

  const keys = Object.keys(buckets);
  $("#sum-stack").innerHTML = keys
    .filter((k) => buckets[k])
    .map((k, i) => `<i data-emotion="${k}" style="--w:${((buckets[k] / Math.max(1, n)) * 100).toFixed(2)}%;--d:${i * 80}ms"></i>`)
    .join("");

  $("#sum-legend").innerHTML = keys
    .map((k) => {
      const name = k === "uncertain" ? "不确定" : cls.cn(cls.classes.indexOf(k));
      return `<div class="sum-item" data-emotion="${k}"><i></i>${name}<b>${buckets[k]}</b></div>`;
    })
    .join("");

  const stats = [
    ["平均置信度", n ? `${((conf / n) * 100).toFixed(1)}<small>%</small>` : "—"],
    ["平均耗时", n ? `${(ms / n).toFixed(0)}<small>ms</small>` : "—"],
    ["检出人脸", n ? `${faces}<small> / ${n}</small>` : "—"],
  ];
  $("#sum-stats").innerHTML = stats
    .map(([k, v]) => `<div class="stat"><span>${k}</span><b>${v}</b></div>`)
    .join("");

  // 有结果（含失败的）才能导出
  const canExport = state.items.some((it) => it.status === "done" || it.status === "error");
  $("#btn-export").disabled = !canExport;
  $("#btn-export-pdf").disabled = !canExport;
}

// ============================================================
// 导出识别结果（CSV，Excel 直接打开）
// ============================================================

function csvCell(v) {
  const s = String(v ?? "");
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function exportResults() {
  const cls = state.classifier;
  if (!cls) return;

  const rows = state.items.filter((it) => it.status === "done" || it.status === "error");
  if (!rows.length) {
    toast("还没有可导出的结果。", "bad");
    return;
  }

  const head = [
    "序号", "文件名", "识别结果", "置信度(%)",
    ...cls.classes.map((_, i) => `${cls.cn(i)}(%)`),
    "备注", "人脸数量", "检测置信度", "裁剪方式", "原图尺寸",
    "检测耗时(ms)", "推理耗时(ms)", "总耗时(ms)", "模型",
  ];

  const lines = rows.map((it, n) => {
    const r = it.result;
    const base = [n + 1, it.name];
    if (!r) {
      return [...base, "识别失败", "", ...cls.classes.map(() => ""),
        it.error || "", "", "", "", "", "", "", "", cls.label];
    }
    const pct = (v) => (v * 100).toFixed(2);
    return [
      ...base,
      emoOf(r) === "uncertain" ? "不确定" : cls.cn(r.pred.top),
      pct(r.pred.probs[r.pred.top]),
      ...r.pred.probs.map(pct),
      emoOf(r) === "uncertain" ? `低于拒识阈值 ${(cls.reject * 100).toFixed(0)}%` : "",
      r.count,
      r.face ? r.face.score.toFixed(3) : "",
      r.mode,
      `${r.w}×${r.h}`,
      r.detMs.toFixed(0),
      r.pred.ms.toFixed(1),
      r.totalMs.toFixed(0),
      cls.label,
    ];
  });

  // 加 BOM：不然 Excel 打开中文是乱码
  const csv = "\uFEFF" + [head, ...lines].map((row) => row.map(csvCell).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const now = new Date();
  const a = document.createElement("a");
  a.href = url;
  a.download = `表情识别结果_${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_${pad(now.getHours())}${pad(now.getMinutes())}.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);

  toast(`已导出 ${rows.length} 条识别结果。`, "info");
}

// ============================================================
// 导出识别报告（带图片，打印后另存为 PDF）
//
// 不引第三方 PDF 库：把原图（带检测框）、送进模型的方脸、概率条
// 铺成一张 A4 报告，中文用系统字体；点「打印」后在系统对话框里
// 选「另存为 PDF / Microsoft Print to PDF」即可存成 PDF。
// ============================================================

const EMO_HEX = { angry: "#e5484d", happy: "#f0a020", sad: "#3b7bf0", surprised: "#8b5cf6" };

function escHtml(s) {
  return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

// 原图 + 人脸框 + 裁剪区，缩到 maxW 宽
function photoDataURL(r, maxW) {
  const k = Math.min(1, maxW / r.w);
  const w = Math.max(1, Math.round(r.w * k));
  const h = Math.max(1, Math.round(r.h * k));
  const cv = document.createElement("canvas");
  cv.width = w;
  cv.height = h;
  const ctx = cv.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(r.bmp, 0, 0, w, h);

  const lw = Math.max(1.5, w * 0.005);
  ctx.lineWidth = lw;
  ctx.strokeStyle = "rgba(27, 26, 23, .85)";
  if (r.face) ctx.strokeRect(r.face.x * k, r.face.y * k, r.face.w * k, r.face.h * k);
  if (r.rect.w < r.w * 0.99 || r.rect.h < r.h * 0.99) {
    ctx.setLineDash([lw * 3, lw * 2]);
    ctx.strokeRect(r.rect.x * k, r.rect.y * k, r.rect.w * k, r.rect.h * k);
    ctx.setLineDash([]);
  }
  return cv.toDataURL("image/jpeg", 0.86);
}

// 真正送进模型的 224 方脸
function faceDataURL(r) {
  const size = 224;
  const cv = document.createElement("canvas");
  cv.width = size;
  cv.height = size;
  const ctx = cv.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(r.bmp, r.rect.x, r.rect.y, r.rect.w, r.rect.h, 0, 0, size, size);
  return cv.toDataURL("image/jpeg", 0.9);
}

// 识别失败的条目没有位图，退回原图地址
function srcDataURL(src, maxW) {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      try {
        const k = Math.min(1, maxW / img.naturalWidth);
        const cv = document.createElement("canvas");
        cv.width = Math.max(1, Math.round(img.naturalWidth * k));
        cv.height = Math.max(1, Math.round(img.naturalHeight * k));
        cv.getContext("2d").drawImage(img, 0, 0, cv.width, cv.height);
        resolve(cv.toDataURL("image/jpeg", 0.86));
      } catch {
        resolve("");
      }
    };
    img.onerror = () => resolve("");
    img.src = new URL(src, location.href).href;
  });
}

function reportCardHtml(it, n, photo, face) {
  const cls = state.classifier;
  const r = it.result;
  const head = `<div class="rp-cardhead"><span>${pad(n)}</span><h2>${escHtml(it.name)}</h2></div>`;

  if (!r) {
    return `<article class="rp-card">${head}
      <p class="rp-fail">识别失败：${escHtml(it.error || "未知原因")}</p>
      ${photo ? `<img class="rp-photo-wide" src="${photo}" alt="">` : ""}
    </article>`;
  }

  const emo = emoOf(r);
  const p = r.pred.probs;
  const bars = cls.classes
    .map((c, i) => {
      const w = Math.max(1.5, p[i] * 100);
      return `<div class="rp-bar${i === r.pred.top ? " is-top" : ""}" style="--c:${EMO_HEX[c] || "#4f4c45"}">
        <span>${escHtml(cls.cn(i))}</span><i><b style="width:${w.toFixed(1)}%"></b></i><em>${(p[i] * 100).toFixed(1)}%</em>
      </div>`;
    })
    .join("");

  return `<article class="rp-card">${head}
    <div class="rp-row">
      <figure class="rp-photo"><img src="${photo}" alt=""><figcaption>原图 ${r.w} × ${r.h}（实线人脸 / 虚线裁剪）</figcaption></figure>
      <figure class="rp-face"><img src="${face}" alt=""><figcaption>输入 224 × 224</figcaption></figure>
      <div class="rp-verdict">
        <p class="rp-emo" style="--c:${EMO_HEX[cls.classes[r.pred.top]]}">${emo === "uncertain" ? "不确定" : escHtml(cls.cn(r.pred.top))}</p>
        <p class="rp-conf">最高类置信度 ${(p[r.pred.top] * 100).toFixed(1)}%${emo === "uncertain" ? ` · 低于拒识阈值 ${(cls.reject * 100).toFixed(0)}%` : ""}</p>
        <div class="rp-bars">${bars}</div>
      </div>
    </div>
    <dl class="rp-meta">
      <div><dt>人脸</dt><dd>${r.count} 张${r.face ? ` · 检测置信度 ${(r.face.score * 100).toFixed(0)}%` : " · 未检测到"}</dd></div>
      <div><dt>裁剪</dt><dd>${escHtml(r.mode)}</dd></div>
      <div><dt>检测耗时</dt><dd>${r.detMs.toFixed(0)} ms</dd></div>
      <div><dt>推理耗时</dt><dd>${r.pred.ms.toFixed(1)} ms</dd></div>
    </dl>
  </article>`;
}

async function exportReport() {
  const cls = state.classifier;
  if (!cls) return;

  const rows = state.items.filter((it) => it.status === "done" || it.status === "error");
  if (!rows.length) {
    toast("还没有可导出的结果。", "bad");
    return;
  }

  // 不再新开窗口：浏览器会把 window.open 当成弹窗拦掉，改用隐藏 iframe 直接打印
  toast("正在生成报告…", "info");

  // 逐张把图片转成 dataURL（要一两秒，图片多时更久）
  const cards = [];
  for (let i = 0; i < rows.length; i++) {
    const it = rows[i];
    const r = it.result;
    let photo = "";
    let face = "";
    if (r && r.bmp) {
      photo = photoDataURL(r, 760);
      face = faceDataURL(r);
    } else {
      photo = await srcDataURL(it.src, 760);
    }
    cards.push(reportCardHtml(it, i + 1, photo, face));
  }

  const ok = rows.filter((it) => it.result);
  const counts = { angry: 0, happy: 0, sad: 0, surprised: 0, uncertain: 0 };
  let confSum = 0;
  let msSum = 0;
  for (const it of ok) {
    counts[emoOf(it.result)]++;
    confSum += it.result.pred.probs[it.result.pred.top];
    msSum += it.result.totalMs;
  }

  const nums = [
    ["生气", counts.angry],
    ["高兴", counts.happy],
    ["悲伤", counts.sad],
    ["惊讶", counts.surprised],
  ];
  if (counts.uncertain) nums.push(["不确定", counts.uncertain]);
  const summary = nums
    .map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`)
    .join("");
  const avgConf = ok.length ? ((confSum / ok.length) * 100).toFixed(1) : "—";
  const avgMs = ok.length ? (msSum / ok.length).toFixed(0) : "—";

  const now = new Date();
  const when = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())} ${pad(now.getHours())}:${pad(now.getMinutes())}`;

  const html = `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>表情识别报告 · ${when}</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 10mm 0; background: #fff; color: #1b1a17;
    font: 12px/1.65 -apple-system, "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
    -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  .wrap { width: 186mm; margin: 0 auto; }
  header.hd { padding-bottom: 5mm; border-bottom: 2px solid #1b1a17; }
  .kicker { margin: 0 0 3mm; font: 500 9px/1 ui-monospace, monospace; letter-spacing: .26em; color: #8b877d; }
  h1 { margin: 0; font-size: 23px; letter-spacing: .02em; }
  .sub { margin: 2.5mm 0 0; font-size: 11.5px; color: #4f4c45; }
  .sum { display: flex; gap: 4mm; margin: 5mm 0 6mm; }
  .sum div { flex: 1 1 0; padding: 3mm 4mm; border: 1px solid rgba(27,26,23,.12); border-radius: 3mm; }
  .sum span { display: block; font-size: 10px; color: #8b877d; }
  .sum b { font-size: 17px; }
  .rp-card { padding: 5mm; margin-bottom: 5mm; border: 1px solid rgba(27,26,23,.14); border-radius: 3mm;
    break-inside: avoid; page-break-inside: avoid; }
  .rp-cardhead { display: flex; align-items: baseline; gap: 3mm; margin-bottom: 3.5mm; }
  .rp-cardhead span { font: 500 11px/1 ui-monospace, monospace; color: #8b877d; }
  .rp-cardhead h2 { margin: 0; font-size: 13px; font-weight: 600; word-break: break-all; }
  .rp-row { display: flex; gap: 4mm; align-items: flex-start; }
  figure { margin: 0; }
  .rp-photo img { display: block; max-width: 84mm; max-height: 50mm; border: 1px solid rgba(27,26,23,.12); border-radius: 2mm; }
  .rp-face img { display: block; width: 28mm; height: 28mm; border: 1px solid rgba(27,26,23,.12); border-radius: 2mm; }
  figcaption { margin-top: 1.5mm; font-size: 9.5px; color: #8b877d; }
  .rp-verdict { flex: 1 1 auto; min-width: 58mm; }
  .rp-emo { margin: 0; font-size: 21px; font-weight: 700; color: var(--c); }
  .rp-conf { margin: 1mm 0 2.5mm; font-size: 10px; color: #8b877d; }
  .rp-bar { display: grid; grid-template-columns: 11mm 1fr 13mm; gap: 2mm; align-items: center;
    margin-bottom: 1.2mm; font-size: 10.5px; }
  .rp-bar i { display: block; height: 2.4mm; border-radius: 999px; background: rgba(27,26,23,.07); overflow: hidden; }
  .rp-bar i b { display: block; height: 100%; background: var(--c); border-radius: 999px; }
  .rp-bar em { font-style: normal; text-align: right; color: #4f4c45; }
  .rp-bar.is-top { font-weight: 700; }
  .rp-meta { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1mm 6mm;
    margin: 4mm 0 0; padding-top: 3mm; border-top: 1px solid rgba(27,26,23,.1); font-size: 10.5px; }
  .rp-meta div { display: flex; gap: 2mm; }
  .rp-meta dt { color: #8b877d; white-space: nowrap; }
  .rp-meta dd { margin: 0; }
  .rp-fail { margin: 0 0 3mm; font-weight: 600; color: #e5484d; }
  .rp-photo-wide { max-width: 100%; max-height: 55mm; border-radius: 2mm; }
  footer.ft { display: flex; justify-content: space-between; margin-top: 6mm; padding-top: 3mm;
    border-top: 1px solid rgba(27,26,23,.14); font-size: 9.5px; color: #8b877d; }
  @page { size: A4; margin: 12mm; }
  @media print {
    body { padding: 0; }
    .wrap { width: auto; }
  }
</style></head><body><div class="wrap">
  <header class="hd">
    <p class="kicker">EXPRESSION LAB · 识别报告</p>
    <h1>表情识别报告</h1>
    <p class="sub">${when} · ${escHtml(cls.label)} · ${String(cls.meta.arch).toUpperCase()} · 共 ${rows.length} 张</p>
  </header>
  <section class="sum">${summary}
    <div><span>平均置信度</span><b>${avgConf}%</b></div>
    <div><span>平均耗时</span><b>${avgMs} ms</b></div>
  </section>
  ${cards.join("")}
  <footer class="ft"><span>生气 / 高兴 / 悲伤 / 惊讶 四类 · 置信度取 softmax 最大值</span><span>${when}</span></footer>
</div></body></html>`;

  await printHtml(html, `表情识别报告_${when.replace(/[: ]/g, "-")}`);
  toast("报告已生成，在打印窗口里选「另存为 PDF」即可保存。", "info");
}

// 用隐藏 iframe 承载报告再打印：
// 不依赖 window.open，弹窗拦截再严也挡不住；打印完 iframe 留着，下次导出时替换
let reportFrame = null;

function printHtml(html, filename) {
  if (reportFrame) reportFrame.remove();
  const f = document.createElement("iframe");
  f.setAttribute("aria-hidden", "true");
  f.style.cssText =
    "position:fixed;top:0;left:0;width:210mm;height:297mm;border:0;opacity:0;pointer-events:none;z-index:-1";
  document.body.appendChild(f);
  reportFrame = f;

  const doc = f.contentDocument;
  doc.open();
  doc.write(html);
  doc.close();

  return new Promise((resolve) => {
    const imgs = [...doc.images];
    const ready = imgs.map((im) =>
      im.complete ? Promise.resolve() : new Promise((ok) => { im.onload = im.onerror = ok; })
    );
    Promise.all(ready).then(() => {
      // 报告标题临时顶上去，打印预览的默认文件名才是它
      const oldTitle = document.title;
      document.title = filename;
      setTimeout(() => {
        try {
          f.contentWindow.focus();
          f.contentWindow.print();
        } catch (e) {
          console.error(e);
        }
        document.title = oldTitle;
        resolve();
      }, 180);
    });
  });
}

// ============================================================
// 拍照识别
// ============================================================

const cam = { stream: null, devices: [], index: 0, mirror: true, shot: null, shotUrl: null };

function openCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast("当前环境不支持摄像头（需要通过 localhost 或 https 打开）。", "bad");
    return;
  }
  $("#cam").hidden = false;
  document.body.classList.add("is-locked");
  showLive();
  startStream();
}

function closeCamera() {
  stopStream();
  if (cam.shotUrl) {
    URL.revokeObjectURL(cam.shotUrl);
    cam.shotUrl = null;
  }
  cam.shot = null;
  $("#cam").hidden = true;
  document.body.classList.remove("is-locked");
}

function stopStream() {
  if (cam.stream) {
    cam.stream.getTracks().forEach((t) => t.stop());
    cam.stream = null;
  }
  $("#cam-video").srcObject = null;
}

async function startStream(deviceId) {
  const video = $("#cam-video");
  setCamHint("正在启动摄像头…", true);
  $("#cam-shutter").disabled = true;
  try {
    const videoConstraints = deviceId
      ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 960 } }
      : { facingMode: { ideal: "user" }, width: { ideal: 1280 }, height: { ideal: 960 } };

    const stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
    cam.stream = stream;
    video.srcObject = stream;
    await video.play();

    // 前置摄像头镜像显示，拍照时也要跟着翻转，否则存下来的图和看到的是反的
    const track = stream.getVideoTracks()[0];
    const settings = track.getSettings ? track.getSettings() : {};
    cam.mirror = settings.facingMode ? settings.facingMode === "user" : !deviceId;
    video.style.transform = cam.mirror ? "scaleX(-1)" : "";

    setCamHint("", false);
    $("#cam-shutter").disabled = false;

    const list = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    cam.devices = list;
    cam.index = Math.max(0, list.findIndex((d) => d.deviceId === settings.deviceId));
    $("#cam-switch").hidden = list.length < 2;
  } catch (err) {
    console.error(err);
    setCamHint(camErrorText(err), true, true);
  }
}

function camErrorText(err) {
  const name = err && err.name;
  if (name === "NotAllowedError" || name === "SecurityError") {
    return "没有拿到摄像头权限。请在浏览器地址栏允许访问摄像头后重试。";
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") return "没有找到可用的摄像头。";
  if (name === "NotReadableError") return "摄像头被其他程序占用了，关掉它再试一次。";
  return `摄像头启动失败：${err && err.message ? err.message : err}`;
}

function setCamHint(text, show, isError = false) {
  const hint = $("#cam-hint");
  hint.hidden = !show;
  hint.querySelector(".spinner").style.display = isError ? "none" : "";
  $("#cam-hint-text").textContent = text;
}

function showLive() {
  $("#cam-video").hidden = false;
  $("#cam-shot").hidden = true;
  $("#cam-guide").hidden = false;
  $("#cam-shutter").hidden = false;
  $("#cam-retake").hidden = true;
  $("#cam-use").hidden = true;
}

function showShot(url) {
  const img = $("#cam-shot");
  img.src = url;
  img.hidden = false;
  $("#cam-video").hidden = true;
  $("#cam-guide").hidden = true;
  $("#cam-shutter").hidden = true;
  $("#cam-retake").hidden = false;
  $("#cam-use").hidden = false;
}

function takeShot() {
  const video = $("#cam-video");
  if (!video.videoWidth) return;
  const cv = document.createElement("canvas");
  cv.width = video.videoWidth;
  cv.height = video.videoHeight;
  const ctx = cv.getContext("2d");
  if (cam.mirror) {
    ctx.translate(cv.width, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(video, 0, 0);

  cv.toBlob(
    (blob) => {
      if (!blob) {
        toast("拍照失败，再试一次。", "bad");
        return;
      }
      if (cam.shotUrl) URL.revokeObjectURL(cam.shotUrl);
      cam.shot = blob;
      cam.shotUrl = URL.createObjectURL(blob);
      showShot(cam.shotUrl);
    },
    "image/jpeg",
    0.92
  );
}

function useShot() {
  if (!cam.shot) return;
  const stamp = new Date().toTimeString().slice(0, 8).replace(/:/g, "");
  const file = new File([cam.shot], `拍照_${stamp}.jpg`, { type: "image/jpeg" });
  closeCamera();
  addFiles([file], { selectLast: true });
}

function switchCam() {
  if (cam.devices.length < 2) return;
  cam.index = (cam.index + 1) % cam.devices.length;
  startStream(cam.devices[cam.index].deviceId);
}

// ============================================================
// 小工具
// ============================================================

function countUp(el, to, dur = 800, suffix = "%") {
  const from = Number(el.dataset.v || 0);
  el.dataset.v = String(to);
  if (el._raf) cancelAnimationFrame(el._raf);
  if (!dur) {
    el.textContent = `${to.toFixed(1)}${suffix}`;
    return;
  }
  const t0 = performance.now();
  const tick = (now) => {
    const t = Math.max(0, Math.min(1, (now - t0) / dur));
    const e = 1 - Math.pow(1 - t, 3);
    el.textContent = `${(from + (to - from) * e).toFixed(1)}${suffix}`;
    if (t < 1) el._raf = requestAnimationFrame(tick);
  };
  el._raf = requestAnimationFrame(tick);
}

function toast(msg, kind = "info") {
  const el = document.createElement("div");
  el.className = `toast toast-${kind}`;
  el.textContent = msg;
  $("#toasts").appendChild(el);
  setTimeout(() => {
    el.classList.add("out");
    setTimeout(() => el.remove(), 320);
  }, 3800);
}

const waitFor = (fn, timeout = 120000) =>
  new Promise((resolve) => {
    const t0 = performance.now();
    const tick = () => {
      if (fn() || performance.now() - t0 > timeout) resolve();
      else setTimeout(tick, 120);
    };
    tick();
  });

// ============================================================
// 事件绑定
// ============================================================

function openPicker(replaceId = null) {
  state.replaceId = replaceId;
  $("#file").click();
}

// 文件选择器藏在 #drop 里，它自己的 click 会冒泡上来 —— 必须拦住，
// 否则「重新上传」刚记下的目标会被这里冲掉
$("#file").addEventListener("click", (e) => e.stopPropagation());

$("#drop").addEventListener("click", (e) => {
  if (e.target.id === "file") return;
  openPicker(null);
});
$("#drop").addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  e.preventDefault();
  openPicker(null);
});

$("#file").addEventListener("change", (e) => {
  const files = Array.from(e.target.files || []);
  const replaceId = state.replaceId;
  state.replaceId = null;
  e.target.value = "";
  if (files.length) addFiles(files, { replaceId });
});

$("#btn-start").addEventListener("click", () => {
  $("#app").scrollIntoView({ behavior: "smooth", block: "start" });
});

$("#btn-add").addEventListener("click", () => openPicker(null));
$("#btn-clear").addEventListener("click", clearAll);
$("#btn-export").addEventListener("click", exportResults);
$("#btn-export-pdf").addEventListener("click", exportReport);

// 模型切换：点哪个就换哪个，队列里的图会用新模型重跑
$("#modelbar").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-model]");
  if (btn) switchModel(btn.dataset.model);
});
$("#v-prev").addEventListener("click", () => step(-1));
$("#v-next").addEventListener("click", () => step(1));
$("#v-replace").addEventListener("click", () => {
  const it = currentItem();
  if (it) openPicker(it.id);
});
$("#v-delete").addEventListener("click", () => {
  const it = currentItem();
  if (it) removeItem(it.id);
});

$("#samples").addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (!chip) return;
  const src = chip.dataset.src;
  if (src === "all") {
    document
      .querySelectorAll("#samples .chip[data-src]:not([data-src='all'])")
      .forEach((c) => addSample(c.dataset.src));
  } else {
    addSample(src);
  }
});

// 缩略图：点图切换，点按钮删除 / 重新上传
$("#thumbs").addEventListener("click", (e) => {
  const el = e.target.closest(".thumb");
  if (!el) return;
  const id = el.dataset.id;
  const tool = e.target.closest(".tool");
  if (!tool) {
    select(id);
    return;
  }
  if (tool.dataset.act === "remove") removeItem(id);
  else openPicker(id);
});

$("#thumbs").addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  if (e.target.closest(".tool")) return;
  const el = e.target.closest(".thumb");
  if (!el) return;
  e.preventDefault();
  select(el.dataset.id);
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("#cam").hidden) {
    closeCamera();
    return;
  }
  if (!$("#cam").hidden) return;
  if (e.target.closest("input, textarea, select")) return;
  if (!state.items.length) return;
  if (e.key === "ArrowLeft") step(-1);
  else if (e.key === "ArrowRight") step(1);
});

// 拍照
$("#shoot").addEventListener("click", openCamera);
$("#shoot").addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  e.preventDefault();
  openCamera();
});
$("#btn-shoot").addEventListener("click", openCamera);
document.querySelectorAll("[data-cam-close]").forEach((el) => el.addEventListener("click", closeCamera));
$("#cam-shutter").addEventListener("click", takeShot);
$("#cam-retake").addEventListener("click", showLive);
$("#cam-use").addEventListener("click", useShot);
$("#cam-switch").addEventListener("click", switchCam);

// 拖拽：整页都能接，拖进来时给出全屏提示
let dragDepth = 0;
const hasFiles = (e) => Array.from((e.dataTransfer && e.dataTransfer.types) || []).includes("Files");
const setVeil = (on) => {
  $("#veil").classList.toggle("is-on", on);
  $("#drop").classList.toggle("is-over", on);
};

window.addEventListener("dragenter", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth++;
  setVeil(true);
});

window.addEventListener("dragover", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = "copy";
});

window.addEventListener("dragleave", (e) => {
  if (!hasFiles(e)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) setVeil(false);
});

window.addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  setVeil(false);
  addFiles(e.dataTransfer.files);
});

// 窗口尺寸变化时重新摆图、重画框
new ResizeObserver(() => {
  const it = currentItem();
  if (!it || !it.result) return;
  layoutViewer(it.result);
  renderOverlay(it.result);
}).observe($("#viewer"));

// ============================================================
// 自检（?selftest=1）：跑完 4 个样例，结果写进 window.__selftest
// ============================================================

// 期望值是按默认的 team 模型写的（这 4 张就在它的 test 集里）；换成 AffectNet 模型时不作数
const SELFTEST = [
  { src: "./samples/team/angry.jpg", expect: "angry", note: "小组数据集·生气" },
  { src: "./samples/team/happy.jpg", expect: "happy", note: "小组数据集·高兴" },
  { src: "./samples/team/sad.jpg", expect: "sad", note: "小组数据集·悲伤" },
  { src: "./samples/team/surprised.jpg", expect: "surprised", note: "小组数据集·惊讶" },
  { src: "./samples/selfie_01.jpg", expect: null, note: "自拍·未裁剪" },
  { src: "./samples/selfie_02.jpg", expect: null, note: "自拍·未裁剪 2" },
];

async function runSelftest() {
  for (const s of SELFTEST) {
    const it = makeItem(s.note, s.src, s.src);
    it.note = s.note;
    it.expect = s.expect;
    state.items.push(it);
  }
  if (!state.selectedId) state.selectedId = state.items[0].id;
  afterListChange();

  await waitFor(() => state.items.every((it) => it.status === "done" || it.status === "error"));

  const cls = state.classifier;
  const rows = state.items.map((it) => {
    const r = it.result;
    if (!r) {
      return {
        note: it.note, count: 0, face_score: null, mode: "失败", top: "",
        prob: 0, probs: [], rect: null,
        ms: { detect: 0, infer: 0, total: 0 },
        ok: it.expect === null ? null : false,
      };
    }
    const top = cls.classes[r.pred.top];
    return {
      note: it.note,
      count: r.count,
      face_score: r.face ? r.face.score : null,
      mode: r.mode,
      top,
      prob: r.pred.probs[r.pred.top],
      probs: r.pred.probs,
      rect: r.rect,
      ms: { detect: r.detMs, infer: r.pred.ms, total: r.totalMs },
      ok: it.expect === null ? null : top === it.expect,
    };
  });

  window.__selftest = rows;
  const checked = rows.filter((r) => r.ok !== null);
  const passed = checked.filter((r) => r.ok).length;
  document.title = passed === checked.length ? "SELFTEST PASS" : "SELFTEST FAIL";
  toast(`自检完成：带期望值的 ${checked.length} 张，通过 ${passed} 张。`, passed === checked.length ? "info" : "bad");
}

// ============================================================
// 首屏与阅读动效：数据条数字滚动、流程图逐段点亮、滚动渐入
// 三样都尊重 prefers-reduced-motion：用户关了动效就直接给最终状态
// ============================================================

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const hasIO = "IntersectionObserver" in window;

// 数字从 0 涨到目标值；decimals 决定小数位（1072 → 0 位，94.6 → 1 位）
function rollNumber(el, to, decimals, dur) {
  if (el._raf) cancelAnimationFrame(el._raf);
  const t0 = performance.now();
  const tick = (now) => {
    const t = Math.max(0, Math.min(1, (now - t0) / dur));
    const e = 1 - Math.pow(1 - t, 3);
    el.textContent = (to * e).toFixed(decimals);
    if (t < 1) el._raf = requestAnimationFrame(tick);
  };
  el._raf = requestAnimationFrame(tick);
}

// 首屏数据条：进入视口后四个数字依次滚上去
function initHeroStats() {
  const wrap = $("#hero-stats");
  if (!wrap) return;
  const nums = [...wrap.querySelectorAll("[data-count]")];
  if (!nums.length) return;

  const run = () => {
    nums.forEach((el, i) => {
      const to = Number(el.dataset.count);
      const dec = Number(el.dataset.decimals || 0);
      if (reduceMotion) {
        el.textContent = to.toFixed(dec);
        return;
      }
      el.textContent = (0).toFixed(dec);
      setTimeout(() => rollNumber(el, to, dec, 1100), 120 + i * 130);
    });
  };

  if (reduceMotion || !hasIO) {
    run();
    return;
  }
  const io = new IntersectionObserver((entries) => {
    if (!entries.some((e) => e.isIntersecting)) return;
    io.disconnect();
    run();
  }, { threshold: 0.3 });
  io.observe(wrap);
}

// 流程图：进入视口后从左到右逐段点亮
function initPipeline() {
  const fig = $("#pipeline");
  if (!fig) return;
  const steps = [...fig.querySelectorAll(".pipe-step")];
  if (!steps.length || reduceMotion || !hasIO) return;

  fig.classList.add("is-armed"); // 先全部调暗，滚动到再点亮
  const io = new IntersectionObserver((entries) => {
    if (!entries.some((e) => e.isIntersecting)) return;
    io.disconnect();
    steps.forEach((s, i) => setTimeout(() => s.classList.add("is-lit"), 160 + i * 150));
  }, { threshold: 0.35 });
  io.observe(fig);
}

// 滚动渐入：区块进入视口时淡入上移
function initReveal() {
  const targets = [
    ...document.querySelectorAll(".modelbar, .uploader, .board, .info-head, .info-block, .foot"),
  ];
  if (!targets.length || reduceMotion || !hasIO) return;

  document.documentElement.classList.add("io-on");
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        e.target.classList.add("is-in");
        io.unobserve(e.target);
      }
    },
    { rootMargin: "0px 0px -8% 0px", threshold: 0.01 }
  );
  targets.forEach((el) => {
    el.classList.add("io");
    io.observe(el);
  });
}

initHeroStats();
initPipeline();
initReveal();
initField();
init();
