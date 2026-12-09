// 首页的照片墙（Three.js）
//
// 一个半径很大的球面：正对镜头的部分几乎是平的，只有四周边缘能看出一点弧度。
// 照片贴在球面上，网格规整；整面墙是「无缝循环」的 —— 拖到尽头，后面的照片会接上开头。
// 视觉中心（屏幕中间）那张始终最大、最清楚、最饱和；越往边越小、越暗、越模糊。
// 拖动带阻尼惯性，松手后像在冰面上一样缓缓停下。

import * as THREE from "../vendor/three/three.module.js";

const EMOS = ["angry", "happy", "sad", "surprised"];
const PHOTOS = [];
for (const emo of EMOS) {
  for (let i = 1; i <= 12; i++) {
    PHOTOS.push(`./samples/faces/${emo}_${String(i).padStart(2, "0")}.jpg`);
  }
}

const CFG = {
  R: 60,           // 球半径（世界单位）：越大越接近平面
  H: 14,           // 镜头离球面的高度
  FOV: 40,
  SPACING: 2.6,    // 照片间距（规整网格）
  GRID: 8,         // 网格半宽：每边 2×GRID+1 张
  SIZE: 1.6,       // 照片直径
  QUAD: 1.3,       // 每个面片比照片大 30%，多出来的一圈画阴影
  DRAG_K: 0.012,   // 拖 1px 移动多少世界单位（≈ 跟手）
  DAMPING: 0.93,   // 松手后的衰减系数
  DRIFT: 0.003,    // 空闲时缓慢漂移（世界单位/帧）
  FALLOFF: 0.62,   // 离中心多远完全淡出（以屏幕高度为单位）
};

// 一个循环周期的半宽：必须是间距的整数倍，否则接缝处会漏空或重叠
const EXTENT = ((2 * CFG.GRID + 1) * CFG.SPACING) / 2;

const state = {
  canvas: null,
  renderer: null,
  scene: null,
  camera: null,
  group: null,
  items: [],
  pan: { x: 0, y: 0 },   // 整面墙的平移量（可以无限累加）
  vel: { x: 0, y: 0 },
  drift: { x: CFG.DRIFT, y: 0 }, // 空闲时的漂移方向：跟着最后一次拖动走
  drag: null,
  visible: true,
  focus: { x: -0.35, y: 0 }, // 视觉中心（NDC）：默认落在文字左侧的空地上
  hero: null,
  copy: null,
};

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const smooth = (t) => t * t * (3 - 2 * t);
// 把任意坐标折回 [-EXTENT, EXTENT) —— 照片墙靠它实现无缝循环
const wrap = (v) => ((((v + EXTENT) % (2 * EXTENT)) + 2 * EXTENT) % (2 * EXTENT)) - EXTENT;

// ---------------------------------------------------------------- 初始化

export function initField() {
  const canvas = document.getElementById("field");
  const hero = document.getElementById("hero");
  const copy = hero && hero.querySelector(".hero-copy");
  if (!canvas || !hero || !copy) return;

  try {
    state.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  } catch (err) {
    console.warn("WebGL 不可用，首页照片墙已跳过：", err);
    canvas.parentElement.classList.add("is-off");
    return;
  }

  state.canvas = canvas;
  state.hero = hero;
  state.copy = copy;
  state.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  state.renderer.setClearColor(0x000000, 0);

  state.scene = new THREE.Scene();
  state.camera = new THREE.PerspectiveCamera(CFG.FOV, 1, 0.1, 400);

  // 球心放在镜头正前方 R + H 处，这样球面正对镜头的那个点正好在深度 H
  state.group = new THREE.Group();
  state.group.position.set(0, 0, -CFG.H - CFG.R);
  state.scene.add(state.group);

  state.group.add(buildSurface());
  buildPhotos();

  bindDrag(canvas);

  new ResizeObserver(resize).observe(hero);
  new IntersectionObserver((entries) => {
    state.visible = entries[0].isIntersecting;
  }).observe(hero);

  resize();
  requestAnimationFrame(tick);
}

// 球面本体：只画一层极淡的点阵，用来交代「这是一个面」以及它在动
function buildSurface() {
  const rings = 48;
  const segs = 96;
  const thetaMax = 0.62;
  const pos = [];
  const idx = [];
  for (let i = 0; i <= rings; i++) {
    const th = (i / rings) * thetaMax;
    const st = Math.sin(th);
    const ct = Math.cos(th);
    for (let j = 0; j <= segs; j++) {
      const ph = (j / segs) * Math.PI * 2;
      pos.push(CFG.R * st * Math.cos(ph), CFG.R * st * Math.sin(ph), CFG.R * ct);
    }
  }
  const row = segs + 1;
  for (let i = 0; i < rings; i++) {
    for (let j = 0; j < segs; j++) {
      const a = i * row + j;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      idx.push(a, b, c, b, d, c);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);

  const mat = new THREE.ShaderMaterial({
    uniforms: { uSpacing: { value: CFG.SPACING }, uPan: { value: new THREE.Vector2() } },
    vertexShader: /* glsl */ `
      varying vec3 vPos;
      void main() {
        vPos = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: /* glsl */ `
      uniform float uSpacing;
      uniform vec2 uPan;
      varying vec3 vPos;
      void main() {
        // 点落在照片之间的格点上；用局部 xy 当切平面坐标，正对镜头处没有畸变
        vec2 f = fract((vPos.xy - uPan) / uSpacing) - 0.5;
        float a = 1.0 - smoothstep(0.012, 0.026, length(f));
        gl_FragColor = vec4(0.11, 0.10, 0.09, a * 0.16);
      }`,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = 0;
  state.surface = mat;
  return mesh;
}

function buildPhotos() {
  const loader = new THREE.TextureLoader();
  const textures = PHOTOS.map((url) => {
    const t = loader.load(url);
    t.generateMipmaps = true;
    t.minFilter = THREE.LinearMipmapLinearFilter; // 模糊靠 mipmap 偏移实现
    t.magFilter = THREE.LinearFilter;
    return t;
  });

  const geo = new THREE.PlaneGeometry(1, 1);
  const n = CFG.GRID;

  for (let iy = -n; iy <= n; iy++) {
    for (let ix = -n; ix <= n; ix++) {
      // 相邻四格情绪不同（斜向错位），每种情绪内部轮换照片
      const emo = EMOS[(((ix + iy * 2) % 4) + 4) % 4];
      const tex = textures[EMOS.indexOf(emo) * 12 + (Math.abs(ix * 5 + iy * 3) % 12)];

      const mat = new THREE.ShaderMaterial({
        uniforms: {
          map: { value: tex },
          uOpacity: { value: 0 },
          uBlur: { value: 0 },
          uDim: { value: 1 },
          uSat: { value: 1 },
          uQuad: { value: CFG.QUAD },
        },
        vertexShader: /* glsl */ `
          varying vec2 vUv;
          void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }`,
        fragmentShader: /* glsl */ `
          uniform sampler2D map;
          uniform float uOpacity;
          uniform float uBlur;
          uniform float uDim;
          uniform float uSat;
          uniform float uQuad;
          varying vec2 vUv;
          void main() {
            vec2 q = (vUv - 0.5) * uQuad;   // 照片坐标：中心 0，边缘 ±0.5
            float d = length(q) * 2.0;       // 0 = 圆心，1 = 照片边缘

            // 圆形遮罩 + 软边；边缘再压一圈很浅的白色，像毛玻璃
            float inside = 1.0 - smoothstep(0.93, 1.0, d);
            float rim = smoothstep(0.86, 0.99, d) * 0.26;
            vec4 tex = texture2D(map, q + 0.5, uBlur);

            // 饱和度：中心略微提一点，边缘褪色
            float luma = dot(tex.rgb, vec3(0.299, 0.587, 0.114));
            vec3 col = mix(vec3(luma), tex.rgb, uSat) * uDim;
            col = mix(col, vec3(1.0), rim);

            // 外面一圈很淡的阴影，略微下移，让照片浮起来一点
            float sd = length((q - vec2(0.0, -0.05)) * 2.0);
            float shadow = (1.0 - smoothstep(1.0, 1.24, sd)) * 0.26;

            vec3 rgb = mix(vec3(0.11, 0.10, 0.09), col, inside);
            gl_FragColor = vec4(rgb, max(inside, shadow) * uOpacity);
          }`,
        transparent: true,
        depthWrite: false,
      });

      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = 1;
      state.group.add(mesh);

      state.items.push({
        mesh,
        mat,
        bu: ix * CFG.SPACING, // 在网格里的原始位置
        bv: iy * CFG.SPACING,
        scale: CFG.SIZE * 0.7,
        opacity: 0,
        blur: 3,
        dim: 0.5,
        sat: 0.5,
        phase: (ix * 1.7 + iy * 2.3) % (Math.PI * 2),
      });
    }
  }
}

// ---------------------------------------------------------------- 拖拽

function bindDrag(canvas) {
  canvas.addEventListener("pointerdown", (e) => {
    state.drag = { x: e.clientX, y: e.clientY, id: e.pointerId };
    state.vel.x = 0;
    state.vel.y = 0;
    canvas.setPointerCapture(e.pointerId);
  });

  canvas.addEventListener("pointermove", (e) => {
    const d = state.drag;
    if (!d || e.pointerId !== d.id) return;
    const dx = e.clientX - d.x;
    const dy = e.clientY - d.y;
    d.x = e.clientX;
    d.y = e.clientY;
    state.pan.x += dx * CFG.DRAG_K;
    state.pan.y -= dy * CFG.DRAG_K;
    state.vel.x = dx * CFG.DRAG_K;
    state.vel.y = -dy * CFG.DRAG_K;

    // 记住这次拖动的方向：松手后照片墙就沿着它继续慢慢漂
    const len = Math.hypot(state.vel.x, state.vel.y);
    if (len > 1e-6) {
      state.drift.x = (state.vel.x / len) * CFG.DRIFT;
      state.drift.y = (state.vel.y / len) * CFG.DRIFT;
    }
  });

  const end = (e) => {
    if (state.drag && e.pointerId === state.drag.id) state.drag = null;
  };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
}

// ---------------------------------------------------------------- 每帧

function resize() {
  const r = state.hero.getBoundingClientRect();
  if (!r.width || !r.height) return;
  state.renderer.setSize(r.width, r.height, false);
  state.camera.aspect = r.width / r.height;
  state.camera.updateProjectionMatrix();

  // 视觉中心放在「没有被文字占住」的那块空地中央
  const c = state.copy.getBoundingClientRect();
  const stacked = c.top > r.top + r.height * 0.35;
  if (stacked) {
    state.focus = { x: 0, y: 0.36 };
  } else {
    // 文字左边缘的 NDC 是 a，空地是 [-1, a]，取中点
    const a = ((c.left - r.left) / r.width) * 2 - 1;
    state.focus = { x: (a - 1) / 2, y: 0 };
  }
}

const v3 = new THREE.Vector3();
const up = new THREE.Vector3();
const right = new THREE.Vector3();
const normal = new THREE.Vector3();
const basis = new THREE.Matrix4();

function tick(t) {
  requestAnimationFrame(tick);
  if (!state.visible) return;

  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // 阻尼惯性：松手后速度逐帧衰减；停下来之后沿着最后一次拖动的方向继续慢慢漂
  if (!state.drag) {
    state.pan.x += state.vel.x + (calm ? 0 : state.drift.x);
    state.pan.y += state.vel.y + (calm ? 0 : state.drift.y);
    state.vel.x *= CFG.DAMPING;
    state.vel.y *= CFG.DAMPING;
  }
  state.surface.uniforms.uPan.value.set(state.pan.x, state.pan.y);

  const aspect = state.camera.aspect;

  for (const it of state.items) {
    // 无缝循环：把原始位置 + 平移量折回一个周期内
    const u = wrap(it.bu + state.pan.x);
    const v = wrap(it.bv + state.pan.y);

    // 贴到球面上：切平面坐标 (u, v) → 沿球面走 R·θ 的弧长
    const s = Math.hypot(u, v);
    const th = s / CFG.R;
    const k = s > 1e-6 ? Math.sin(th) / s : 0;
    it.mesh.position.set(u * k * CFG.R, v * k * CFG.R, Math.cos(th) * CFG.R);

    // 朝向：法线指向球外，"上"取屏幕上方在切平面上的投影
    normal.copy(it.mesh.position).normalize();
    up.set(0, 1, 0).addScaledVector(normal, -normal.y).normalize();
    right.crossVectors(up, normal);
    basis.makeBasis(right, up, normal);
    it.mesh.quaternion.setFromRotationMatrix(basis);

    // 到视觉中心的距离（以屏幕高度为单位），0 = 正中，1 = 完全淡出
    v3.copy(it.mesh.position).applyMatrix4(state.group.matrixWorld).project(state.camera);
    const dx = (v3.x - state.focus.x) * aspect * 0.5;
    const dy = (v3.y - state.focus.y) * 0.5;
    const f = 1 - smooth(Math.min(1, Math.hypot(dx, dy) / CFG.FALLOFF));

    const pulse = 1 + 0.03 * (calm ? 0 : 1) * Math.sin(t * 0.0011 + it.phase);
    const tScale = CFG.SIZE * (0.7 + 0.65 * f) * pulse;
    const tOpacity = 0.2 + 0.8 * f;
    const tBlur = (1 - f) * 3.4;
    const tDim = 0.45 + 0.55 * f;
    const tSat = 0.5 + 0.65 * f;

    // 平滑过渡：每帧向目标靠一点
    it.scale += (tScale - it.scale) * 0.14;
    it.opacity += (tOpacity - it.opacity) * 0.14;
    it.blur += (tBlur - it.blur) * 0.14;
    it.dim += (tDim - it.dim) * 0.14;
    it.sat += (tSat - it.sat) * 0.14;

    it.mesh.scale.setScalar(it.scale * CFG.QUAD);
    it.mat.uniforms.uOpacity.value = it.opacity;
    it.mat.uniforms.uBlur.value = it.blur;
    it.mat.uniforms.uDim.value = it.dim;
    it.mat.uniforms.uSat.value = it.sat;
  }

  state.renderer.render(state.scene, state.camera);
}
