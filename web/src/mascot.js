// 吉祥物的鼠标视差：鼠标在屏幕上移动时，让它跟着视线微微转头。
//
// 只写两个 CSS 变量（--rx / --ry），并且用 requestAnimationFrame 把同一帧内的
// 多次写入合并成一次；监听用 passive，不阻塞滚动。倾斜本身交给 CSS transition 做缓动。
(function () {
  const el = document.getElementById("mascot-tilt");
  if (!el) return;

  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  const MAX_Y = 9; // 左右转头最大角度（度）
  const MAX_X = 6; // 抬头 / 低头最大角度（度）

  let raf = 0;
  let rx = 0;
  let ry = 0;

  function apply() {
    raf = 0;
    el.style.setProperty("--rx", rx.toFixed(2) + "deg");
    el.style.setProperty("--ry", ry.toFixed(2) + "deg");
  }

  function schedule() {
    if (!raf) raf = requestAnimationFrame(apply);
  }

  window.addEventListener(
    "mousemove",
    (e) => {
      if (reduce.matches) return;
      const nx = (e.clientX / window.innerWidth) * 2 - 1; // -1 最左 … 1 最右
      const ny = (e.clientY / window.innerHeight) * 2 - 1; // -1 最上 … 1 最下
      // 鼠标在右 → 右侧朝前（rotateY 取负）；鼠标在上 → 头向后仰（rotateX 取正）
      ry = -nx * MAX_Y;
      rx = -ny * MAX_X;
      schedule();
    },
    { passive: true }
  );

  // 鼠标移出窗口：回正
  document.addEventListener("mouseleave", () => {
    rx = 0;
    ry = 0;
    schedule();
  });
})();
