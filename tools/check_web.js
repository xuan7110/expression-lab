/**
 * 无头浏览器自检：用 Chrome DevTools Protocol 打开 demo 页，等页面自己跑完 4 个样例，
 * 把结果表读回来并打印。这样不用手工点，改完前端跑一次就知道有没有坏。
 *
 * 前置：手动或用脚本先起一个带调试端口的 Chrome：
 *   chrome --headless=new --remote-debugging-port=9222 --user-data-dir=<临时目录> http://localhost:8140/?selftest=1
 *
 * 用法：node tools/check_web.js [http://localhost:8140/?selftest=1] [9222]
 */

const PAGE_URL = process.argv[2] || "http://localhost:8140/?selftest=1";
const PORT = Number(process.argv[3] || 9222);

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function main() {
  // 1) 新建标签页（新版 Chrome 要求 PUT）
  let target;
  try {
    target = await (await fetch(`http://127.0.0.1:${PORT}/json/new?${PAGE_URL}`, { method: "PUT" })).json();
  } catch (e) {
    console.error(`连不上调试端口 ${PORT}：${e.message}`);
    process.exit(2);
  }

  // 2) 连上这个标签页
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  const pending = new Map();
  let seq = 0;
  const send = (method, params = {}) =>
    new Promise((resolve) => {
      const id = ++seq;
      pending.set(id, resolve);
      ws.send(JSON.stringify({ id, method, params }));
    });

  await new Promise((r) => (ws.onopen = r));
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      pending.get(msg.id)(msg.result);
      pending.delete(msg.id);
    }
  };

  const evaluate = async (expr) => {
    const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
    return r && r.result ? r.result.value : undefined;
  };

  // 3) 轮询等自检跑完（最多 120 秒）
  const t0 = Date.now();
  let rows = null;
  let title = "";
  while (Date.now() - t0 < 120000) {
    await sleep(1500);
    title = await evaluate("document.title");
    rows = await evaluate("window.__selftest ? JSON.stringify(window.__selftest) : null");
    if (rows) break;
    const meta = await evaluate("document.getElementById('meta')?.textContent || ''");
    if (meta.includes("失败")) {
      console.error("页面报错：" + meta);
      process.exit(1);
    }
  }

  if (!rows) {
    console.error("超时：页面 120 秒内没跑完自检。title=" + title);
    process.exit(1);
  }

  const data = JSON.parse(rows);
  console.log("标题:", title);
  console.log("");
  console.log("样例 | 人脸数 | 检测分 | 裁剪方式 | 预测 | 概率 | 推理ms | 判定");
  for (const r of data) {
    console.log(
      [
        r.note,
        r.count,
        r.face_score ? r.face_score.toFixed(3) : "—",
        r.mode,
        r.top,
        (r.prob * 100).toFixed(1) + "%",
        r.ms.infer.toFixed(1),
        r.ok === null ? "(无期望)" : r.ok ? "通过" : "失败",
      ].join(" | ")
    );
  }
  const checked = data.filter((r) => r.ok !== null);
  const passed = checked.filter((r) => r.ok).length;
  console.log(`\n带期望值的 ${checked.length} 张：通过 ${passed} 张`);
  process.exit(passed === checked.length ? 0 : 1);
}

main();
