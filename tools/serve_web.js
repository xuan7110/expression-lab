/**
 * 本地静态服务器（只为 web/ 演示用）
 *
 *   python 或 node 都能起静态站，但这里必须自己写，因为要设两个响应头：
 *   Cross-Origin-Opener-Policy / Cross-Origin-Embedder-Policy
 *   —— 浏览器只有在「跨源隔离」状态下才允许 SharedArrayBuffer（wasm 多线程）。
 *   本 demo 用单线程 wasm，不加这两个头也能跑；加上是为了以后换多线程不用改服务器。
 *   另外必须给 .wasm 正确的 MIME（application/wasm），否则浏览器拒绝编译。
 *
 * 用法：node tools/serve_web.js [端口] [--local]
 *      默认监听 0.0.0.0，同局域网的手机、平板也能打开；--local 只允许本机。
 *
 * 注意：浏览器只在 localhost 或 https 下允许使用摄像头。
 * 其他设备用 http://<本机IP>:<端口> 打开时，上传 / 拖拽 / 样例可用，拍照识别会被浏览器拦掉。
 */

const http = require("http");
const fs = require("fs");
const os = require("os");
const path = require("path");

const ROOT = path.resolve(__dirname, "..", "docs", "web");
const PORT = Number(process.argv[2] || process.env.PORT || 8140);
const LAN = !process.argv.includes("--local");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".tflite": "application/octet-stream",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
  ".webp": "image/webp",
  ".ico": "image/x-icon",
};

const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
  let filePath = path.join(ROOT, urlPath);
  if (urlPath.endsWith("/")) filePath = path.join(filePath, "index.html");

  // 防目录穿越
  if (!path.resolve(filePath).startsWith(ROOT)) {
    res.writeHead(403).end("forbidden");
    return;
  }

  fs.stat(filePath, (err, st) => {
    if (err || !st.isFile()) {
      res.writeHead(404, { "content-type": "text/plain; charset=utf-8" }).end("404 " + urlPath);
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, {
      "content-type": MIME[ext] || "application/octet-stream",
      "content-length": st.size,
      "cross-origin-opener-policy": "same-origin",
      "cross-origin-embedder-policy": "require-corp",
      "cross-origin-resource-policy": "same-origin",
      "cache-control": "no-cache",
    });
    fs.createReadStream(filePath).pipe(res);
  });
});

// 本机在局域网里的 IPv4 地址（排除回环）
function lanIPs() {
  const out = [];
  for (const list of Object.values(os.networkInterfaces())) {
    for (const ni of list || []) {
      if (ni.family === "IPv4" && !ni.internal && !out.includes(ni.address)) out.push(ni.address);
    }
  }
  return out;
}

server.listen(PORT, LAN ? "0.0.0.0" : "127.0.0.1", () => {
  const url = `http://localhost:${PORT}/`;
  console.log(`serving ${ROOT}`);
  console.log(`本机访问: ${url}`);
  console.log(`自检: ${url}?selftest=1`);

  if (LAN) {
    const ips = lanIPs();
    if (ips.length) {
      console.log("\n同一局域网的其他设备可以打开：");
      ips.forEach((ip) => console.log(`    http://${ip}:${PORT}/`));
    } else {
      console.log("\n没找到局域网 IP，请确认这台电脑已连上 Wi-Fi 或有线网络。");
    }
    console.log(
      "\n其他设备只能用「上传 / 拖拽 / 样例」；拍照识别需要摄像头，" +
        "浏览器只在 localhost 或 https 下才给权限。\n" +
        "如果其他设备打不开，在 Windows 防火墙上允许 Node.js 访问专用网络。"
    );
  } else {
    console.log("\n只监听本机（--local）：其他设备访问不到。");
  }

  if (process.argv.includes("--open")) {
    const cmd =
      process.platform === "win32" ? `start "" "${url}"` : process.platform === "darwin" ? `open "${url}"` : `xdg-open "${url}"`;
    require("child_process").exec(cmd);
  }
});
