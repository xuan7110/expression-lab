#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
本地静态服务器（Python 版，给没有 Node 的同学用）

为什么不能直接双击 index.html：
  1. 页面用的是 ES module（<script type="module">），file:// 协议下浏览器按同源策略拒绝加载；
  2. 模型和 wasm 都是 fetch 拿的，file:// 下 fetch 直接报错；
  3. .wasm 需要正确的 MIME（application/wasm）才能编译。
所以必须起一个 http 服务，这个脚本就是干这个的，只用标准库。

默认监听 0.0.0.0，同一个 Wi-Fi / 局域网下的手机、平板可以直接打开：
    python tools/serve_web.py              # 起服务，打印本机 IP
    python tools/serve_web.py 8140 --open  # 指定端口并自动打开浏览器
    python tools/serve_web.py --local      # 只允许本机访问（127.0.0.1）

注意：浏览器只在「localhost」或「https」下允许使用摄像头。
其他设备用 http://<本机IP>:8140 打开时，上传 / 拖拽 / 样例都能用，
但「拍照识别」会被浏览器拦掉——这是浏览器安全策略，不是页面 bug。
"""

import functools
import os
import socket
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")
ROOT = os.path.abspath(ROOT)

# 显式给 MIME，不依赖系统的 mimetypes（不同 Windows 版本对 .wasm 的判定不一样）
MIME = {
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
    ".svg": "image/svg+xml",
}


class Handler(SimpleHTTPRequestHandler):
    def guess_type(self, path):
        ext = os.path.splitext(path)[1].lower()
        return MIME.get(ext) or super().guess_type(path)

    def end_headers(self):
        # 单线程 wasm 不需要跨源隔离，这两个头加上是为了以后换多线程不用改服务器
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):  # 只打错误，否则控制台刷屏
        if str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def lan_ips():
    """列出本机在局域网里的 IPv4 地址（排除回环）。"""
    ips = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass

    # 兜底：朝公网地址发一个 UDP 包（不会真的发出去），拿到默认出口网卡的地址
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.2)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if not ip.startswith("127.") and ip not in ips:
            ips.insert(0, ip)
    except OSError:
        pass
    return ips


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    port = int(args[0]) if args else 8140
    lan = "--local" not in sys.argv
    host = "0.0.0.0" if lan else "127.0.0.1"
    local_url = "http://localhost:%d/" % port

    if not os.path.isdir(ROOT):
        sys.exit("找不到 web 目录：%s（请把本脚本所在的 tools 目录和 web 目录放在同一层）" % ROOT)

    handler = functools.partial(Handler, directory=ROOT)
    try:
        httpd = ThreadingHTTPServer((host, port), handler)
    except OSError as exc:
        sys.exit(
            "端口 %d 起不来（%s）。可能已经有一个服务在跑，换一个端口再试：\n"
            "  python tools/serve_web.py 8141" % (port, exc)
        )

    print("服务目录: %s" % ROOT)
    print("本机访问: %s" % local_url)
    print("自动自检: %s?selftest=1" % local_url)

    if lan:
        ips = lan_ips()
        if ips:
            print("\n同一局域网的其他设备（手机 / 平板 / 另一台电脑）可以打开：")
            for ip in ips:
                print("    http://%s:%d/" % (ip, port))
        else:
            print("\n没找到局域网 IP，请确认这台电脑已连上 Wi-Fi 或有线网络。")
        print(
            "\n其他设备只能用「上传 / 拖拽 / 样例」；「拍照识别」需要摄像头，\n"
            "而浏览器只在 localhost 或 https 下才给摄像头权限，这一项会提示不可用。\n"
            "如果其他设备打不开，在 Windows 防火墙上允许 Python 访问专用网络。"
        )
    else:
        print("\n只监听本机（--local）：其他设备访问不到。")

    print("\n按 Ctrl+C 退出。")

    if "--open" in sys.argv:
        threading.Timer(0.6, lambda: __import__("webbrowser").open(local_url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
