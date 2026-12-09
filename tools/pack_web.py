#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
打包「本地网页演示」给同学用：生成 dist/人脸表情识别_网页版/ 与 releases/人脸表情识别_网页版.zip

    python tools/pack_web.py

为什么需要这个脚本（而不是让人自己压 zip）：
  1. 包里只能放必要文件：node_modules(182MB)、package-lock、fp32 模型(42MB) 都不该进包；
  2. .bat 必须写成 CRLF 换行 —— 用 LF 的 bat 双击会闪退（`if (...)` 块解析失败）；
  3. 样例图在 .gitignore 里，别人 clone 下来是缺的，这里会自动从 models/affectnet/data/ 补；
  4. zip 里的中文文件名要用 UTF-8 标记，否则在某些解压工具里变乱码（Python zipfile 会自己写好）。
"""

import os
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "人脸表情识别_网页版"
DIST = os.path.join(ROOT, "dist", NAME)
REL = os.path.join(ROOT, "releases", NAME + ".zip")
TPL = os.path.join(ROOT, "tools", "_templates")

# web/ 下要带走的东西（其余一律不带）
WEB_FILES = ["index.html", "styles.css"]
WEB_DIRS = ["src", "vendor", "samples", "icons"]
MODEL_FILES = ["fer_int8.onnx", "fer_meta.json", "fer_eval.json"]

# 样例图缺了就从这个 dict 补（key 是 web/samples 里的名字）
SAMPLE_SRC = {
    "happy_156.jpg": os.path.join("models", "affectnet", "data", "test", "happy", "156.jpg"),
    "sad_468.jpg": os.path.join("models", "affectnet", "data", "test", "sad", "468.jpg"),
    "selfie_01.jpg": os.path.join("models", "affectnet", "data", "01.jpg"),
    "selfie_02.jpg": os.path.join("models", "affectnet", "data", "02.jpg"),
}


def need(path, what):
    if not os.path.exists(path):
        sys.exit("缺少 %s：%s" % (what, path))
    return path


def ensure_samples():
    dst = os.path.join(ROOT, "docs", "web", "samples")
    os.makedirs(dst, exist_ok=True)
    for name, src in SAMPLE_SRC.items():
        out = os.path.join(dst, name)
        if os.path.exists(out):
            continue
        src_abs = os.path.join(ROOT, src)
        if os.path.exists(src_abs):
            shutil.copy2(src_abs, out)
            print("  补样例 %s ← %s" % (name, src))
        else:
            print("  警告：样例 %s 与 %s 都不存在，自检页会缺图" % (name, src))


def build_dist():
    if os.path.isdir(DIST):
        shutil.rmtree(DIST)
    os.makedirs(DIST)

    web = os.path.join(ROOT, "docs", "web")
    web_dst = os.path.join(DIST, "web")
    os.makedirs(web_dst, exist_ok=True)
    for f in WEB_FILES:
        shutil.copy2(need(os.path.join(web, f), "页面文件"), web_dst)
    for d in WEB_DIRS:
        src = os.path.join(web, d)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(web_dst, d))

    model_dst = os.path.join(DIST, "web", "model", "affectnet")
    os.makedirs(model_dst, exist_ok=True)
    for f in MODEL_FILES:
        shutil.copy2(need(os.path.join(web, "model", "affectnet", f), "模型文件"), model_dst)

    tools_dst = os.path.join(DIST, "tools")
    os.makedirs(tools_dst, exist_ok=True)
    for f in ("serve_web.py", "serve_web.js"):
        shutil.copy2(need(os.path.join(ROOT, "tools", f), "服务器脚本"), tools_dst)

    # bat 强制 CRLF：LF 的 bat 在 cmd 里跑会闪退
    bat = open(os.path.join(TPL, "启动网页.bat"), "rb").read().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    open(os.path.join(DIST, "启动网页.bat"), "wb").write(bat)
    shutil.copy2(os.path.join(TPL, "使用说明.txt"), os.path.join(DIST, "使用说明.txt"))


def make_zip():
    os.makedirs(os.path.dirname(REL), exist_ok=True)
    if os.path.exists(REL):
        os.remove(REL)
    n = 0
    with zipfile.ZipFile(REL, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for root, _dirs, files in os.walk(DIST):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.join(NAME, os.path.relpath(p, DIST)))
                n += 1
    return n


def main():
    ensure_samples()
    build_dist()
    n = make_zip()

    total = 0
    for root, _dirs, files in os.walk(DIST):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    print("目录: %s" % DIST)
    print("压缩包: %s" % REL)
    print("文件 %d 个，解压后 %.1f MB，压缩包 %.1f MB" % (n, total / 1048576, os.path.getsize(REL) / 1048576))
    print("提醒：对方需要装 Python 3 或 Node.js 其中一样，然后双击「启动网页.bat」。")


if __name__ == "__main__":
    main()
