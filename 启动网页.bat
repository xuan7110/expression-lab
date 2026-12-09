@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PORT=8140"

echo.
echo   人脸表情识别 - 本地网页演示
echo   正在启动本地服务器，浏览器会自动打开...
echo   同一 Wi-Fi 下的手机 / 平板也能打开，访问地址会打印在下面
echo.

rem 优先 Python（标准库即可，无需装任何包），其次 Node.js
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 tools\serve_web.py %PORT% --open
    goto :end
)
where python >nul 2>nul
if %errorlevel%==0 (
    python tools\serve_web.py %PORT% --open
    goto :end
)
where node >nul 2>nul
if %errorlevel%==0 (
    node tools\serve_web.js %PORT% --open
    goto :end
)

echo   没有找到 Python 或 Node.js，无法启动本地服务器。
echo.
echo   这个网页不能直接双击 index.html 打开（浏览器安全策略会拦住
echo   ES module 和模型文件的加载），必须经由本地 http 服务。
echo.
echo   任选一种方式装一个：
echo     1) 安装 Python 3：https://www.python.org/downloads/  （安装时勾选 Add to PATH）
echo     2) 安装 Node.js LTS：https://nodejs.org/
echo.
echo   装好后再双击本文件即可。
echo.
pause

:end
