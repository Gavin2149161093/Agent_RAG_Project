@echo off
chcp 65001 >nul
REM ============================================
REM 停止 Streamlit 应用脚本（BUG-004-5 兜底方案）
REM
REM 用途：当 Ctrl+C 或界面「退出系统」按钮无法终止进程时，
REM       运行此脚本强制终止占用 8501 端口的进程。
REM
REM 使用方式：双击运行或在命令行执行 scripts\stop_app.bat
REM ============================================

echo.
echo ============================================
echo   停止 Streamlit 应用（端口 8501）
echo ============================================
echo.

REM 查找并终止占用 8501 端口的进程
set PORT=8501
set FOUND=0

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%PORT% " ^| findstr LISTENING') do (
    echo 找到进程 PID: %%a
    taskkill /F /PID %%a
    set FOUND=1
)

if "%FOUND%"=="0" (
    echo 未发现占用端口 %PORT% 的进程，可能应用已停止。
) else (
    echo.
    echo 已终止所有占用端口 %PORT% 的进程。
)

echo.
echo 端口检查结果：
netstat -ano | findstr ":%PORT% " | findstr LISTENING || echo 端口 %PORT% 已释放。

echo.
pause
