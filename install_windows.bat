@echo off
chcp 65001 >nul
title OpenMOSS MOSS-Image 智能跨机环境安装程序
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install.ps1" %*
if errorlevel 1 (
    echo.
    echo [错误] 安装过程发生异常，请检查上方红色提示信息。
    pause
    exit /b 1
)
echo.
pause
