@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
set NO_PROXY=127.0.0.1,localhost
set PYTHONUTF8=1
title Open-Music Studio - Local Web Console

set "REPO_DIR=%~dp0.."
set "CFG_FILE=%REPO_DIR%\config.yaml"
if exist "%REPO_DIR%\config.local.yaml" set "CFG_FILE=%REPO_DIR%\config.local.yaml"

if "%APPLIO_PYTHON%"=="" (
    if exist "%CFG_FILE%" (
        for /f "usebackq tokens=1,* delims=:" %%A in (`findstr /r /c:"^ *applio_python:" "%CFG_FILE%"`) do (
            set "RAW_PY=%%B"
            for /f "tokens=*" %%P in ("!RAW_PY!") do set "RAW_PY=%%P"
            set "RAW_PY=!RAW_PY:"=!"
            set "RAW_PY=!RAW_PY:'=!"
            set "APPLIO_PYTHON=!RAW_PY:/=\!"
        )
    )
)

if "%APPLIO_PYTHON%"=="" set "APPLIO_PYTHON=python"

if not exist "%APPLIO_PYTHON%" (
    where "%APPLIO_PYTHON%" >nul 2>nul
    if errorlevel 1 (
        echo ====================================================================
        echo [提示] 未找到 Applio Python 环境: %APPLIO_PYTHON%
        echo 请先将 config.example.yaml 复制为 config.yaml，并填写正确的
        echo engines.applio_python 路径（或设置环境变量 APPLIO_PYTHON）。
        echo ====================================================================
        pause
        exit /b 1
    )
)

echo ====================================================================
echo   Open-Music Studio - 本地可视化翻唱与语音工作台
echo   配置文件: %CFG_FILE%
echo ====================================================================
echo.
echo [提示] 正在启动本地网页控制台，就绪后将自动打开默认浏览器...
echo [提示] 使用完毕直接关闭此黑色窗口即可安全退出（闲置 0 MB 显存）。
echo.
"%APPLIO_PYTHON%" "%~dp0web_studio.py" --inbrowser %*
if errorlevel 1 (
    echo.
    echo [错误] 工作台异常退出，请查看上方报错信息。
    pause
)
