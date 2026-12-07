@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
set PYTHONUTF8=1

if "%~1"=="" (
    echo 请直接把歌曲文件（mp4/mp3/wav/flac/m4a）拖到本图标上松手，或在命令行传入路径！
    echo 示例：drag_cover_song.bat "path\to\my_song.mp3"
    pause
    exit /b 1
)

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

echo 正在使用 Open-Music 一键分离并翻唱：%~nx1
"%APPLIO_PYTHON%" "%~dp0sing_song.py" "%~1" --keep-stems %2 %3 %4 %5 %6 %7 %8 %9
echo.
echo 处理结束！请查看 outputs\songs\ 目录。
pause
