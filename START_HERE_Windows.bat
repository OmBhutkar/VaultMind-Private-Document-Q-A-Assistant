@echo off
REM ===========================================================================
REM  OCR Extractor - one-click launcher for Windows
REM  Just double-click this file. First run installs everything (a few
REM  minutes + a model download); later runs start in a couple of seconds.
REM ===========================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"
title OCR Extractor

echo(
echo  ============================================================
echo   OCR Extractor - starting up
echo  ============================================================
echo(

REM ---- 1. Find a Python that PaddlePaddle actually supports ----------------
REM PaddlePaddle ships builds for Python 3.9 - 3.12 only. Prefer those,
REM newest-supported first, before falling back to whatever is default.
set "PYEXE="
for %%V in (3.12 3.11 3.10 3.9) do (
    if not defined PYEXE ( py -%%V --version >nul 2>&1 && set "PYEXE=py -%%V" )
)
if not defined PYEXE ( py -3 --version >nul 2>&1 && set "PYEXE=py -3" )
if not defined PYEXE ( python --version >nul 2>&1 && set "PYEXE=python" )
if not defined PYEXE ( python3 --version >nul 2>&1 && set "PYEXE=python3" )

if not defined PYEXE (
    echo  [X] Python was not found on this computer.
    echo(
    echo      Install Python 3.12 from:
    echo          https://www.python.org/downloads/release/python-3129/
    echo      During install, TICK the box "Add Python to PATH".
    echo      Then double-click this file again.
    echo(
    pause
    exit /b 1
)

REM Work out the major.minor version we picked, e.g. 3.12
for /f "tokens=2" %%v in ('!PYEXE! --version 2^>^&1') do set "PYVER=%%v"
for /f "tokens=1,2 delims=." %%a in ("!PYVER!") do set "PYMM=%%a.%%b"
echo  [1/4] Using Python !PYVER!   ^(!PYEXE!^)

REM Refuse to continue on a Python PaddlePaddle has no build for.
set "SUPPORTED="
for %%S in (3.9 3.10 3.11 3.12) do if "!PYMM!"=="%%S" set "SUPPORTED=1"
if not defined SUPPORTED (
    echo(
    echo  [X] Python !PYVER! is too new for PaddleOCR - it only has builds
    echo      for Python 3.9 through 3.12.
    echo(
    echo      Fix: install Python 3.12 ^(you can keep your current Python^):
    echo          https://www.python.org/downloads/release/python-3129/
    echo      Tick "Add Python to PATH" during install, then:
    echo        1^) delete the ".venv" folder in this directory
    echo        2^) double-click this file again
    echo      It will automatically pick up Python 3.12.
    echo(
    pause
    exit /b 1
)

REM ---- 2. Virtual environment -------------------------------------------- #
REM If a venv exists but was built with a different Python version, rebuild it.
if exist ".venv\Scripts\python.exe" (
    for /f "tokens=2" %%v in ('.venv\Scripts\python.exe --version 2^>^&1') do set "VENVVER=%%v"
    for /f "tokens=1,2 delims=." %%a in ("!VENVVER!") do set "VENVMM=%%a.%%b"
    if not "!VENVMM!"=="!PYMM!" (
        echo  [2/4] Rebuilding environment for Python !PYMM! ^(was !VENVMM!^)...
        rmdir /s /q ".venv"
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo  [2/4] Creating virtual environment ^(first run only^)...
    !PYEXE! -m venv .venv
    if errorlevel 1 (
        echo  [X] Could not create the virtual environment.
        pause
        exit /b 1
    )
) else (
    echo  [2/4] Virtual environment ready.
)

set "VENV_PY=.venv\Scripts\python.exe"

REM ---- 3. Install dependencies (only if not already done) ----------------- #
if not exist ".venv\.setup_done" (
    echo  [3/4] Installing dependencies. This can take several minutes
    echo        the first time - please leave this window open...
    "%VENV_PY%" -m pip install --upgrade pip

    echo(
    echo        Installing PaddlePaddle ^(the OCR engine^) from the official
    echo        PaddlePaddle package index...
    "%VENV_PY%" -m pip install paddlepaddle -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
    if errorlevel 1 (
        echo(
        echo        Official index failed, trying standard PyPI...
        "%VENV_PY%" -m pip install paddlepaddle
        if errorlevel 1 goto :paddle_failed
    )

    echo(
    echo        Installing the rest of the requirements...
    "%VENV_PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto :install_failed

    echo(
    echo        Installing the local web server ^(waitress^)...
    "%VENV_PY%" -m pip install waitress
    if errorlevel 1 goto :install_failed

    echo done > ".venv\.setup_done"
    echo  [3/4] Dependencies installed.
) else (
    echo  [3/4] Dependencies already installed.
    REM An environment made before BGE-M3 ran on ONNX Runtime: add it.
    "%VENV_PY%" -c "import onnxruntime" >nul 2>&1
    if errorlevel 1 "%VENV_PY%" -m pip install "onnxruntime>=1.17"
)

REM The models (all in the models folder) are downloaded separately, once:
REM     .venv\Scripts\python tools\download_models.py
if not exist "models\bge-m3-onnx\model_int8.onnx" if not exist "models\bge-m3-onnx\model.onnx" (
    echo        Note: BGE-M3 search model not set up yet - search uses the smaller
    echo        e5 model until you run:  .venv\Scripts\python tools\download_models.py
)

REM ---- 4. Launch --------------------------------------------------------- #
echo  [4/4] Starting the app...
echo(
echo  ------------------------------------------------------------
echo   The app is running. Your browser will open automatically.
echo   If it does not, open this address yourself:
echo(
echo        http://127.0.0.1:5000
echo(
echo   NOTE: the very first image may take ~30s while the OCR
echo   models download/load. After that it is fast.
echo(
echo   To STOP the app: close this window, or press Ctrl+C.
echo  ------------------------------------------------------------
echo(

start "" /b cmd /c "timeout /t 4 >nul & start http://127.0.0.1:5000"

"%VENV_PY%" -c "import waitress" >nul 2>&1
if errorlevel 1 (
    "%VENV_PY%" app.py
) else (
    "%VENV_PY%" -c "from app import app, warmup; warmup(); from waitress import serve; print('[server] listening on http://127.0.0.1:5000'); serve(app, host='127.0.0.1', port=5000, threads=4)"
)

echo(
echo  App stopped.
pause
exit /b 0

:paddle_failed
echo(
echo  [X] Could not install PaddlePaddle for Python !PYVER!.
echo(
echo      Most likely your Python version has no PaddlePaddle build.
echo      Install Python 3.12, delete the ".venv" folder, and rerun:
echo          https://www.python.org/downloads/release/python-3129/
echo(
pause
exit /b 1

:install_failed
echo(
echo  [X] Something went wrong while installing dependencies.
echo      Check your internet connection and run this file again.
echo      ^(You can safely delete the .venv folder to start clean.^)
echo(
pause
exit /b 1
