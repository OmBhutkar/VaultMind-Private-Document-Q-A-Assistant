#!/usr/bin/env bash
# =============================================================================
#  OCR Extractor - one-click launcher for macOS / Linux
#  In a terminal:   bash start_here_mac_linux.sh
#  (or make it executable once:  chmod +x start_here_mac_linux.sh  then ./it)
#  First run installs everything; later runs start in a couple of seconds.
# =============================================================================
set -e
cd "$(dirname "$0")"

echo
echo " ============================================================"
echo "  OCR Extractor - starting up"
echo " ============================================================"
echo

# ---- 1. Find Python ---------------------------------------------------------
PYEXE=""
if command -v python3 >/dev/null 2>&1; then PYEXE="python3"
elif command -v python >/dev/null 2>&1; then PYEXE="python"
fi
if [ -z "$PYEXE" ]; then
    echo " [X] Python 3 was not found."
    echo "     macOS:  brew install python   (or get it from python.org)"
    echo "     Linux:  sudo apt install python3 python3-venv python3-pip"
    exit 1
fi
echo " [1/4] Using Python: $PYEXE ($($PYEXE --version 2>&1))"

# ---- 2. Virtual environment (first run only) --------------------------------
if [ ! -x ".venv/bin/python" ]; then
    echo " [2/4] Creating virtual environment (first run only)..."
    $PYEXE -m venv .venv
else
    echo " [2/4] Virtual environment already exists."
fi
VENV_PY=".venv/bin/python"

# ---- 3. Install dependencies (only once) ------------------------------------
if [ ! -f ".venv/.setup_done" ]; then
    echo " [3/4] Installing dependencies. This can take several minutes"
    echo "       the first time - please wait..."
    "$VENV_PY" -m pip install --upgrade pip
    echo
    echo "       Installing PaddlePaddle (the OCR engine) from the official index..."
    if ! "$VENV_PY" -m pip install paddlepaddle -i https://www.paddlepaddle.org.cn/packages/stable/cpu/; then
        echo "       Official index failed, trying standard PyPI..."
        "$VENV_PY" -m pip install paddlepaddle || {
            echo
            echo " [X] Could not install PaddlePaddle for this Python version."
            echo "     PaddlePaddle only has builds for Python 3.9-3.12."
            echo "     Install Python 3.12, delete the .venv folder, and rerun."
            exit 1
        }
    fi
    echo
    echo "       Installing the rest of the requirements..."
    "$VENV_PY" -m pip install -r requirements.txt
    echo
    echo "       Installing the local web server (waitress)..."
    "$VENV_PY" -m pip install waitress
    echo "done" > ".venv/.setup_done"
    echo " [3/4] Dependencies installed."
else
    echo " [3/4] Dependencies already installed."
    # an environment made before BGE-M3 ran on ONNX Runtime: add it
    "$VENV_PY" -c "import onnxruntime" >/dev/null 2>&1 || "$VENV_PY" -m pip install "onnxruntime>=1.17"
fi

# The models (all in the models folder) are downloaded separately, once:
#     .venv/bin/python tools/download_models.py
if [ ! -f models/bge-m3-onnx/model_int8.onnx ] && [ ! -f models/bge-m3-onnx/model.onnx ]; then
    echo "       Note: BGE-M3 search model not set up yet - search uses the smaller"
    echo "       e5 model until you run:  .venv/bin/python tools/download_models.py"
fi

# ---- 4. Launch --------------------------------------------------------------
echo " [4/4] Starting the app..."
echo
echo " ------------------------------------------------------------"
echo "  The app is running. Open this address in your browser:"
echo
echo "       http://127.0.0.1:5000"
echo
echo "  NOTE: the first image may take ~30s while models load."
echo "  To STOP: press Ctrl+C."
echo " ------------------------------------------------------------"
echo

# Try to open the browser (works on most desktops; harmless if it can't).
( sleep 4; (command -v open >/dev/null 2>&1 && open http://127.0.0.1:5000) \
        || (command -v xdg-open >/dev/null 2>&1 && xdg-open http://127.0.0.1:5000) ) >/dev/null 2>&1 &

if "$VENV_PY" -c "import waitress" >/dev/null 2>&1; then
    "$VENV_PY" -c "from app import app, warmup; warmup(); from waitress import serve; print('[server] listening on http://127.0.0.1:5000'); serve(app, host='127.0.0.1', port=5000, threads=4)"
else
    "$VENV_PY" app.py
fi
