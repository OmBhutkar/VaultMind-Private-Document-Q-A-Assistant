"""
Every model the app uses, downloaded (and converted/exported) into the project's
models/ folder in one go — or just report what is already there.

    py tools/download_models.py                 every step below, in order
    py tools/download_models.py --only bge-m3,voice
    py tools/download_models.py --check         what is on disk, download nothing

    step         model                                    role                       goes to
    ocr          PaddleOCR PP-OCRv5/v6 det + per-script rec reads scanned PDFs/images  models/paddlex/
    bge-m3       BAAI/bge-m3 -> ONNX (int8)               embeddings, PRIMARY        models/bge-m3-onnx/
    e5           intfloat/multilingual-e5-small           embeddings, secondary      models/multilingual-e5-small/
    indicbert    ai4bharat/IndicBERTv2-MLM-only           Indic re-ranking, secondary
                                                          (hosted API first if keyed) models/indicbert-v2/
    llm          Qwen/Qwen2.5-1.5B-Instruct -> ct2 int8   writes the answers (main)  models/qwen2.5-1.5b-ct2-int8/
    translation  facebook/nllb-200-distilled-600M -> ct2  translates Indic questions models/nllb-200-distilled-600m-ct2-int8/
    voice        Systran/faster-whisper-small             voice input                models/faster-whisper-small/
    reranker     BAAI/bge-reranker-v2-m3 (optional; only with --only reranker, RERANKER_ENABLED=1)

Source checkpoints the converted folders were made from stay in models/huggingface/.
Each step runs as its own process, so one failing (no network, too little RAM) does
not stop the others; the exit code is 0 only if every step that ran succeeded.
Roughly 9 GB of downloads and ~8 GB of free RAM for the BGE-M3 export.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)


def _load_dotenv(path: str) -> None:
    """Same minimal KEY=VALUE loader as app.py (real env vars win) — MODELS_DIR etc."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(os.path.join(BASE_DIR, ".env"))
import config  # noqa: E402


def _has(folder: str, *names: str) -> bool:
    return any(os.path.isfile(os.path.join(folder, n)) for n in names)


def _paddle_models() -> bool:
    folder = os.path.join(config.PADDLEX_HOME_DIR, "official_models")
    return os.path.isdir(folder) and bool(os.listdir(folder))


# name -> (command, "is it on disk?", where it goes)
STEPS = {
    "ocr": ([sys.executable, "setup_ocr_models.py"], _paddle_models, config.PADDLEX_HOME_DIR),
    "bge-m3": ([sys.executable, os.path.join("tools", "export_bge_m3.py")],
               lambda: _has(config.EMBEDDING_ONNX_DIR, "model_int8.onnx", "model.onnx"), config.EMBEDDING_ONNX_DIR),
    "e5": ([sys.executable, "-m", "modules.embeddings", "download-fallback"],
           lambda: _has(config.EMBEDDING_FALLBACK_DIR, "config.json"), config.EMBEDDING_FALLBACK_DIR),
    "indicbert": ([sys.executable, "-m", "indicbert.download_model"],
                  lambda: _has(config.INDICBERT_MODEL_DIR, "pytorch_model.bin", "model.safetensors"),
                  config.INDICBERT_MODEL_DIR),
    "llm": ([sys.executable, "-m", "modules.llm", "download"],
            lambda: _has(config.LLM_CT2_MODEL_DIR, "model.bin"), config.LLM_CT2_MODEL_DIR),
    "translation": ([sys.executable, "-m", "modules.translation", "download"],
                    lambda: _has(config.TRANSLATION_CT2_MODEL_DIR, "model.bin"), config.TRANSLATION_CT2_MODEL_DIR),
    "voice": ([sys.executable, "-m", "voice.transcriber", "download"],
              lambda: _has(config.VOICE_MODEL_DIR, "model.bin"), config.VOICE_MODEL_DIR),
    "reranker": ([sys.executable, "-m", "modules.reranker", "download"],
                 lambda: os.path.isdir(os.path.join(config.HF_HOME_DIR, "hub", "models--BAAI--bge-reranker-v2-m3")),
                 os.path.join(config.HF_HOME_DIR, "hub")),
}
DEFAULT = ["ocr", "bge-m3", "e5", "indicbert", "llm", "translation", "voice"]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="comma-separated steps: " + ", ".join(STEPS))
    parser.add_argument("--check", action="store_true", help="only report what is on disk")
    parser.add_argument("--force", action="store_true", help="run a step even when its model is already there")
    args = parser.parse_args()

    names = [n.strip() for n in args.only.split(",")] if args.only else DEFAULT
    unknown = [n for n in names if n not in STEPS]
    if unknown:
        print(f"unknown step(s): {', '.join(unknown)} — choose from {', '.join(STEPS)}")
        return 2

    print(f"Models folder: {config.MODELS_DIR}\n")
    failed = []
    for name in names:
        command, present, target = STEPS[name]
        if args.check:
            print(f"  {'OK     ' if present() else 'MISSING'} {name:<12} {target}")
            failed += [] if present() else [name]
            continue
        if present() and not args.force:
            print(f"== {name}: already in {target} (use --force to redo)")
            continue
        print(f"== {name}: {' '.join(command[1:])}")
        started = time.time()
        code = subprocess.call(command, cwd=BASE_DIR)
        print(f"== {name}: {'OK' if code == 0 else f'FAILED (exit code {code})'} in {time.time() - started:.0f}s\n")
        if code != 0:
            failed.append(name)

    if failed:
        print(f"\nNot ready: {', '.join(failed)}. The app still starts — each missing model only switches "
              f"its feature off (or, for bge-m3, makes it use the secondary e5 embeddings).")
        return 1
    print("\nAll requested models are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
