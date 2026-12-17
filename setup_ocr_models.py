"""
Downloads and verifies every OCR model the multilingual router can use.

    py setup_ocr_models.py                 # detector + every recogniser in ocr/settings.py
    py setup_ocr_models.py --only ta,te    # just these languages (plus the detector)
    py setup_ocr_models.py --check         # report what is already on disk, download nothing
    py setup_ocr_models.py --vl            # also PaddleOCR-VL (~2 GB; needs paddleocr[doc-parser], see below)

PaddleOCR downloads a model by itself the first time it is used; this script
just does all of them now, so the first Tamil upload is not the one that waits
(and so a problem — no network, a full disk — shows up here, not mid-upload).
Each model is loaded and run on a blank image to prove it works; the exit code
is 0 only if every one did. Models are kept in the project's models/paddlex folder
(config.PADDLEX_HOME_DIR; move it with MODELS_DIR in .env) and reused by every run
of the app.

There is no recognition model for Bengali, Gujarati, Punjabi (Gurmukhi) or
Malayalam in PaddleOCR 3.x; the script says so rather than pretending. The only
local way to read them is PaddleOCR-VL (--vl): a 0.9B vision-language model that
needs the `paddleocr[doc-parser]` extras. Installing those into THIS environment
changes PyYAML (which ChromaDB wants newer) and adds openai, lxml and others, so
the script never installs anything itself; it tells you if they are missing.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)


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


_load_dotenv(os.path.join(BASE, ".env"))
import config  # noqa: E402,F401  — points PaddleX's model cache at models/paddlex before paddleocr is imported


def _cache_dir() -> str:
    return os.path.join(os.environ.get("PADDLE_PDX_CACHE_HOME") or config.PADDLEX_HOME_DIR, "official_models")


def _on_disk(model: str) -> bool:
    folder = os.path.join(_cache_dir(), model)
    return os.path.isdir(folder) and any(f.endswith((".pdiparams", ".json", ".safetensors")) for f in os.listdir(folder))


def main() -> int:
    # Native language names below must not crash a Windows (cp1252) console, and
    # the model downloader's per-file HTTP lines are noise here.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import logging
    for noisy in ("httpx", "httpcore", "huggingface_hub", "modelscope"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="comma-separated language codes (default: every configured language)")
    parser.add_argument("--check", action="store_true", help="only report what is on disk")
    parser.add_argument("--vl", action="store_true", help="also download and test PaddleOCR-VL (large; optional)")
    args = parser.parse_args()

    print("== Environment ==")
    print("python    ", sys.version.split()[0])
    try:
        import numpy as np
        # paddleocr first: on Windows, loading paddle's DLLs before torch's makes
        # torch fail to load (paddleocr pulls torch in itself, in a safe order).
        import paddleocr
        import paddle
        print("paddleocr ", paddleocr.__version__)
        print("paddle    ", paddle.__version__, "| device:", paddle.device.get_device(),
              "| CUDA build:", paddle.device.is_compiled_with_cuda())
        print("numpy     ", np.__version__)
    except ImportError as exc:
        print("MISSING DEPENDENCY:", exc, "\nRun:  py -m pip install -r requirements.txt")
        return 1
    print("model dir ", _cache_dir())

    from ocr import languages, processor, settings

    codes = [c.strip() for c in args.only.split(",")] if args.only else [*settings.AUTO_LANGS, *settings.EXPAND_LANGS]
    wanted: dict[str, list[str]] = {}               # model -> the languages it serves
    for code in codes:
        language = languages.get(code)
        model = languages.recognition_model(code) if language else None
        if not model:
            print(f"  ! {code!r}: no PaddleOCR recognition model")
            continue
        wanted.setdefault(model, []).append(language.label)

    print("\n== Models ==")
    rows = [(settings.DET_MODEL, "text detector (shared by every language)", "det")]
    rows += [(model, ", ".join(labels), "rec") for model, labels in wanted.items()]
    failures = 0
    blank = np.full((64, 256, 3), 255, dtype=np.uint8)
    for model, serves, kind in rows:
        present = _on_disk(model)
        if args.check:
            print(f"  {'OK     ' if present else 'MISSING'} {model:<36} {serves}")
            failures += not present
            continue
        started = time.time()
        try:
            if kind == "det":
                processor.get_detector().predict(blank)
            else:
                language = next(l for l in languages.LANGUAGES if languages.recognition_model(l.code) == model)
                processor.get_recognizer(language).predict([blank])
            print(f"  OK      {model:<36} {serves}   ({time.time() - started:.0f}s{'' if present else ', downloaded'})")
        except Exception as exc:                                # noqa: BLE001 - report every failure
            failures += 1
            print(f"  FAILED  {model:<36} {serves}   {type(exc).__name__}: {str(exc)[:120]}")

    if args.vl:
        print("\n== PaddleOCR-VL ==")
        from ocr import paddleocr_vl_engine
        if args.check:
            print("  (not loaded in --check mode)")
        elif paddleocr_vl_engine.available():
            print("  OK      PaddleOCR-VL loaded; set OCR_VL_MODE=fallback to use it for pages the line router cannot read")
        else:
            failures += 1
            print("  FAILED  PaddleOCR-VL:", paddleocr_vl_engine._failure)

    print("\n== Not covered by any PaddleOCR recognition model ==")
    for language in languages.UNSUPPORTED_LANGUAGES:
        print(f"  {language.label:<10} ({language.native}) - pages in it are flagged, not guessed; "
              f"see OCR_VL_MODE in ocr/settings.py")

    print("\n" + ("All models ready." if not failures else f"{failures} model(s) not ready."))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
