"""
Every OCR setting in one place. All of them come from the environment (.env is
loaded by app.py before this is imported), so nothing here needs code changes
to tune, and nothing secret lives here.

HOW A PAGE IS READ (ocr/processor.py)
    detect lines once (script-agnostic)
      -> TIER 1: every line is read by OCR_AUTO_LANGS' models (English/Latin/CJK
         and Devanagari by default) plus any language this document has already
         turned out to use
      -> TIER 2: only the lines tier 1 read badly (score < OCR_EXPAND_BELOW) are
         also read by OCR_EXPAND_LANGS' models (Tamil, Telugu, Kannada, Arabic,
         Cyrillic, Greek, Thai, Korean) and the best-scoring reading of each line wins.

So a page may mix any of those scripts, an ordinary English/Hindi page costs
what it always did, and the user never picks a language.

PROFILES (OCR_PROFILE)
    local_cpu   the default. No GPU assumed: models load lazily, the heavy
                PaddleOCR-VL pass is off.
    local_gpu   an NVIDIA GPU with a CUDA build of PaddlePaddle: runs on gpu:0,
                and PaddleOCR-VL becomes a sensible fallback (OCR_VL_MODE=fallback).
"""

from __future__ import annotations

import os


def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _codes(name: str, default: str) -> list[str]:
    return [c.strip() for c in os.environ.get(name, default).split(",") if c.strip()]


PROFILE = os.environ.get("OCR_PROFILE", "local_cpu").strip().lower()
if PROFILE not in ("local_cpu", "local_gpu"):
    PROFILE = "local_cpu"

AUTO = "auto"
# "auto" reads every line with the best of the models below; a language code
# (see ocr/languages.py) forces that one model. The upload page never sets this.
DEFAULT_LANG = os.environ.get("OCR_LANG", AUTO).strip() or AUTO

# Tier 1: tried on every line. PP-OCRv6_medium_rec (reached via "en") also reads
# Latin-script languages (French, German, Spanish, ...), Chinese and Japanese;
# the Devanagari model covers Hindi / Marathi / Nepali / Sanskrit.
AUTO_LANGS = _codes("OCR_AUTO_LANGS", "en,hi")
# Tier 2: tried only on lines tier 1 could not read well. Each is one model
# download (setup_ocr_models.py fetches them) and is loaded the first time a
# page needs it. Remove a code to never try that script.
EXPAND_LANGS = _codes("OCR_EXPAND_LANGS", "ta,te,ka,ar,ru,el,th,korean")
# A tier-1 reading scoring below this is not trusted: tier 2 gets a look.
EXPAND_BELOW = float(os.environ.get("OCR_EXPAND_BELOW", "0.90"))

# Once a page has shown it contains a tier-2 language, every line that tier 1 did
# not read with at least this score is also read by that language's model. 1.01 =
# every line, which is what catches Latin look-alike readings of Cyrillic ("Москва"
# read as "MockBa") that tier 1 is confident about. Costs one extra model pass per
# language the page turned out to use.
SECOND_LOOK_BELOW = float(os.environ.get("OCR_SECOND_LOOK_BELOW", "1.01"))
# A reading in a language the page has already proved to contain gets this much
# extra score in the second look; for a sister script (Telugu vs Kannada) the
# page's majority one gets the larger bonus.
PAGE_PRIOR = float(os.environ.get("OCR_PAGE_PRIOR", "0.04"))
SISTER_PRIOR = float(os.environ.get("OCR_SISTER_PRIOR", "0.10"))

# One detector serves every language, so every candidate scores the same boxes.
DET_MODEL = os.environ.get("OCR_DET_MODEL", "PP-OCRv5_server_det")

# Lines below this recognition confidence are dropped from the joined text (they
# are kept, with their confidence, in the result's "discarded" list).
MIN_CONFIDENCE = float(os.environ.get("OCR_MIN_CONFIDENCE", "0.30"))
# A kept line below this is flagged low_confidence; below SUSPICIOUS_BELOW, or
# whose text is mostly in a script its model cannot write, it is flagged suspicious.
LOW_CONFIDENCE = float(os.environ.get("OCR_LOW_CONFIDENCE", "0.70"))
SUSPICIOUS_BELOW = float(os.environ.get("OCR_SUSPICIOUS_BELOW", "0.60"))
# A page where this share of lines is flagged is reported as probably written in
# a script no local model covers (Bengali, Gujarati, Malayalam, Gurmukhi).
UNSUPPORTED_SHARE = float(os.environ.get("OCR_UNSUPPORTED_SHARE", "0.60"))

# PaddleOCR's textline orientation classifier misreads non-Latin scripts as
# rotated, so orientation is settled by evidence instead (see processor.py).
AUTO_ROTATE = _flag("OCR_AUTO_ROTATE", "1")
ROTATE_RETRY_BELOW = float(os.environ.get("OCR_ROTATE_RETRY_BELOW", "0.75"))

# How much the script check counts when picking between candidate readings.
SCRIPT_WEIGHT = float(os.environ.get("OCR_SCRIPT_WEIGHT", "0.65"))

RECONSTRUCT_TABLES = _flag("OCR_RECONSTRUCT_TABLES", "0")
LAYOUT = _flag("OCR_LAYOUT", "1")

# "" = let PaddlePaddle choose (the GPU when it is a CUDA build, else the CPU).
DEVICE = os.environ.get("OCR_DEVICE", "gpu:0" if PROFILE == "local_gpu" else "").strip()

# PaddleOCR-VL (ocr/paddleocr_vl_engine.py): a vision-language model that reads
# whole pages, including scripts no PP-OCR recognition model covers. Heavy.
#   off       never                                   (default on local_cpu)
#   fallback  only for a page the line router flagged as unreadable
#   always    every page
VL_MODE = os.environ.get("OCR_VL_MODE", "fallback" if PROFILE == "local_gpu" else "off").strip().lower()
if VL_MODE not in ("off", "fallback", "always"):
    VL_MODE = "off"

LOG_LEVEL = os.environ.get("OCR_LOG_LEVEL", "INFO").strip().upper()
