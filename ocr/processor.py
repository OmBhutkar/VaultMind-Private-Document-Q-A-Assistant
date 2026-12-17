"""
PaddleOCR engine wrapper with per-line language routing.

PaddleOCR has no single model that reads every script, so "support the
languages that are actually written on the page" means running more than one
recogniser and deciding, line by line, which one got it right. The pipeline is
therefore split rather than using the all-in-one ``PaddleOCR`` pipeline:

    detect once  ->  crop each line  ->  recognise the crops  ->  keep the
    best reading of each line

Detection is script-agnostic, so it runs once and every recogniser sees exactly
the same crops. That makes the per-line comparison exact (no box matching) and
lets a page mix English, Tamil and Hindi without any of them being lost.

Recognition is TWO-TIER (see ocr/settings.py): every line is read by the tier-1
models (English/Latin/CJK and Devanagari); only the lines they read badly are
also read by the tier-2 models (Tamil, Telugu, Kannada, Arabic-script, Cyrillic,
Greek, Thai, Korean). A model handed a script it cannot read does not fail: it
returns confident-looking junk in its own script, so "best" is not raw
confidence but confidence weighted by how much of the text falls in the script
that model writes (``languages.script_match``). Nothing is ever translated, and a
reading is never replaced by a guess: lines that stay unreliable are FLAGGED
(low_confidence / suspicious) with their confidence, not silently accepted.

The model reports a script ("Devanagari"); ``language_id`` then names the
language (Marathi, Hindi, ...) from the text, for labelling only.

Models are cached module-level and shared across requests; loading one takes
several seconds and must not happen per request.

Settings (all environment variables) are documented in ocr/settings.py.
"""

from __future__ import annotations

import logging
import os
import threading
import uuid

import cv2
import numpy as np

from . import language_id, languages, settings, validation
from .preprocessing import preprocess_image
from .settings import (AUTO, AUTO_LANGS, AUTO_ROTATE, DEFAULT_LANG, DET_MODEL, EXPAND_BELOW,
                       EXPAND_LANGS, LAYOUT, LOW_CONFIDENCE, MIN_CONFIDENCE, RECONSTRUCT_TABLES,
                       PAGE_PRIOR, ROTATE_RETRY_BELOW, SCRIPT_WEIGHT, SECOND_LOOK_BELOW,
                       SISTER_PRIOR, SUSPICIOUS_BELOW, UNSUPPORTED_SHARE)

log = logging.getLogger("ocr")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_handler)
    log.setLevel(getattr(logging, settings.LOG_LEVEL, logging.INFO))

_detector = None
_recognizers: dict[str, object] = {}
_engine_error: str | None = None

_load_lock = threading.Lock()
# Paddle predictors are not thread-safe and Flask serves requests on threads.
_predict_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# Language selection
# --------------------------------------------------------------------------- #

def resolve_candidates(lang: str) -> list[languages.Language]:
    """
    Turns a requested language into the list of models to try.

    "auto" expands to OCR_AUTO_LANGS; anything else is a single model.
    """
    code = (lang or DEFAULT_LANG).strip() or DEFAULT_LANG

    if code == AUTO:
        chosen = [languages.get(c) for c in AUTO_LANGS]
        chosen = [c for c in chosen if c is not None]
        if not chosen:
            raise ValueError(
                "OCR_AUTO_LANGS lists no language this build supports: %s"
                % ", ".join(AUTO_LANGS))
        return chosen

    language = languages.get(code)
    if language is None:
        raise ValueError("Unsupported language: %r" % code)
    return [language]


def resolve_tiers(lang: str, prefer=()) -> tuple[list[languages.Language], list[languages.Language]]:
    """
    (tier 1, tier 2) for a request. A forced language is a single model and has
    no tier 2. In auto mode tier 1 is OCR_AUTO_LANGS plus `prefer` (languages the
    document has already turned out to use, so later pages read them first time)
    and tier 2 is OCR_EXPAND_LANGS less anything already in tier 1. Models are
    de-duplicated: Hindi and Marathi are one recogniser.
    """
    tier1 = resolve_candidates(lang)
    if (lang or DEFAULT_LANG).strip() != AUTO:
        return tier1, []
    seen = {languages.recognition_model(c.code) for c in tier1}

    def add(target, code):
        language = languages.get(code)
        model = languages.recognition_model(code) if language else None
        if language and model and model not in seen:
            seen.add(model)
            target.append(language)

    for code in prefer:
        add(tier1, code)
    tier2: list[languages.Language] = []
    for code in EXPAND_LANGS:
        add(tier2, code)
    return tier1, tier2


# --------------------------------------------------------------------------- #
# Model lifecycle
# --------------------------------------------------------------------------- #

def _import_modules():
    try:
        from paddleocr import TextDetection, TextRecognition
    except ImportError as exc:
        global _engine_error
        _engine_error = (
            "paddleocr is not installed. Run:  pip install -r requirements.txt")
        raise RuntimeError(_engine_error) from exc
    return TextDetection, TextRecognition


# enable_mkldnn=False works around a PaddlePaddle CPU/oneDNN bug where the PIR
# executor cannot convert some ops' double-array attributes
# (NotImplementedError: ConvertPirAttribute2RuntimeAttribute ...).
_COMMON_KWARGS = {"enable_mkldnn": False, **({"device": settings.DEVICE} if settings.DEVICE else {})}


def get_detector():
    """The shared text detector, created on first use."""
    global _detector
    if _detector is not None:
        return _detector

    with _load_lock:
        if _detector is None:
            TextDetection, _ = _import_modules()
            _detector = TextDetection(model_name=DET_MODEL, **_COMMON_KWARGS)
    return _detector


def get_recognizer(language: languages.Language):
    """
    The recogniser covering `language`, created on first use.

    Cached by model name, not language code: Hindi and Marathi resolve to the
    same Devanagari model and must share one instance.
    """
    model_name = languages.recognition_model(language.code)
    if model_name is None:
        raise ValueError(
            "No recognition model available for %s" % language.label)

    cached = _recognizers.get(model_name)
    if cached is not None:
        return cached

    with _load_lock:
        if model_name not in _recognizers:
            _, TextRecognition = _import_modules()
            _recognizers[model_name] = TextRecognition(
                model_name=model_name, **_COMMON_KWARGS)
    return _recognizers[model_name]


def warmup(lang: str | None = None) -> None:
    """Loads the models at startup so the first request is not slow."""
    try:
        candidates = resolve_candidates(lang or DEFAULT_LANG)
        blank = np.full((64, 256, 3), 255, dtype=np.uint8)
        get_detector().predict(blank)
        for language in candidates:
            get_recognizer(language).predict([blank])
        print("[ocr] ready — detector=%s, languages=%s, loaded on demand=%s, profile=%s"
              % (DET_MODEL, ", ".join(c.label for c in candidates),
                 ", ".join(languages.label_for(c) for c in EXPAND_LANGS) or "none", settings.PROFILE))
    except Exception as exc:  # non-fatal: the app still serves the UI
        print("[ocr] WARNING: engine not ready -> %s" % exc)


def engine_info() -> dict:
    return {
        "loaded": _detector is not None and bool(_recognizers),
        "error": _engine_error,
        "default_lang": DEFAULT_LANG,
        "auto_langs": AUTO_LANGS,
        "expand_langs": EXPAND_LANGS,
        "profile": settings.PROFILE,
        "vl_mode": settings.VL_MODE,
        "det_model": DET_MODEL,
        "loaded_rec_models": sorted(_recognizers),
        "min_confidence": MIN_CONFIDENCE,
        "auto_rotate": AUTO_ROTATE,
        "supported_languages": len(languages.LANGUAGES),
    }


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #

def _as_dict(res):
    """Normalises one PaddleOCR result object into a plain dict."""
    if isinstance(res, dict):
        return res
    for attr in ("json", "res"):
        obj = getattr(res, attr, None)
        if isinstance(obj, dict):
            return obj.get("res", obj)
    try:
        return dict(res)
    except Exception:
        return {}


def _detect(image: np.ndarray) -> list[np.ndarray]:
    """Returns one 4x2 quadrilateral per detected text line."""
    detector = get_detector()
    with _predict_lock:
        results = detector.predict(image)
    if not results:
        return []
    polys = _as_dict(results[0]).get("dt_polys")
    if polys is None:
        return []
    return [np.asarray(p, dtype=np.float32).reshape(-1, 2) for p in polys]


def _quad_size(quad: np.ndarray) -> tuple[float, float]:
    """(width, height) of a text quad, averaged over its opposite edges."""
    pts = quad.reshape(-1, 2)
    if len(pts) < 4:
        xs, ys = pts[:, 0], pts[:, 1]
        return float(xs.max() - xs.min()), float(ys.max() - ys.min())
    width = (np.linalg.norm(pts[0] - pts[1]) + np.linalg.norm(pts[2] - pts[3])) / 2
    height = (np.linalg.norm(pts[0] - pts[3]) + np.linalg.norm(pts[1] - pts[2])) / 2
    return float(width), float(height)


def _mostly_vertical(polys: list[np.ndarray]) -> bool:
    """
    True when the page looks rotated a quarter turn.

    Text lines are wider than they are tall; if most detected boxes are the
    other way round, the page is on its side.
    """
    if len(polys) < 3:
        return False  # too little evidence to act on
    tall = sum(1 for q in polys
               if (lambda wh: wh[1] > wh[0] * 1.5)(_quad_size(q)))
    return tall / len(polys) > 0.6


def crop_quad(image: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    """Rectifies one text quad out of the page. None if it is degenerate."""
    pts = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    if len(pts) != 4:
        xs, ys = pts[:, 0], pts[:, 1]
        pts = np.array([[xs.min(), ys.min()], [xs.max(), ys.min()],
                        [xs.max(), ys.max()], [xs.min(), ys.max()]],
                       dtype=np.float32)

    width, height = _quad_size(pts)
    width, height = int(round(width)), int(round(height))
    if width < 4 or height < 4:
        return None

    dst = np.array([[0, 0], [width, 0], [width, height], [0, height]],
                   dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(image, matrix, (width, height),
                               borderMode=cv2.BORDER_REPLICATE)


# --------------------------------------------------------------------------- #
# Recognition + language routing
# --------------------------------------------------------------------------- #

def _recognize(crops: list[np.ndarray], language: languages.Language):
    """Runs one recogniser over every crop -> [(text, confidence), ...]."""
    if not crops:
        return []
    recognizer = get_recognizer(language)
    with _predict_lock:
        results = recognizer.predict(crops)

    readings = []
    for res in results:
        data = _as_dict(res)
        readings.append((str(data.get("rec_text", "")),
                         float(data.get("rec_score", 0.0))))
    # Defensive: keep the list aligned with the crops even if a model returns
    # fewer results than it was given.
    while len(readings) < len(crops):
        readings.append(("", 0.0))
    return readings


def _score(text: str, confidence: float, language: languages.Language) -> float:
    """
    Confidence adjusted by how well the text fits the script the model writes.

    A model asked to read a script it does not know still emits something, and
    emits it in its own script — so a low script match is strong evidence this
    reading is wrong, however confident the model sounds.
    """
    if not text.strip():
        return 0.0
    match = language.match(text)
    return confidence * ((1.0 - SCRIPT_WEIGHT) + SCRIPT_WEIGHT * match)


def _reading(text: str, confidence: float, score: float, language: languages.Language) -> dict:
    return {
        "text": text,
        "confidence": round(confidence, 4),
        "score": score,
        "lang": language.code,
        "lang_label": language.label,
        "rtl": language.rtl,
        "script": languages.dominant_script(text),
        "model": languages.recognition_model(language.code),
        # Does the text use the script the model that wrote it can write? A model
        # asked to read a script it does not know still answers, in its own.
        "script_match": round(language.match(text), 3),
    }


def _choose(readings: list[dict]) -> dict:
    """
    The best of several readings of ONE line.

    Highest score wins, with one correction: a reading that covers much less of
    the line than a comparably good one loses. A model that cannot read the Tamil
    in "பிறந்த தேதி: 15-03-1990" may still read "15-03-1990" with perfect
    confidence — and a short, certain answer must not beat a longer, slightly less
    certain one that kept the whole line (text that is silently dropped is the
    worst failure an OCR can have). Only readings within 15% of the best score
    count when measuring coverage, so a long run of confident-looking junk from
    a wrong model cannot set the bar, and only a reading under 70% of the best
    length is penalised.
    """
    top = max(r["score"] for r in readings)
    reference = max((len(r["text"].strip()) for r in readings if r["score"] >= 0.85 * top), default=0)
    if not reference:
        return max(readings, key=lambda r: r["score"])

    def worth(reading: dict) -> float:
        ratio = len(reading["text"].strip()) / reference
        # A few characters fewer is ordinary (spacing, one dropped mark); a
        # reading under 70% of the line has lost part of it.
        return reading["score"] * (1.0 if ratio >= 0.7 else ratio)

    return max(readings, key=worth)


def _best_readings(crops, tier1, tier2=()):
    """
    Best reading of each crop. Every crop is read by the tier-1 models; the ones
    whose best reading scores below EXPAND_BELOW are also read by the tier-2
    models, and the best reading overall wins (see _choose). Returns dicts
    aligned with `crops` (winning text, raw confidence, the language/model that
    won and the adjusted score used to pick it).
    """
    per_language = {lang.code: _recognize(crops, lang) for lang in tier1}

    pools = []
    for index in range(len(crops)):
        pool = []
        for language in tier1:
            text, confidence = per_language[language.code][index]
            pool.append(_reading(text, confidence, _score(text, confidence, language), language))
        pools.append(pool)
    best = [_choose(pool) for pool in pools]

    weak = [i for i, line in enumerate(best) if line["score"] < EXPAND_BELOW]
    if tier2 and weak:
        subset = [crops[i] for i in weak]
        extra = {lang.code: _recognize(subset, lang) for lang in tier2}
        for position, index in enumerate(weak):
            more = []
            for language in tier2:
                text, confidence = extra[language.code][position]
                more.append(_reading(text, confidence, _score(text, confidence, language), language))
            chosen = _choose([*pools[index], *more])
            if any(chosen is reading for reading in more):
                chosen["expanded"] = True
            best[index] = chosen
    return best


# Scripts that look so alike that one model reads the other's lines with confidence.
_SISTERS = (("te", "ka"),)


def _second_look(crops, best, tier2) -> int:
    """
    Uses what the page has already shown to re-check its doubtful lines.

    1. A language the tier-1 models cannot read has won lines on this page
       (confidently, from tier 2): every line NOT won by it gets read by its
       model as well. Tier 1 can be sure and wrong — a short line mostly of digits
       ("தொகை: 12,450.75") comes back from the wrong model at 0.94, and Cyrillic
       "Москва" comes back as the Latin look-alikes "MockBa" — and a fixed
       threshold cannot tell that from a good reading; the page can. The page's
       languages get a small prior (PAGE_PRIOR) in that comparison.
    2. Telugu and Kannada are close enough that each model reads the other's lines
       with confidence. If both turned up, the lines won by the minority one are
       re-read by the majority one, which gets the larger SISTER_PRIOR: on a page
       of Telugu, a stray "Kannada" line is almost certainly Telugu.
    """
    won: dict[str, int] = {}
    for line in best:
        if line.get("expanded") and line["confidence"] >= 0.9:
            won[line["lang"]] = won.get(line["lang"], 0) + 1
    found = set(won)
    available = {language.code: language for language in tier2}
    if not found:
        return 0

    wanted: dict[int, list[tuple[languages.Language, float]]] = {}
    for index, line in enumerate(best):
        tries: dict[str, float] = {}
        if line["score"] < SECOND_LOOK_BELOW:
            for code in found:
                if code != line["lang"]:
                    tries[code] = PAGE_PRIOR
        for first, second in _SISTERS:
            if first in found and second in found and line["lang"] in (first, second):
                major, minor = (first, second) if won[first] >= won[second] else (second, first)
                if line["lang"] == minor and won[minor] < won[major]:
                    tries = {major: SISTER_PRIOR}
        if tries:
            wanted[index] = [(available[c], bonus) for c, bonus in tries.items() if c in available]

    def crop_for(index: int):
        # A line that only read once turned over is looked at the same way up.
        return cv2.rotate(crops[index], cv2.ROTATE_180) if best[index].get("rotated") else crops[index]

    by_language: dict[str, list[int]] = {}
    for index, tries in wanted.items():
        for language, _ in tries:
            by_language.setdefault(language.code, []).append(index)
    readings = {code: dict(zip(indexes, _recognize([crop_for(i) for i in indexes], available[code])))
                for code, indexes in by_language.items()}

    changed = 0
    for index, tries in wanted.items():
        more = []
        for language, bonus in tries:
            text, confidence = readings[language.code][index]
            reading = _reading(text, confidence, _score(text, confidence, language), language)
            if text.strip() and reading["script_match"] >= 0.9:
                reading["score"] += bonus
            more.append(reading)
        chosen = _choose([best[index], *more])
        if chosen is not best[index]:
            chosen["expanded"] = True
            if best[index].get("rotated"):
                chosen["rotated"] = True
            best[index] = chosen
            changed += 1
    return changed


def _retry_upside_down(crops, best, tier1, tier2=(), below=ROTATE_RETRY_BELOW) -> int:
    """
    Re-reads the lines that came out badly with the crop turned 180 degrees,
    keeping the new reading only where it scores better.

    This replaces PaddleOCR's textline orientation classifier, which misreads
    non-Latin scripts as rotated. Only weak lines (score under `below`) and
    those not already turned pay for the second pass.
    """
    weak = [i for i, line in enumerate(best) if line["score"] < below and not line.get("rotated")]
    if not weak:
        return 0

    rotated = [cv2.rotate(crops[i], cv2.ROTATE_180) for i in weak]
    retried = _best_readings(rotated, tier1, tier2)

    fixed = 0
    for position, index in enumerate(weak):
        if retried[position]["score"] > best[index]["score"]:
            best[index] = retried[position]
            best[index]["rotated"] = True
            fixed += 1
    return fixed


def _read_page(image: np.ndarray, tier1, tier2=()):
    """
    Detects, orients and recognises one page.

    Returns (lines, working_image, meta). `working_image` is the image the line
    boxes refer to — it differs from the input when the page was rotated, and
    is what any overlay must be drawn on.
    """
    polys = _detect(image)
    meta = {"page_rotation": 0, "lines_flipped": 0}

    # A page on its side: turning it a quarter turn makes the lines horizontal.
    # If the page actually needed the other quarter turn, every line now sits
    # upside down, which the per-line retry below corrects.
    if AUTO_ROTATE and _mostly_vertical(polys):
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        polys = _detect(image)
        meta["page_rotation"] = 90

    crops, kept_polys = [], []
    for quad in polys:
        crop = crop_quad(image, quad)
        if crop is not None:
            crops.append(crop)
            kept_polys.append(quad)

    if not crops:
        return [], image, meta

    best = _best_readings(crops, tier1, tier2)
    _second_look(crops, best, tier2)
    if AUTO_ROTATE:
        meta["lines_flipped"] = _retry_upside_down(crops, best, tier1, tier2)
        if len(best) >= 2 and meta["lines_flipped"] / len(best) > 0.5:
            # Most lines only read once turned over: the whole page is upside down. So
            # the lines that did NOT flip (upside-down junk can score 0.78) are retried
            # too, whatever they scored; then the page is turned, and the boxes with
            # it, so the text comes out in reading order and not bottom to top.
            meta["lines_flipped"] += _retry_upside_down(crops, best, tier1, tier2, below=1.01)
            _second_look(crops, best, tier2)         # what the turned lines revealed about the page
            height, width = image.shape[:2]
            image = cv2.rotate(image, cv2.ROTATE_180)
            kept_polys = [np.array([[width - x, height - y] for x, y in quad.reshape(-1, 2)], dtype=np.float32)
                          for quad in kept_polys]
            meta["page_rotation"] = (meta["page_rotation"] + 180) % 360

    lines = []
    for quad, reading in zip(kept_polys, best):
        if not reading["text"].strip():
            continue
        reading.pop("score", None)
        reading["box"] = quad.reshape(-1, 2).tolist()
        lines.append(reading)
    return lines, image, meta


# --------------------------------------------------------------------------- #
# Reading order
# --------------------------------------------------------------------------- #

def _group_rows(lines: list[dict]) -> list[list[dict]]:
    """
    Groups boxed lines into rows by vertical overlap and sorts each row
    left-to-right. Rows carry the temporary "_cx"/"_cy"/"_top"/"_h" keys
    (row-relative geometry) so callers can also reconstruct columns; strip
    them with `_strip_geometry()` once done.
    """
    boxed = [l for l in lines if l.get("box")]
    if not boxed:
        return []

    for line in boxed:
        ys = [p[1] for p in line["box"]]
        xs = [p[0] for p in line["box"]]
        line["_top"] = min(ys)
        line["_cy"] = sum(ys) / len(ys)
        line["_cx"] = min(xs)
        line["_h"] = max(ys) - min(ys)

    boxed.sort(key=lambda l: l["_cy"])

    rows: list[list[dict]] = []
    for line in boxed:
        placed = False
        for row in rows:
            ref = row[0]
            tolerance = max(ref["_h"], line["_h"]) * 0.6
            if abs(line["_cy"] - ref["_cy"]) <= tolerance:
                row.append(line)
                placed = True
                break
        if not placed:
            rows.append([line])

    # Right-to-left scripts read the other way round, so a row whose text is
    # mostly RTL is ordered right-to-left instead.
    for row in rows:
        rtl = sum(1 for l in row if l.get("rtl")) > len(row) / 2
        row.sort(key=lambda l: l["_cx"], reverse=rtl)

    return rows


def _strip_geometry(lines: list[dict]) -> None:
    for line in lines:
        for key in ("_top", "_cy", "_cx", "_h"):
            line.pop(key, None)


def _layout_text(rows: list[list[dict]]) -> str:
    """
    Renders the page as plain text that keeps its 2-D layout.

    Each detected row becomes one output line; every item is placed at the
    character column matching its real horizontal position on the page, padded
    with spaces, so left/right/centre alignment is preserved (e.g. a header
    field on the left and a licence number on the right stay on the same line).
    Large vertical gaps between rows are turned into blank lines so the spacing
    down the page is roughly kept too.

    `rows` come from `_group_rows`, so each item still carries the temporary
    geometry keys "_cx" (left x) / "_cy" (centre y) / "_h" (height).
    """
    # Pixels-per-character, estimated from the recognised text itself so that
    # a pixel x-position maps to a sensible character column. Using the median
    # keeps one odd line from skewing the whole page.
    char_widths = []
    for row in rows:
        for item in row:
            box = item.get("box")
            text = item.get("text", "")
            if box and text.strip():
                xs = [p[0] for p in box]
                width = max(xs) - min(xs)
                if width > 0:
                    char_widths.append(width / len(text))
    char_widths.sort()
    char_px = char_widths[len(char_widths) // 2] if char_widths else 12.0
    if char_px <= 0:
        char_px = 12.0

    # Median line height, used to decide when a vertical gap is a blank line.
    heights = sorted(item["_h"] for row in rows for item in row if item.get("_h"))
    line_h = heights[len(heights) // 2] if heights else 0

    out_lines: list[str] = []
    prev_cy = None
    for row in rows:
        # Blank line(s) for a big vertical gap since the previous row.
        cy = sum(item["_cy"] for item in row) / len(row)
        if prev_cy is not None and line_h:
            gap = cy - prev_cy
            blanks = int(gap / line_h) - 1
            out_lines.extend([""] * max(0, min(blanks, 3)))
        prev_cy = cy

        # Place each item at its horizontal column.
        items = sorted(row, key=lambda l: l["_cx"])
        line = ""
        for item in items:
            col = int(round(item["_cx"] / char_px))
            if col < len(line) + 1:          # never overlap; keep >=1 space
                col = len(line) + 1 if line else 0
            line += " " * (col - len(line)) + item["text"]
        out_lines.append(line.rstrip())

    return "\n".join(out_lines)


def _format_table(rows: list[list[dict]]) -> str | None:
    """
    Reconstructs a plain-text table from grouped rows, aligning cells into
    columns so a tabular document (quotation, invoice, form) reads the way
    it looks on the page instead of as a flat line dump.

    Column positions are taken from the row with the most items (usually the
    header or the widest data row); every other row's items snap to the
    nearest of those x-positions. Returns None when the page doesn't look
    tabular, so callers can fall back to a plain line-by-line join.

    "Looks tabular" needs more than a couple of multi-item rows in isolation
    — a plain paragraph page can pick up a few of those from unrelated
    chrome (e.g. a phone status bar or a row of share/download icons), or
    from wrapped lines whose detector split off a trailing fragment. Two
    checks guard against reformatting a non-tabular page around that noise:
    a real share of all rows must be multi-item, and — the check that
    actually separates a table from fragmented paragraph text — each
    column's x-position must line up closely from row to row. A table's
    columns are aligned by design; a paragraph's leftover fragments land at
    whatever x each line happened to wrap at, which is effectively random.
    """
    multi_item_rows = [row for row in rows if len(row) >= 2]
    if len(multi_item_rows) < 2 or len(multi_item_rows) < len(rows) * 0.4:
        return None

    anchor_row = max(rows, key=len)
    anchor_xs = [item["_cx"] for item in anchor_row]
    n_cols = len(anchor_xs)
    if n_cols < 2:
        return None

    columns_x: list[list[float]] = [[] for _ in range(n_cols)]
    for row in rows:
        for item in row:
            idx = min(range(n_cols), key=lambda i: abs(item["_cx"] - anchor_xs[i]))
            columns_x[idx].append(item["_cx"])

    all_cx = [x for xs in columns_x for x in xs]
    page_width = max(all_cx) - min(all_cx) if all_cx else 0
    if page_width <= 0:
        return None

    secondary_cols = columns_x[1:]
    aligned = sum(1 for xs in secondary_cols
                  if len(xs) >= 2 and (max(xs) - min(xs)) <= page_width * 0.15)
    if aligned < len(secondary_cols) * 0.5:
        return None

    grid: list[list[str]] = []
    for row in rows:
        cells = [""] * n_cols
        for item in row:
            idx = min(range(n_cols), key=lambda i: abs(item["_cx"] - anchor_xs[i]))
            cells[idx] = (cells[idx] + " " + item["text"]).strip()
        grid.append(cells)

    widths = [max(len(row[i]) for row in grid) for i in range(n_cols)]
    return "\n".join(
        " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
        for row in grid
    )


def _draw_overlay(image: np.ndarray, lines: list[dict], out_path: str) -> None:
    """Writes a copy of the image with detected text boxes drawn on it."""
    canvas = image.copy()
    for line in lines:
        if not line.get("box"):
            continue
        pts = np.asarray(line["box"], dtype=np.int32).reshape(-1, 1, 2)
        good = line["confidence"] >= 0.7
        colour = (60, 170, 60) if good else (40, 140, 230)  # BGR
        cv2.polylines(canvas, [pts], True, colour, 2)
    cv2.imwrite(out_path, canvas)


def _label_languages(lines: list[dict]) -> None:
    """
    Names each line's language, in place.

    The recogniser that won a line says which SCRIPT it can write, not which
    language the text is in (one Devanagari model reads Hindi, Marathi, Nepali
    and Sanskrit). So the language is identified from the text — per script, over
    the whole page's text in that script, then per line where a line carries its
    own evidence (a Hindi line and a Marathi line on one page). This only labels
    the result; it never changes what was read. The recogniser's own code stays
    in "model_lang" (the document-level hints use it).
    """
    by_script: dict[str, list[str]] = {}
    models: dict[str, dict[str, int]] = {}
    for line in lines:
        line["model_lang"] = line["lang"]
        if line.get("script"):
            by_script.setdefault(line["script"], []).append(line["text"])
            tally = models.setdefault(line["script"], {})
            tally[line["lang"]] = tally.get(line["lang"], 0) + 1

    japanese = any(language_id.has_kana(l["text"]) for l in lines)
    page_code: dict[str, str] = {}
    for script, texts in by_script.items():
        if script in ("han", "kana"):
            page_code[script] = "ja" if japanese else "zh"
        else:
            own = [c for c in models[script] if languages.get(c) and script in languages.get(c).scripts]
            default = languages.iso_code(max(own, key=models[script].get)) if own else None
            page_code[script] = language_id.identify(script, "\n".join(texts), default)

    for line in lines:
        script = line.get("script")
        if script in ("han", "kana"):
            code = page_code[script]
        elif script == "devanagari":
            # One Devanagari page can hold Hindi and Marathi, so a line that carries
            # its own evidence is named by it; a line with none takes the page's
            # language. (Short lines make this a heuristic: ocr/README.md.)
            code = language_id.identify(script, line["text"], page_code[script])
        elif script:
            code = page_code[script]
        else:                                    # digits and punctuation only
            code = languages.iso_code(line["lang"])
        line["lang"] = code
        line["lang_label"] = languages.label_for(code)
        line["rtl"] = languages.is_rtl(code) or (script == "arabic")


def _flag_lines(lines: list[dict]) -> bool:
    """
    Flags, in place, the lines that cannot be trusted. Flagged, never "corrected":
    text is not guessed.

    low_confidence:  the model was not sure.
    suspicious:      the model was very unsure, or wrote mostly in a script it
                     cannot write, or the text breaks the structure rules of its
                     script (ocr/validation.py) — a vowel sign with no letter to
                     attach to, a digit inside a word.
    structure_issues: how many words broke those rules.

    Returns True when the Devanagari on the page has not one recognisable word in
    it: Devanagari-LOOKING junk, which is what the Hindi model makes of Bengali,
    Gujarati and Gurmukhi (no PP-OCR model exists for them). Its lines are all
    flagged suspicious.
    """
    for line in lines:
        broken = validation.structure_issues(line["text"])[0] + validation.symbol_noise(line["text"])
        line["structure_issues"] = broken
        line["low_confidence"] = line["confidence"] < LOW_CONFIDENCE
        line["suspicious"] = (line["script_match"] < 0.6 or line["confidence"] < SUSPICIOUS_BELOW
                              or broken > 0)

    devanagari = [line for line in lines if line.get("script") == "devanagari"]
    mean = sum(line["confidence"] for line in devanagari) / len(devanagari) if devanagari else 1.0
    # Two signals must agree, so a genuine page of names and numbers (no common word
    # in it) that the model read with confidence is not condemned: the junk the Hindi
    # model makes of Bengali / Gujarati / Gurmukhi reads at 0.64-0.83 on average.
    if mean < 0.92 and validation.devanagari_looks_like_junk([line["text"] for line in devanagari]):
        for line in devanagari:
            line["suspicious"] = True
        return True
    return False


def _language_summary(lines: list[dict]) -> list[dict]:
    """Which languages actually won lines, most used first."""
    tally: dict[str, dict] = {}
    for line in lines:
        entry = tally.setdefault(line["lang"], {
            "code": line["lang"], "label": line["lang_label"], "lines": 0})
        entry["lines"] += 1

    total = len(lines) or 1
    summary = sorted(tally.values(), key=lambda e: -e["lines"])
    for entry in summary:
        entry["share"] = round(entry["lines"] / total, 3)
    return summary


def _script_summary(lines: list[dict]) -> list[dict]:
    tally: dict[str, int] = {}
    for line in lines:
        if line.get("script"):
            tally[line["script"]] = tally.get(line["script"], 0) + 1
    return [{"script": s, "label": languages.SCRIPT_LABELS.get(s, s), "lines": n}
            for s, n in sorted(tally.items(), key=lambda kv: -kv[1])]


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def extract_text(image_path: str,
                 lang: str | None = None,
                 preprocess: bool = True,
                 visualize: bool = False,
                 output_dir: str | None = None,
                 prefer_langs=(),
                 source_name: str | None = None) -> dict:
    """
    Runs the full pipeline on one image.

    `lang` is a code from `languages.LANGUAGES`, or "auto" (the default) to let
    each line be read by whichever model fits it best — see the module docstring.
    `prefer_langs` are recogniser codes ("ta") a document has already turned out
    to use, so a later page reads them in tier 1 instead of discovering them
    again. `source_name` only labels the log.

    Returns:
        {
          "text": "...",                # in reading order; aligned into
                                         # columns with " | " when the page
                                         # looks tabular (see _format_table)
          "lines": [{text, confidence, box, lang, lang_label, script, model,
                     model_lang, script_match, low_confidence, suspicious}, ...],
          "confidence": 0.91,           # mean over kept lines
          "line_count": 12,
          "dropped_lines": 1,
          "discarded": [{text, confidence}, ...],   # below OCR_MIN_CONFIDENCE
          "requested_lang": "auto",
          "languages": [{code, label, lines, share}, ...],   # what was found
          "scripts": [{script, label, lines}, ...],
          "models_used": ["PP-OCRv6_medium_rec", "ta_PP-OCRv5_mobile_rec"],
          "low_confidence_lines": 0, "suspicious_lines": 0,
          "unsupported_script_suspected": false,
          "warnings": ["..."],
          "orientation": {page_rotation, lines_flipped},
          "quality": {...},             # preprocessing report
          "overlay_file": "abc.png"     # only when visualize=True
        }
    """
    requested = (lang or DEFAULT_LANG).strip() or DEFAULT_LANG
    tier1, tier2 = resolve_tiers(requested, prefer_langs)
    output_dir = output_dir or os.path.dirname(image_path)
    name = source_name or os.path.basename(image_path)

    # ---- 1. preprocess (optional) ----------------------------------------- #
    quality: dict = {}
    if preprocess:
        cleaned_path = os.path.join(
            output_dir, "pre_%s.png" % uuid.uuid4().hex[:12])
        image, quality, _ = preprocess_image(image_path, cleaned_path)
    else:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Could not read image: %s" % image_path)
        quality = {"steps_applied": []}

    # ---- 2. detection + per-line recognition ------------------------------ #
    parsed, working_image, orientation = _read_page(image, tier1, tier2)

    # ---- 3. confidence filtering ------------------------------------------ #
    kept_raw = [l for l in parsed if l["confidence"] >= MIN_CONFIDENCE]
    discarded = [{"text": l["text"], "confidence": l["confidence"]}
                 for l in parsed if l["confidence"] < MIN_CONFIDENCE]
    dropped = len(discarded)

    # ---- 3b. name the languages, flag what cannot be trusted --------------- #
    _label_languages(kept_raw)
    junk_devanagari = _flag_lines(kept_raw)

    # ---- 4. reading order + text rendering -------------------------------- #
    rows = _group_rows(kept_raw)
    ordered = [line for row in rows for line in row]

    # Decide the text rendering while the geometry keys are still present:
    #   OCR_RECONSTRUCT_TABLES=1 -> aligned " | " columns (opt-in)
    #   OCR_LAYOUT=1 (default)   -> reproduce the page's 2-D layout with spaces
    #   otherwise                -> plain one-item-per-line dump
    if RECONSTRUCT_TABLES:
        text = _format_table(rows)
        if text is None:
            text = _layout_text(rows) if LAYOUT else "\n".join(l["text"] for l in ordered)
    elif LAYOUT:
        text = _layout_text(rows)
    else:
        text = "\n".join(l["text"] for l in ordered)

    _strip_geometry(ordered)

    unboxed = [l for l in kept_raw if not l.get("box")]
    kept = ordered + unboxed

    # Append any unboxed lines (rare) that the layout pass could not place.
    if unboxed:
        extra = "\n".join(l["text"] for l in unboxed)
        text = (text + "\n" + extra) if text else extra
    mean_conf = (round(sum(l["confidence"] for l in kept) / len(kept), 4)
                 if kept else 0.0)

    low = sum(1 for l in kept if l["low_confidence"])
    suspicious = sum(1 for l in kept if l["suspicious"])
    doubtful = sum(1 for l in kept if l["suspicious"] or l["low_confidence"])
    unsupported = junk_devanagari or (len(kept) >= 2 and doubtful / len(kept) >= UNSUPPORTED_SHARE)
    if unsupported:                       # a page that cannot be trusted has no line that can
        for line in kept:
            line["suspicious"] = True
        suspicious = len(kept)
    warnings = []
    if unsupported:
        warnings.append(
            "Most of this page could not be read reliably. It may be written in a script the local "
            "OCR models do not cover (Bengali, Gujarati, Malayalam, Gurmukhi/Punjabi); the text "
            "below should not be trusted. PaddleOCR-VL (OCR_VL_MODE) can read such pages.")
    elif low:
        warnings.append("%d of %d lines are low confidence (below %.2f) and may be misread."
                        % (low, len(kept), LOW_CONFIDENCE))
    if dropped:
        warnings.append("%d unreadable line(s) were left out." % dropped)

    models_used = sorted({l["model"] for l in kept if l.get("model")})
    payload = {
        "text": text,
        "lines": kept,
        "confidence": mean_conf,
        "line_count": len(kept),
        "dropped_lines": dropped,
        "discarded": discarded[:20],
        "quality": quality,
        "requested_lang": requested,
        "languages": _language_summary(kept),
        "scripts": _script_summary(kept),
        "models_used": models_used,
        "low_confidence_lines": low,
        "suspicious_lines": suspicious,
        "unsupported_script_suspected": unsupported,
        "warnings": warnings,
        "orientation": orientation,
    }

    log.info("[OCR] %s: %d text regions | %s | models: %s | avg confidence %.2f | low-confidence %d, suspicious %d%s",
             name, len(kept),
             ", ".join("%s %d" % (e["label"], e["lines"]) for e in payload["languages"]) or "no text",
             ", ".join(models_used) or "-", mean_conf, low, suspicious,
             " | UNSUPPORTED SCRIPT SUSPECTED" if unsupported else "")
    for entry in kept:
        if entry["suspicious"]:
            log.debug("[OCR] %s: suspicious region (confidence %.2f, script match %.2f)",
                      name, entry["confidence"], entry["script_match"])

    # ---- 5. optional bounding-box visualisation --------------------------- #
    if visualize and kept:
        overlay_name = "overlay_%s.png" % uuid.uuid4().hex[:12]
        _draw_overlay(working_image, kept,
                      os.path.join(output_dir, overlay_name))
        payload["overlay_file"] = overlay_name

    return payload
