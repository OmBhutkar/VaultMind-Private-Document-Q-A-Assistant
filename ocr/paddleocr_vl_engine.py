"""
PaddleOCR-VL behind the same OCR interface.

PaddleOCR-VL is a 0.9B vision-language model that reads a whole page at once and
claims ~100 languages, including scripts no PP-OCR recognition model exists for —
Bengali, Gujarati, Gurmukhi (Punjabi) and Malayalam, which the line router
(ocr/processor.py) can only answer with junk. MEASURED here (PaddleOCR-VL-1.6, the
35 sample images): Bengali came back exactly; Gujarati and Punjabi came back as
junk in Devanagari and Malayalam as junk in Telugu/Tamil (text similarity 0.20-0.25),
and Tamil, which the router reads exactly, came back with a wrong vowel. So it is a
rescue for the scripts nothing else reads, not a better reader, and its answer is only
believed when it is in such a script (`reads_an_uncovered_script`). It is also heavy:
about 4.5 minutes to load and 1-3 minutes per page on a CPU (seconds on a GPU), a ~2 GB
download, and a dependency set (`paddleocr[doc-parser]`) that must not be installed
blindly — see ocr/README.md. So it is OPT-IN:

    OCR_VL_MODE=off        never                                  (default on local_cpu)
    OCR_VL_MODE=fallback   only for a page the line router flagged as unreadable
                           (an unsupported script) — the right use on a CPU
    OCR_VL_MODE=always     every page, instead of the line router (a GPU)

Everything runs locally: nothing is sent anywhere. If PaddleOCR-VL is requested but
cannot be loaded (extras not installed, model not downloadable), a single clear
warning is logged and the router's own result — flagged as unreliable where it is —
is used instead; an upload never fails because of it.

Unlike the line router, PaddleOCR-VL reports no per-line confidence, so its regions
have `confidence: None`; they are still checked against the structure rules of their
script (ocr/validation.py) and flagged when they break them.
"""

from __future__ import annotations

import logging
import re
import threading

from . import language_id, languages, result_formatter, settings, validation

log = logging.getLogger("ocr")

MODEL_NAME = "PaddleOCR-VL"
INSTALL_HINT = ('Install it into a SEPARATE environment, or accept that it changes PyYAML and pulls in openai/lxml '
                '("py -m pip install \\"paddleocr[doc-parser]\\""); then "py setup_ocr_models.py --vl" downloads the model.')

_pipeline = None
_failure: str | None = None
_lock = threading.Lock()
_predict_lock = threading.Lock()


def get_pipeline():
    """The shared PaddleOCR-VL pipeline, loaded on first use. Raises RuntimeError
    (with the reason and how to fix it) if it cannot be."""
    global _pipeline, _failure
    with _lock:
        if _pipeline is not None:
            return _pipeline
        if _failure:
            raise RuntimeError(_failure)
        try:
            from paddleocr import PaddleOCRVL
            _pipeline = PaddleOCRVL(**({"device": settings.DEVICE} if settings.DEVICE else {}))
        except Exception as exc:                                # noqa: BLE001 - anything: missing extras, no network, ...
            _failure = f"PaddleOCR-VL could not be loaded ({type(exc).__name__}: {str(exc)[:160]}). {INSTALL_HINT}"
            log.warning("[OCR] %s", _failure)
            raise RuntimeError(_failure) from exc
        log.info("[OCR] PaddleOCR-VL loaded")
        return _pipeline


def available() -> bool:
    """Whether PaddleOCR-VL can be used (loads it if it has not been tried yet)."""
    try:
        get_pipeline()
        return True
    except RuntimeError:
        return False


def wanted(router_result: dict | None) -> bool:
    """Should this page go to PaddleOCR-VL? `router_result` is the line router's
    result for it (None when it has not run)."""
    if settings.VL_MODE == "always":
        return True
    return settings.VL_MODE == "fallback" and bool(router_result and router_result.get("unsupported_script_suspected"))


def reads_an_uncovered_script(page: dict) -> bool:
    """
    Whether a VL page is believable as a rescue of a page the line router gave up on.

    The router has already tried every PP-OCR model on that page and none could read
    it. So a PaddleOCR-VL answer in a script those models cover (Devanagari, Tamil,
    Telugu, Latin, ...) is almost certainly the same failure again, in fluent form:
    measured with the real model, Gujarati came back as Devanagari, Punjabi as
    Devanagari and Malayalam as Telugu/Tamil — all junk. Only an answer in one of the
    scripts NO local model covers (Bengali, Gujarati, Gurmukhi, Malayalam) is new
    information — and the one that was right in testing (Bengali) is exactly that.
    """
    counts = languages.script_histogram(page.get("text") or "")
    if not counts or page.get("unsupported_script_suspected"):
        return False
    dominant = max(counts, key=counts.get)
    return dominant not in languages.OCR_SCRIPTS


# --------------------------------------------------------------------------- #
# Reading a page
# --------------------------------------------------------------------------- #

_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")


def _block_lines(content: str) -> list[str]:
    """The lines of one parsed block. A table comes back as HTML: it becomes rows,
    the way an HTML page's tables do (readers/web.py); anything else is its text
    without markdown decoration."""
    if "<table" in content.lower():
        try:
            from readers import web
            return [line for line in web.html_lines(content) if line.strip()]
        except Exception:                                       # noqa: BLE001
            content = re.sub(r"<[^>]+>", " ", content)
    lines = []
    for line in _MARKDOWN_IMAGE.sub("", content).splitlines():
        line = _HEADING.sub("", line).strip()
        if line:
            lines.append(line)
    return lines


def _blocks(result) -> list[dict]:
    """[{text, bbox}] from one PaddleOCR-VL result, in reading order."""
    data = getattr(result, "json", None)
    data = (data.get("res", data) if isinstance(data, dict) else None) or {}
    blocks = []
    for block in data.get("parsing_res_list") or []:
        content = block.get("block_content") or block.get("content") or ""
        if not content.strip() or (block.get("block_label") or "") in ("image", "figure", "seal"):
            continue
        blocks.append({"lines": _block_lines(content), "bbox": block.get("block_bbox")})
    if not blocks:                                              # no block list: the page's markdown as a whole
        markdown = getattr(result, "markdown", None) or {}
        text = markdown.get("markdown_texts", "") if isinstance(markdown, dict) else str(markdown)
        blocks = [{"lines": _block_lines(text), "bbox": None}]
    return blocks


def read_page(image_path: str, page_number: int = 1) -> dict:
    """One page image -> a page dict (ocr/result_formatter), read by PaddleOCR-VL."""
    pipeline = get_pipeline()
    with _predict_lock:
        results = list(pipeline.predict(image_path))

    regions, lines = [], []
    for result in results:
        for block in _blocks(result):
            for text in block["lines"]:
                lines.append(text)
                script = languages.dominant_script(text)
                broken, _ = validation.structure_issues(text)
                bbox = [int(v) for v in block["bbox"]] if block.get("bbox") and len(block["bbox"]) == 4 else None
                regions.append({
                    "text": text, "confidence": None, "script_key": script,
                    "script": languages.SCRIPT_LABELS.get(script, script), "language": None,
                    "low_confidence": False, "suspicious": broken > 0, "structure_issues": broken,
                    "model": MODEL_NAME, "bbox": bbox})

    # Name each region's language from its script, using the page's text in that script.
    by_script: dict[str, list[str]] = {}
    for region in regions:
        if region["script_key"]:
            by_script.setdefault(region["script_key"], []).append(region["text"])
    japanese = any(language_id.has_kana(text) for text in lines)
    code_for = {script: ("ja" if japanese else "zh") if script in ("han", "kana")
                else language_id.identify(script, "\n".join(texts)) for script, texts in by_script.items()}
    for region in regions:
        region["language"] = code_for.get(region.pop("script_key"))

    text = "\n".join(lines)
    extras = result_formatter.text_page_extras(text)
    warnings = ["Read with PaddleOCR-VL, which gives no per-line confidence: check the text against the page."]

    # PaddleOCR-VL is not infallible on these scripts: measured here, it read Bengali
    # exactly but answered Gujarati and Gurmukhi with Devanagari-looking junk (even
    # inventing a plausible "नाम: रमेश कुमार"). The same honesty check as the line
    # router's applies: text that is not made of words is flagged, not trusted.
    junk = validation.devanagari_looks_like_junk([r["text"] for r in regions if r["script"] == "Devanagari"])
    if junk:
        for region in regions:
            if region["script"] == "Devanagari":
                region["suspicious"] = True
        warnings.insert(0, "Even PaddleOCR-VL could not read this page: the text is not made of recognisable words "
                           "and should not be trusted.")
    return {
        "page_number": page_number, "text": text, "confidence": None, "line_count": len(lines),
        "source": "vl", **extras, "regions": regions,
        "low_confidence_regions": 0, "suspicious_regions": sum(1 for r in regions if r["suspicious"]),
        "unsupported_script_suspected": junk, "models": [MODEL_NAME], "model_langs": [],
        "warnings": warnings,
    }
