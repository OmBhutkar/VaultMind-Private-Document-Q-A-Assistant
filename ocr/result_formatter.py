"""
Turns the engine's raw results into the shapes the rest of the app stores and shows.

    page_from_result(result, n)   one OCR'd page  -> a page dict with its regions
    text_page_extras(text)        one page read from a PDF text layer / a text file
    summarize(pages)              all the pages     -> what to say about the document
    log_document(name, summary)   the structured "[OCR] ..." lines

A page dict is what modules/document_manager stores per page:

    {"page_number": 1, "text": "...", "confidence": 0.97, "line_count": 4,
     "languages": [{"code": "ta", "label": "Tamil", "lines": 4}],
     "scripts": ["Tamil"],
     "regions": [{"text": "...", "confidence": 0.98, "language": "ta", "script": "Tamil",
                  "low_confidence": false, "suspicious": false, "structure_issues": 0,
                  "model": "ta_PP-OCRv5_mobile_rec", "bbox": [x0, y0, x1, y1]}, ...],
     "low_confidence_regions": 0, "suspicious_regions": 0,
     "unsupported_script_suspected": false, "warnings": [], "models": ["ta_PP-OCRv5_mobile_rec"]}

Only OCR'd pages have regions; a page read from a text layer or a text file is
exact and has none. Nothing here changes any text.
"""

from __future__ import annotations

import logging

from . import language_id, languages

log = logging.getLogger("ocr")

# Region text is kept whole, but a page with an absurd number of regions (a
# spreadsheet photographed whole) stores only this many, flags included.
MAX_REGIONS_PER_PAGE = 600


def _bbox(box) -> list[int] | None:
    if not box:
        return None
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


def compact_regions(lines: list[dict]) -> list[dict]:
    return [{
        "text": line.get("text", ""),
        "confidence": line.get("confidence"),
        "language": line.get("lang"),
        "script": languages.SCRIPT_LABELS.get(line.get("script"), line.get("script")),
        "low_confidence": bool(line.get("low_confidence")),
        "suspicious": bool(line.get("suspicious")),
        "structure_issues": line.get("structure_issues", 0),
        "model": line.get("model"),
        "bbox": _bbox(line.get("box")),
    } for line in lines[:MAX_REGIONS_PER_PAGE]]


def page_from_result(result: dict, page_number: int) -> dict:
    """One page dict from engine.extract_text()'s result (missing fields tolerated)."""
    lines = result.get("lines") or []
    page = {
        "page_number": page_number,
        "text": result.get("text", ""),
        "confidence": result.get("confidence", 0.0),
        "line_count": result.get("line_count", len(lines)),
    }                                   # no "source": an OCR'd page is the one that has none
    if lines:
        page.update({
            "languages": [{"code": e["code"], "label": e["label"], "lines": e["lines"]}
                          for e in result.get("languages") or []],
            "scripts": [e["label"] for e in result.get("scripts") or []],
            "regions": compact_regions(lines),
            "low_confidence_regions": result.get("low_confidence_lines", 0),
            "suspicious_regions": result.get("suspicious_lines", 0),
            "unsupported_script_suspected": bool(result.get("unsupported_script_suspected")),
            "warnings": list(result.get("warnings") or []),
            "models": list(result.get("models_used") or []),
            "model_langs": sorted({line["model_lang"] for line in lines if line.get("model_lang")}),
        })
    if result.get("dropped_lines"):
        page["dropped_lines"] = result["dropped_lines"]
    return page


def text_page_extras(text: str) -> dict:
    """languages / scripts of a page whose text did not come from OCR (a PDF text
    layer): named from the characters themselves."""
    by_script: dict[str, list[str]] = {}
    for line in text.splitlines():
        script = languages.dominant_script(line)
        if script:
            by_script.setdefault(script, []).append(line)
    found = []
    for script, lines in sorted(by_script.items(), key=lambda kv: -len(kv[1])):
        code = ("ja" if language_id.has_kana(text) else "zh") if script in ("han", "kana") \
            else language_id.identify(script, "\n".join(lines)) or language_id.DEFAULT_FOR_SCRIPT.get(script)
        found.append({"code": code, "label": languages.label_for(code), "lines": len(lines)})
    merged: dict[str, dict] = {}
    for entry in found:
        into = merged.setdefault(entry["code"], dict(entry, lines=0))
        into["lines"] += entry["lines"]
    return {"languages": sorted(merged.values(), key=lambda e: -e["lines"]),
            "scripts": [languages.SCRIPT_LABELS.get(s, s) for s in by_script]}


# --------------------------------------------------------------------------- #
# Whole document
# --------------------------------------------------------------------------- #

def summarize(pages: list[dict]) -> dict:
    """
    What to tell the user about a document's text: the languages and scripts found
    (most used first), how many characters, which engines read it, and whether any
    of it should not be trusted.

    status:  "ok"      nothing to flag
             "review"  some regions are low confidence or suspicious
             "unreliable"  most of a page could not be read (an unsupported script)
    """
    tally: dict[str, dict] = {}
    scripts: list[str] = []
    models: list[str] = []
    sources: set[str] = set()
    low = suspicious = characters = 0
    unsupported_pages: list[int] = []
    warnings: list[str] = []

    for page in pages:
        text = page.get("text") or ""
        characters += len(text)
        sources.add(page.get("source", "ocr"))     # an OCR'd page has no "source" key
        extras = page if page.get("languages") is not None else {**page, **text_page_extras(text)}
        for entry in extras.get("languages") or []:
            into = tally.setdefault(entry["code"], {"code": entry["code"], "label": entry["label"], "lines": 0})
            into["lines"] += entry.get("lines", 0)
        for label in extras.get("scripts") or []:
            if label not in scripts:
                scripts.append(label)
        for model in page.get("models") or []:
            if model not in models:
                models.append(model)
        low += page.get("low_confidence_regions", 0)
        suspicious += page.get("suspicious_regions", 0)
        if page.get("unsupported_script_suspected"):
            unsupported_pages.append(page["page_number"])
        for warning in page.get("warnings") or []:
            if warning not in warnings:
                warnings.append(warning)

    total = sum(e["lines"] for e in tally.values()) or 1
    found = sorted(tally.values(), key=lambda e: -e["lines"])
    for entry in found:
        entry["share"] = round(entry["lines"] / total, 3)

    status = "unreliable" if unsupported_pages else "review" if (low or suspicious) else "ok"
    return {
        "status": status,
        "languages": found,
        "language_labels": [e["label"] for e in found],
        "primary_language": found[0]["code"] if found else None,
        "scripts": scripts,
        "pages": len(pages),
        "characters": characters,
        "low_confidence_regions": low,
        "suspicious_regions": suspicious,
        "unreliable_pages": unsupported_pages,
        "engines": sorted(sources),
        "models": models,
        "warnings": warnings,
    }


def log_document(name: str, pages: list[dict], summary: dict) -> None:
    """The structured, never-huge log of one document (no OCR text is printed)."""
    log.info("[OCR] File: %s", name)
    log.info("[OCR] Pages: %d", summary["pages"])
    log.info("[OCR] Detected scripts: %s", ", ".join(summary["scripts"]) or "none")
    if summary["languages"]:
        log.info("[OCR] Languages: %s", ", ".join("%s %d" % (e["label"], e["lines"]) for e in summary["languages"]))
    for model in summary["models"]:
        log.info("[OCR] Model: %s", model)
    for page in pages:
        if page.get("regions") is not None:
            counts = {}
            for region in page["regions"]:
                label = languages.label_for(region["language"]) if region.get("language") else "?"
                counts[label] = counts.get(label, 0) + 1
            confidence = page.get("confidence")
            log.info("[OCR] Page %d: %d text regions (%s) | avg confidence %s%s",
                     page["page_number"], len(page["regions"]),
                     ", ".join("%s %d" % item for item in counts.items()),
                     "%.2f" % confidence if confidence is not None else "n/a (PaddleOCR-VL)",
                     " | UNSUPPORTED SCRIPT SUSPECTED" if page.get("unsupported_script_suspected") else "")
        else:
            log.info("[OCR] Page %d: read from %s | %d characters", page["page_number"],
                     "its text layer" if page.get("source") == "text_layer" else page.get("source", "text"),
                     len(page.get("text") or ""))
    confidences = [p["confidence"] for p in pages if p.get("regions") is not None and p.get("confidence")]
    if confidences:
        log.info("[OCR] Average confidence: %.2f", sum(confidences) / len(confidences))
    if summary["status"] == "ok":
        log.info("[OCR] Completed successfully")
    else:
        log.warning("[OCR] Completed with warnings: %d low-confidence, %d suspicious region(s)%s",
                    summary["low_confidence_regions"], summary["suspicious_regions"],
                    " | unreliable page(s): %s" % ", ".join(map(str, summary["unreliable_pages"]))
                    if summary["unreliable_pages"] else "")
