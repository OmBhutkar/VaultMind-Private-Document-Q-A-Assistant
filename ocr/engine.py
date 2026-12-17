"""
The one interface the rest of the app uses to read a document.

    from ocr import engine
    result = engine.extract("/path/policy.pdf", "policy.pdf")

    result == {
        "pages":   [ {page_number, text, confidence, source, languages, scripts, regions, ...}, ... ],
        "summary": {status, languages, scripts, pages, characters, low_confidence_regions,
                    suspicious_regions, unreliable_pages, engines, models, warnings, ...},
        "language": "ta", "script": "Tamil",       # the document's main ones
    }

Callers never need to know which model read what. Behind this call:

  image (jpg png webp bmp tif gif)   OCR, language chosen per line      ocr/processor.py
  PDF                                text layer when it is plain Latin text, else OCR
  Word, Excel, PowerPoint, HTML,     read directly, no OCR               readers/
   text, e-mail, e-books ...
  a page the line router could       PaddleOCR-VL, if enabled            ocr/paddleocr_vl_engine.py
   not read (OCR_VL_MODE)

The language is never chosen by the user and never translated: the text comes
back exactly as written, in the script it was written in.
"""

from __future__ import annotations

from . import result_formatter


def extract(path: str, filename: str, on_page=None) -> dict:
    """Reads one document (any supported type) -> {"pages", "summary", "language", "script"}.

    Raises modules.ocr_pipeline.OcrPipelineError for a file that cannot be read at
    all. `on_page(done, total)` reports progress through a multi-page file."""
    # Imported here: modules.ocr_pipeline imports this package.
    from modules import ocr_pipeline

    pages = ocr_pipeline.process_document(path, filename, on_page=on_page)
    summary = result_formatter.summarize(pages)
    result_formatter.log_document(filename, pages, summary)
    return {
        "pages": pages,
        "summary": summary,
        "language": summary["primary_language"],
        "script": summary["scripts"][0] if summary["scripts"] else None,
    }
