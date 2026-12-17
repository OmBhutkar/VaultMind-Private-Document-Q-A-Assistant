"""
Readers for every uploadable format that is not an image or a PDF.

OCR guesses at pixels; these formats already contain their text, so it is read
exactly — a Word file, a spreadsheet, a slide deck, a saved web page, an e-mail,
an e-book, plain text and data files. Each reader returns the pages of its file
laid out the way an OCR'd page is (see readers/common.py), so everything after
upload — cleaning, field extraction, alerts, chat — treats every format alike.

    pages = readers.read("/path/policy.docx", "docx")
    # [{"page_number": 1, "text": "...", "confidence": 1.0, "line_count": 12, "source": "text"}, ...]

    docx docm odt rtf          Word and similar            readers/ooxml.py, odf.py, plain.py
    xlsx xlsm ods csv tsv      spreadsheets and tables     readers/ooxml.py, odf.py, plain.py
    pptx pptm odp              slide decks                 readers/ooxml.py, odf.py
    html htm xhtml mhtml mht   web pages and saved pages   readers/web.py
    eml epub                   e-mail and e-books          readers/web.py
    txt text log md markdown   text                        readers/plain.py
    json xml yaml yml

A file that is mostly pictures (a scan pasted into Word) has too little text of
its own, so its pictures are read with OCR instead — the OCR engine is passed
in by the caller (modules/ocr_pipeline.py); nothing here imports it.
"""

from __future__ import annotations

import logging
from typing import Callable

import config
from readers import odf, ooxml, plain, web
from readers.common import ReaderError, finish

logger = logging.getLogger(__name__)

_READERS: dict[str, Callable[[str], object]] = {
    **dict.fromkeys(("docx", "docm"), ooxml.read_docx),
    **dict.fromkeys(("pptx", "pptm"), ooxml.read_pptx),
    **dict.fromkeys(("xlsx", "xlsm"), ooxml.read_xlsx),
    **dict.fromkeys(("odt", "ods", "odp"), odf.read_odf),
    "rtf": plain.read_rtf,
    "csv": lambda path: plain.read_csv(path, "csv"),
    "tsv": lambda path: plain.read_csv(path, "tsv"),
    **dict.fromkeys(("html", "htm", "xhtml"), web.read_html),
    **dict.fromkeys(("mhtml", "mht"), web.read_mhtml),
    "eml": web.read_eml,
    "epub": web.read_epub,
    **dict.fromkeys(("txt", "text", "log", "yaml", "yml"), plain.read_text),
    **dict.fromkeys(("md", "markdown"), plain.read_markdown),
    "json": plain.read_json,
    "xml": plain.read_xml,
}


def can_read(extension: str) -> bool:
    return extension in _READERS


def _page(number: int, text: str, confidence: float = 1.0, source: str = "text") -> dict:
    return {"page_number": number, "text": text, "confidence": confidence,
            "line_count": text.count("\n") + 1 if text else 0, "source": source}


def read(path: str, extension: str, ocr_image: Callable[[bytes, str], dict | None] | None = None) -> list[dict]:
    """
    The pages of one file, as dicts like the OCR pipeline's. `extension` is the
    file's, lower case without the dot. `ocr_image(data, name)`, if given, reads
    the text of a picture (returning the OCR engine's result dict, or None for
    a picture not worth reading); it is used only for a file with almost no text.

    Raises ReaderError, with a message fit to show the user, for a file that is
    damaged, not what its extension says, or has no text at all.
    """
    reader = _READERS.get(extension)
    if reader is None:
        raise ReaderError(f"Files of this type (.{extension}) can't be read.")
    try:
        extracted = reader(path)
    except ReaderError:
        raise
    except RecursionError as exc:
        raise ReaderError(f"This .{extension} file is nested too deeply to read.") from exc
    except Exception as exc:
        logger.exception("Could not read a .%s file", extension)
        raise ReaderError(f"This .{extension} file could not be read. It may be damaged.") from exc

    texts = finish(extracted)
    pages = [_page(number, text) for number, text in enumerate(texts, start=1)]

    if (ocr_image is not None and extracted.images is not None
            and sum(len(t.split()) for t in texts) < config.OCR_FALLBACK_MIN_WORDS):
        pages.extend(_read_pictures(extracted.images, ocr_image, start=len(pages) + 1))

    if not any(p["text"].strip() for p in pages):
        raise ReaderError("No readable text was found in this file.")
    return pages


def _read_pictures(images, ocr_image, start: int) -> list[dict]:
    pages = []
    for index, (name, data) in enumerate(images()):
        if index >= config.MAX_OCR_IMAGES:
            break
        try:
            result = ocr_image(data, name)
        except Exception:
            logger.exception("Could not read the picture %s", name)
            continue
        text = ((result or {}).get("text") or "").strip()
        if text:
            page = _page(start + len(pages), text, float(result.get("confidence") or 0.0), "ocr")
            # What the OCR engine knew about the picture (regions, languages, flags) travels with it.
            page.update({key: value for key, value in result.items() if key not in page and key != "page_number"})
            pages.append(page)
    return pages
