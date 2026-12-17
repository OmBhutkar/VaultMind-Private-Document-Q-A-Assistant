"""
Turns an uploaded file into pages of text: [{page_number, text, confidence, ...}].

  image (jpg png)     read with the OCR engine (ocr/processor.py): each line is read by
                      the model that fits it, so a page can mix scripts (ocr/README.md)
  image (webp bmp     decoded with Pillow first (each frame of a multi-page TIFF
   tif gif)           or animated GIF is a page), then read the same way
  PDF                 a page that is plainly Latin-script text is read from its
                      own text layer; every other page is rendered and OCR'd
  everything else     read directly, no OCR (readers/): Word, Excel, PowerPoint,
                      OpenDocument, RTF, web pages, e-mail, e-books, text, CSV,
                      JSON, XML. A file that is mostly pictures (a scan pasted
                      into Word) has those pictures OCR'd instead.

ocr/processor.py only knows how to read one image at a time; this module is the
only thing that knows a PDF exists — it renders each page to a PNG with PyMuPDF
and hands that image to the same extract_text() the /ocr route uses, so every
upload ends up as the same list of page dicts (ocr/result_formatter.py). The
language is never chosen here: pages are read in "auto" mode, and the languages
an earlier page of the same document turned out to use are passed on to the next.
A page the line router cannot read (a script no PP-OCR model covers) may go to
PaddleOCR-VL instead when OCR_VL_MODE allows it (ocr/paddleocr_vl_engine.py).

One shortcut: a page of a born-digital PDF that is plainly Latin-script text
already contains its text, so that is read directly (milliseconds, exact)
instead of being rendered and OCR'd (seconds per page) — see _text_layer_page
for exactly when it is trusted. Everything else goes through OCR as before.
"""

from __future__ import annotations

import io
import logging
import os
import shutil
import tempfile
import uuid
from collections import defaultdict

import pymupdf
from PIL import Image, ImageOps

import config
import readers
from ocr import paddleocr_vl_engine, result_formatter
from ocr import settings as ocr_settings
from ocr.processor import _group_rows, _layout_text  # the engine's own page layout
from ocr.processor import extract_text as ocr_extract_text
from utils import file_utils

logger = logging.getLogger("ocr")


class OcrPipelineError(RuntimeError):
    """Raised when a document could not be opened/rendered at all."""


# A gap wider than this many text-heights between two words of one line is a
# column gap (table cells sit on one line, far apart), not a word space.
_COLUMN_GAP = 0.9
# Pages that are more than this share image are scans/photos: whatever text
# layer they carry came from some other OCR engine, so they are OCR'd here.
_MAX_IMAGE_SHARE = 0.3
# Share of letters that must be ASCII Latin (a page of Marathi, Hindi, ... is
# OCR'd: legacy Indian fonts often have a text layer that is plain garbage).
_MIN_LATIN_SHARE = 0.95
_MAX_REPLACEMENT_CHARS = 0.01
# A picture inside a document smaller than this holds no text worth reading
# (an icon, a bullet, a logo).
_MIN_PICTURE_SIDE = 150
_MIN_PICTURE_AREA = 40_000


def _text_layer_page(page, page_number: int) -> dict | None:
    """
    The page's own text laid out like an OCR'd page (so everything downstream
    sees the same format), or None when OCR should read it instead: too few
    words to be a real text page, mostly image, not Latin-script, or text that
    didn't decode (U+FFFD). Checked against a real 5-page PDF: 99-100% of the
    words and the same layout as its OCR'd text, for all 5 pages in 0.09 s.
    """
    if not config.PDF_USE_TEXT_LAYER:
        return None
    words = page.get_text("words")
    if len(words) < config.PDF_TEXT_LAYER_MIN_WORDS:
        return None

    characters = "".join(w[4] for w in words)
    letters = [c for c in characters if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < _MIN_LATIN_SHARE:
        return None
    if characters.count("�") > _MAX_REPLACEMENT_CHARS * len(characters):
        return None

    page_area = page.rect.width * page.rect.height
    image_area = sum(max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
                     for b in (info["bbox"] for info in page.get_image_info()))
    if page_area <= 0 or image_area > _MAX_IMAGE_SHARE * page_area:
        return None

    by_line: dict[tuple, list] = defaultdict(list)
    for word in words:                       # (x0, y0, x1, y1, text, block, line, word)
        by_line[(word[5], word[6])].append(word)
    items = []
    for line in by_line.values():
        line.sort(key=lambda w: w[0])
        segments, segment = [], [line[0]]
        for previous, current in zip(line, line[1:]):
            if current[0] - previous[2] > max(previous[3] - previous[1], 1.0) * _COLUMN_GAP:
                segments.append(segment)
                segment = []
            segment.append(current)
        segments.append(segment)
        for seg in segments:
            x0, y0 = min(w[0] for w in seg), min(w[1] for w in seg)
            x1, y1 = max(w[2] for w in seg), max(w[3] for w in seg)
            items.append({"text": " ".join(w[4] for w in seg), "confidence": 1.0, "rtl": False,
                          "box": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]})

    text = _layout_text(_group_rows(items))
    return {"page_number": page_number, "text": text, "confidence": 1.0, "line_count": len(items),
            "source": "text_layer", **result_formatter.text_page_extras(text)}


def _read_with_ocr(image_path: str, work_dir: str, page_number: int, prefer=(), name: str | None = None) -> dict:
    """One page image through the OCR engine -> a page dict (see ocr/result_formatter).
    The language is never chosen here: the engine reads each line with whichever
    model fits it, and `prefer` only lists languages the document has already
    shown, so this page reads them first time."""
    if ocr_settings.VL_MODE == "always":
        page = _read_with_vl(image_path, page_number, name)
        if page is not None:
            return page
    result = ocr_extract_text(image_path, lang=None, preprocess=True, visualize=False,
                              output_dir=work_dir, prefer_langs=sorted(prefer), source_name=name)
    page = result_formatter.page_from_result(result, page_number)
    if paddleocr_vl_engine.wanted(result) and ocr_settings.VL_MODE != "always":
        # The line router says it could not read this page (a script no PP-OCR model
        # covers). PaddleOCR-VL might: but it is only believed if it answers in one of
        # the scripts no local model covers — in any other script it is repeating the
        # router's failure fluently (paddleocr_vl_engine.reads_an_uncovered_script). If
        # it is unavailable or not believed, the router's page, which carries the
        # warning, is what the user gets.
        better = _read_with_vl(image_path, page_number, name)
        if better is not None and paddleocr_vl_engine.reads_an_uncovered_script(better):
            return better
        if better is not None:
            page.setdefault("warnings", []).append(
                "PaddleOCR-VL was tried on this page as well and could not read it either.")
    return page


def _read_with_vl(image_path: str, page_number: int, name: str | None) -> dict | None:
    """The page read by PaddleOCR-VL (ocr/paddleocr_vl_engine.py), or None if it can't be."""
    try:
        return paddleocr_vl_engine.read_page(image_path, page_number)
    except Exception as exc:                          # noqa: BLE001 - never fail an upload over the optional engine
        logger.warning("[OCR] %s: PaddleOCR-VL did not read the page (%s: %s); using the line router's reading",
                       name or image_path, type(exc).__name__, str(exc)[:160])
        return None


def _process_image(image_path: str, work_dir: str, name: str | None = None) -> list[dict]:
    return [_read_with_ocr(image_path, work_dir, 1, name=name)]


def _rgb(image: Image.Image) -> Image.Image:
    """One frame as a plain 8-bit RGB image: transparency is laid over white
    (it would turn black), 16-bit scans are scaled down, the camera's rotation
    is applied."""
    image = ImageOps.exif_transpose(image) or image
    if image.mode in ("I;16", "I;16L", "I;16B", "I"):
        image = image.point(lambda value: value * (1 / 256)).convert("L")
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")
        flat = Image.new("RGB", image.size, "white")
        flat.paste(image, mask=image.getchannel("A"))
        return flat
    return image.convert("RGB")


def _process_converted_image(image_path: str, work_dir: str, on_page=None, name: str | None = None) -> list[dict]:
    """WebP, BMP, GIF and TIFF files: decoded with Pillow (which also reads the
    unusual flavours — palette, CMYK, 16-bit — that a plain loader gets wrong),
    one page per frame (a TIFF often holds a whole scanned document), then
    each read like any other image."""
    try:
        image = Image.open(image_path)
        total = max(1, min(getattr(image, "n_frames", 1), config.MAX_IMAGE_FRAMES))
    except Exception as exc:
        raise OcrPipelineError(f"Could not open this image: {exc}") from exc
    pages: list[dict] = []
    seen: set[str] = set()                  # languages earlier frames turned out to use
    with image:
        for index in range(total):
            if on_page:
                on_page(index, total)
            try:
                image.seek(index)
                frame_path = os.path.join(work_dir, f"frame_{index + 1}_{uuid.uuid4().hex[:8]}.png")
                _rgb(image).save(frame_path)
                page = _read_with_ocr(frame_path, work_dir, index + 1, seen, f"{name} frame {index + 1}")
                seen.update(page.get("model_langs", []))
                pages.append(page)
            except Exception as exc:
                # One bad frame shouldn't sink the whole file.
                pages.append({"page_number": index + 1, "text": "", "confidence": 0.0,
                              "line_count": 0, "error": str(exc)})
    return pages


def _ocr_picture(data: bytes, name: str, work_dir: str) -> dict | None:
    """A picture found inside a document (readers/), read with OCR — None for
    one too small to hold any text."""
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        if min(width, height) < _MIN_PICTURE_SIDE or width * height < _MIN_PICTURE_AREA:
            return None
        picture_path = os.path.join(work_dir, f"picture_{uuid.uuid4().hex[:8]}.png")
        _rgb(image).save(picture_path)
    result = ocr_extract_text(picture_path, lang=None, preprocess=True, visualize=False,
                              output_dir=work_dir, source_name=name)
    return result_formatter.page_from_result(result, 1)


def _process_readable(file_path: str, extension: str, work_dir: str) -> list[dict]:
    try:
        return readers.read(file_path, extension,
                            ocr_image=lambda data, name: _ocr_picture(data, name, work_dir))
    except readers.ReaderError as exc:
        raise OcrPipelineError(str(exc)) from exc


def _process_pdf(pdf_path: str, work_dir: str, on_page=None, name: str | None = None) -> list[dict]:
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        raise OcrPipelineError(f"Could not open PDF: {exc}") from exc

    zoom = config.PDF_RENDER_DPI / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    pages: list[dict] = []
    seen: set[str] = set()                  # languages earlier pages turned out to use
    try:
        for index in range(doc.page_count):
            if on_page:
                on_page(index, doc.page_count)       # pages finished so far, of how many
            page = doc.load_page(index)
            try:
                from_text_layer = _text_layer_page(page, index + 1)
            except Exception:
                from_text_layer = None       # anything odd about the layer: just OCR the page
            if from_text_layer is not None:
                pages.append(from_text_layer)
                continue
            pixmap = page.get_pixmap(matrix=matrix)
            page_image_path = os.path.join(
                work_dir, f"page_{index + 1}_{uuid.uuid4().hex[:8]}.png")
            pixmap.save(page_image_path)
            try:
                page_dict = _read_with_ocr(page_image_path, work_dir, index + 1, seen,
                                           f"{name or 'pdf'} page {index + 1}")
                seen.update(page_dict.get("model_langs", []))
                pages.append(page_dict)
            except Exception as exc:
                # One bad page shouldn't sink the whole document.
                pages.append({"page_number": index + 1, "text": "",
                              "confidence": 0.0, "line_count": 0, "error": str(exc)})
    finally:
        doc.close()
    return pages


def process_document(file_path: str, original_filename: str, on_page=None) -> list[dict]:
    """
    Reads one uploaded file of any supported type (config.UPLOAD_FORMATS) and
    returns its pages:
        [{"page_number": 1, "text": "...", "confidence": 0.91, "line_count": 12}, ...]

    Always works through a scratch directory so PaddleOCR's preprocessing
    artefacts (denoised copies, etc.) never land in a user's permanent
    document folder — only the original upload is kept.

    `on_page(done, total)`, if given, is called before each page of a PDF (or
    each frame of a multi-page image) is read — how many pages are finished so
    far, of how many — so a caller can show real progress.
    """
    extension = file_utils.file_extension(original_filename)
    work_dir = tempfile.mkdtemp(prefix="ocr_work_")
    try:
        if extension == "pdf":
            return _process_pdf(file_path, work_dir, on_page, original_filename)
        if extension in ("jpg", "jpeg", "png"):
            return _process_image(file_path, work_dir, original_filename)
        if extension in config.IMAGE_EXTENSIONS:
            return _process_converted_image(file_path, work_dir, on_page, original_filename)
        return _process_readable(file_path, extension, work_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
