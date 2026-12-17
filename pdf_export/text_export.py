"""
A document's extracted text as a download — the same text the document page shows,
page by page.

    build_txt(record, pages) -> BytesIO              UTF-8 plain text
    build_pdf(record, pages, username=None) -> BytesIO
    download_name(record, extension) -> str          "<filename stem>_text.<extension>"

`record` is the document's index record (document_manager.get_document), `pages` its
stored OCR pages (document_manager.get_document_text). Neither function checks who
may read the document; the route does that (pdf_export/routes.py).

The .txt starts with a UTF-8 byte-order mark so Windows editors pick the right
encoding for Tamil/Hindi text straight away. The PDF reuses the chat PDF's fonts,
header band and "Page N of M" footer (pdf_export/chat_pdf.py), so every Indian script
the app reads prints in it too.
"""

from __future__ import annotations

import io
import os
import re
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, KeepTogether, Paragraph, SimpleDocTemplate, Spacer

from pdf_export.chat_pdf import (APP_NAME, BRAND, MARGIN, MUTED, RULE, _fonts, _header,
                                 _numbered_canvas, _pieces, _styles)

_UNSAFE_NAME = re.compile(r'[\\/:*?"<>|\s\x00-\x1f]+')
_EMPTY = "No text was extracted from this document."


def download_name(record: dict, extension: str) -> str:
    """The file name to save as: the document's own name (any script) + "_text"."""
    stem = os.path.splitext(record.get("filename") or "")[0]
    stem = _UNSAFE_NAME.sub("_", stem).strip("._")[:80] or "document"
    return f"{stem}_text.{extension}"


def _page_count(record: dict, pages: list[dict]) -> int:
    return record.get("page_count") or len(pages)


def _summary(record: dict, pages: list[dict]) -> str:
    count = _page_count(record, pages)
    parts = [record.get("category") or "", f"{count} page{'' if count == 1 else 's'}",
             f"uploaded {(record.get('uploaded_at') or '')[:10]}" if record.get("uploaded_at") else ""]
    return " · ".join(part for part in parts if part)


def _now() -> str:
    return datetime.now().strftime("%d %b %Y, %H:%M")


def build_txt(record: dict, pages: list[dict]) -> io.BytesIO:
    filename = record.get("filename") or "Document"
    lines = [filename, _summary(record, pages), f"Exported from {APP_NAME} on {_now()}", "=" * 60, ""]
    texts = [page for page in pages if (page.get("text") or "").strip()]
    if not texts:
        lines.append(_EMPTY)
    for page in texts:
        lines += [f"--- Page {page.get('page_number')} ---", page["text"].strip("\n"), ""]
    return io.BytesIO(("\n".join(lines).rstrip("\n") + "\n").encode("utf-8-sig"))


def _page_styles() -> dict:
    regular, bold = _fonts()
    body = _styles()["body"]
    return {
        "name": ParagraphStyle("docname", fontName=bold, fontSize=13, leading=17, textColor=body.textColor),
        "summary": ParagraphStyle("docsummary", fontName=regular, fontSize=9, leading=13, textColor=MUTED,
                                  spaceAfter=4),
        "page": ParagraphStyle("pagehead", fontName=bold, fontSize=10.5, leading=14, textColor=BRAND),
        "line": ParagraphStyle("textline", parent=body, fontSize=10, leading=14),
        "empty": _styles()["empty"],
    }


def _page_flowables(page: dict, styles: dict) -> list:
    """One OCR page: a "Page N" heading, then each line as its own paragraph (so the
    layout of forms and lists survives, and a long page splits anywhere)."""
    lines = []
    for line in page["text"].strip("\n").splitlines():
        if not line.strip():
            lines.append(Spacer(1, 6))
            continue
        # Keep the line's indent; Paragraph collapses ordinary spaces.
        indent = len(line) - len(line.lstrip())
        lead = "&nbsp;" * min(indent, 40)
        lines += [Paragraph(lead + escape(piece) if i == 0 else escape(piece), styles["line"])
                  for i, piece in enumerate(_pieces(line.strip()))]
    heading = [Paragraph(f"Page {page.get('page_number')}", styles["page"]),
               HRFlowable(width="100%", thickness=0.6, color=RULE, spaceBefore=3, spaceAfter=6)]
    # The heading never sits alone at the bottom of a sheet.
    return [KeepTogether(heading + lines[:2]), *lines[2:], Spacer(1, 12)]


def build_pdf(record: dict, pages: list[dict], username: str | None = None) -> io.BytesIO:
    filename = record.get("filename") or "Document"
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN, bottomMargin=18 * mm,
                            title=f"{filename} — extracted text", author=username or APP_NAME,
                            subject="Extracted text")
    styles = _page_styles()
    story = [_header(username, _page_count(record, pages), "Extracted text", noun="page"), Spacer(1, 12),
             Paragraph(escape(filename), styles["name"]), Paragraph(escape(_summary(record, pages)), styles["summary"]),
             Spacer(1, 8)]
    texts = [page for page in pages if (page.get("text") or "").strip()]
    if not texts:
        story.append(Paragraph(_EMPTY, styles["empty"]))
    for page in texts:
        story += _page_flowables(page, styles)
    footer = f"{APP_NAME} · {filename}"
    doc.build(story, canvasmaker=_numbered_canvas(footer[:110]))
    buffer.seek(0)
    return buffer
