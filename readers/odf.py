"""
OpenDocument files (LibreOffice / OpenOffice): text (.odt), spreadsheet (.ods)
and presentation (.odp). A zip whose content.xml holds everything; read in
document order like the Office formats (readers/ooxml.py): one page per sheet
or slide, running text for a text document.
"""

from __future__ import annotations

from readers import common
from readers.common import Extracted, ReaderError, ln, squash

TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
TABLE = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
DRAW = "{urn:oasis:names:tc:opendocument:xmlns:drawing:1.0}"
PRESENTATION = "{urn:oasis:names:tc:opendocument:xmlns:presentation:1.0}"
OFFICE = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"

_TAB = "\ue000"
_MAX_REPEAT = 50           # a cell or row repeated more often than this is repeated this often


def _repeat(element, attribute: str) -> int:
    try:
        return max(1, min(int(element.get(f"{TABLE}{attribute}", "1")), _MAX_REPEAT))
    except ValueError:
        return 1


def _inline(element, parts: list[str], extra: list[str]) -> None:
    if element.text:
        parts.append(element.text)
    for child in element:
        name = ln(child)
        if name == "s":
            try:
                parts.append(" " * max(1, min(int(child.get(f"{TEXT}c", "1")), 20)))
            except ValueError:
                parts.append(" ")
        elif name == "tab":
            parts.append(_TAB)
        elif name == "line-break":
            parts.append("\n")
        elif name == "text-box":
            extra.extend(_blocks(child))
        elif name not in ("note-citation", "tracked-changes", "annotation"):
            _inline(child, parts, extra)
        if child.tail:
            parts.append(child.tail)


def _paragraph(element) -> list[str]:
    parts: list[str] = []
    extra: list[str] = []
    _inline(element, parts, extra)
    lines = [squash(line).replace(_TAB, "    ").strip() for line in "".join(parts).split("\n")]
    return [*lines, *extra] if (any(lines) or extra) else [""]


def _cell_text(cell) -> str:
    lines = []
    for paragraph in cell.iter():
        if ln(paragraph) in ("p", "h"):
            lines.append(" ".join(l for l in _paragraph(paragraph) if l))
    text = squash(" ".join(l for l in lines if l))
    if not text:
        # A value with no displayed text: use the value itself.
        value = cell.get(f"{OFFICE}date-value") or cell.get(f"{OFFICE}string-value") or cell.get(f"{OFFICE}value") or ""
        text = squash(value.split("T")[0] if "T" in value and cell.get(f"{OFFICE}date-value") else value)
    return text


def _table_rows(table) -> tuple[list[list[str]], bool | None]:
    rows: list[list[str]] = []
    header_rows = 0

    def collect(container, in_header: bool) -> None:
        nonlocal header_rows
        for element in container:
            name = ln(element)
            if name == "table-row":
                cells: list[str] = []
                for cell in element:
                    if ln(cell) in ("table-cell", "covered-table-cell"):
                        text = "" if ln(cell) == "covered-table-cell" else _cell_text(cell)
                        # Empty cells count too: they keep the columns lined up.
                        cells.extend([text] * _repeat(cell, "number-columns-repeated"))
                repeat = _repeat(element, "number-rows-repeated") if any(cells) else 1
                for _ in range(repeat):
                    rows.append(list(cells))
                    if in_header:
                        header_rows += 1
            elif name in ("table-header-rows", "table-rows", "table-row-group"):
                collect(element, in_header or name == "table-header-rows")

    collect(table, False)
    return rows, (True if header_rows else None)


def _blocks(container) -> list[str]:
    out: list[str] = []
    for element in container:
        name = ln(element)
        if name in ("p", "h"):
            out.extend(_paragraph(element))
        elif name == "list":
            for item in element:
                lines = _blocks(item)
                first = next((i for i, l in enumerate(lines) if l.strip()), None)
                if first is not None:
                    lines[first] = "- " + lines[first]
                out.extend(lines)
        elif name in ("list-item", "list-header", "section", "index-body", "table-of-content",
                      "alphabetical-index", "user-index"):
            out.extend(_blocks(element))
        elif name == "table":
            rows, header = _table_rows(element)
            out.extend(["", *common.table_lines(rows, header), ""])
    return out


def _frames(container):
    for child in container:
        if child.tag == f"{DRAW}frame":
            yield child
        else:
            yield from child.iter(f"{DRAW}frame")


def _slide_lines(page) -> list[str]:
    """A slide's text and tables, then its speaker notes. Slide numbers,
    footers and dates are left out."""
    lines: list[str] = []
    for frame in _frames(c for c in page if ln(c) != "notes"):
        if frame.get(f"{PRESENTATION}class") in ("header", "footer", "date-time", "page-number"):
            continue
        lines.extend(_blocks(frame))                       # a text box or a table inside the frame
        for box in frame:
            if ln(box) == "text-box":
                lines.extend(_blocks(box))
    notes = [line for note in page if ln(note) == "notes"
             for frame in _frames(note) if frame.get(f"{PRESENTATION}class") == "notes"
             for box in frame if ln(box) == "text-box" for line in _blocks(box) if line.strip()]
    if notes:
        lines.extend(["", "Notes: " + notes[0], *notes[1:]])
    return lines


def read_odf(path: str) -> Extracted:
    with common.open_zip(path, "OpenDocument") as archive:
        data = common.read_member(archive, "content.xml")
    if data is None:
        raise ReaderError("This isn't a valid OpenDocument file.")
    body = next((c for c in common.parse_xml(data, "OpenDocument") if ln(c) == "body"), None)
    content = next(iter(body), None) if body is not None else None
    if content is None:
        raise ReaderError("This OpenDocument file has no content.")
    images = common.zip_images(path, "OpenDocument", ("pictures/",))

    kind = ln(content)
    if kind == "spreadsheet":
        pages = []
        sheets = [t for t in content if ln(t) == "table"]
        for sheet in sheets:
            rows, header = _table_rows(sheet)
            lines = common.sheet_lines(rows, header)
            if not lines:
                continue
            name = squash(sheet.get(f"{TABLE}name"))
            if len(sheets) > 1 and name:
                lines.insert(0, f"Sheet: {name}")
            pages.append("\n".join(lines))
        return Extracted(pages=pages, images=images)
    if kind == "presentation":
        pages = ["\n".join(_slide_lines(page)) for page in content if ln(page) == "page"]
        return Extracted(pages=pages, images=images)
    return Extracted(pages=["\n".join(_blocks(content))], flow=True, images=images)
