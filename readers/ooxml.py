"""
Microsoft Office files: Word (.docx, .docm), PowerPoint (.pptx, .pptm) and
Excel (.xlsx, .xlsm).

All three are zip files of XML. Word and PowerPoint are read straight from that
XML, in document order, so nothing needs Office (or python-docx/python-pptx)
installed and the order of paragraphs and tables is the order on the page:

  Word        paragraphs, lists, tables (a header row names the columns; merged
              cells keep their columns lined up), text boxes, headers, footers
              and footnotes. Word's own page breaks become the pages; a file
              with none is cut into pages by length.
  PowerPoint  one page per slide, in presentation order: titles, text, tables
              and the speaker notes; slide numbers and footers are left out.
  Excel       one page per visible sheet; see _sheet_rows for how cells are shown.
"""

from __future__ import annotations

import posixpath
import re
import zipfile
from datetime import date, datetime, time, timedelta

import config
from readers import common
from readers.common import Extracted, ReaderError, ln, squash

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"

_PAGE = "\f"          # a line holding only this marks the start of a new page


def _relationships(archive: zipfile.ZipFile, part: str) -> list[dict]:
    """The relationships of a part: [{id, type, target}] with each target as a
    path inside the zip."""
    folder, name = posixpath.split(part)
    data = common.read_member(archive, posixpath.join(folder, "_rels", name + ".rels"))
    if not data:
        return []
    found = []
    for rel in common.parse_xml(data, "Office").iter(f"{REL}Relationship"):
        target = rel.get("Target") or ""
        if rel.get("TargetMode") == "External":
            continue
        path = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join(folder, target))
        found.append({"id": rel.get("Id"), "type": (rel.get("Type") or "").rsplit("/", 1)[-1], "target": path})
    return found


def _main_part(archive: zipfile.ZipFile, default: str) -> str:
    """The main document part, as the package says (a file made by other tools
    can keep it somewhere else); `default` is where Office puts it."""
    data = common.read_member(archive, "_rels/.rels")
    if data:
        for rel in common.parse_xml(data, "Office").iter(f"{REL}Relationship"):
            if (rel.get("Type") or "").endswith("/officeDocument") and rel.get("Target"):
                return rel.get("Target").lstrip("/")
    return default


# --------------------------------------------------------------------------- #
# Word
# --------------------------------------------------------------------------- #

def _word_inline(element, parts: list[str], extra: list[str], lists: frozenset) -> None:
    for child in element:
        name = ln(child)
        if name == "t":
            parts.append(child.text or "")
        elif name in ("tab", "ptab"):
            parts.append("\t")
        elif name == "br":
            parts.append("\n\f\n" if child.get(f"{W}type") == "page" else "\n")
        elif name == "cr":
            parts.append("\n")
        elif name == "lastRenderedPageBreak":
            parts.append("\n\f\n")
        elif name == "noBreakHyphen":
            parts.append("-")
        elif name == "txbxContent":
            extra.extend(_word_blocks(child, lists))
        elif name == "AlternateContent":
            choices = [c for c in child if ln(c) == "Choice"] or [c for c in child if ln(c) == "Fallback"]
            if choices:
                _word_inline(choices[0], parts, extra, lists)
        elif name in ("rPr", "pPr", "del", "delText", "instrText", "moveFrom", "proofErr", "sectPr",
                      "bookmarkStart", "bookmarkEnd", "commentRangeStart", "commentRangeEnd",
                      "footnoteReference", "endnoteReference", "fldChar", "Fallback"):
            continue
        else:
            _word_inline(child, parts, extra, lists)      # r, hyperlink, ins, sdt, drawing, pict ...


def _numbered(props) -> bool:
    """Whether paragraph properties (or a style's) put the paragraph in a list."""
    numbering = next((c for c in props if ln(c) == "numPr"), None)
    if numbering is None:
        return False
    number = next((c for c in numbering if ln(c) == "numId"), None)
    return number is not None and number.get(f"{W}val") not in (None, "0")


def _is_list_item(paragraph, lists: frozenset) -> bool:
    """A list item has numbering of its own, or is in a style that has some
    (Word's "List Bullet" keeps its numbering in the style, not the paragraph)."""
    props = next((c for c in paragraph if ln(c) == "pPr"), None)
    if props is None:
        return False
    style = next((c for c in props if ln(c) == "pStyle"), None)
    return _numbered(props) or (style is not None and style.get(f"{W}val") in lists)


def _list_styles(archive: zipfile.ZipFile) -> frozenset:
    data = common.read_member(archive, "word/styles.xml")
    if not data:
        return frozenset()
    found = set()
    for style in common.parse_xml(data, "Word"):
        if ln(style) != "style":
            continue
        props = next((c for c in style if ln(c) == "pPr"), None)
        if props is not None and _numbered(props):
            found.add(style.get(f"{W}styleId"))
    return frozenset(found)


_TAB = "\ue000"      # stands for a tab while whitespace is being collapsed


def _paragraph(paragraph, lists: frozenset) -> list[str]:
    """The lines of one paragraph (a line break inside it makes more than one),
    with a tab kept as a column gap — "Name:<tab>John" is a label and its value."""
    parts: list[str] = []
    extra: list[str] = []
    _word_inline(paragraph, parts, extra, lists)
    lines = [line if line == _PAGE else squash(line).replace(_TAB, "    ").strip()
             for line in "".join(parts).replace("\t", _TAB).split("\n")]
    if _is_list_item(paragraph, lists):
        index = next((i for i, l in enumerate(lines) if l.strip() and l != _PAGE), None)
        if index is not None:
            lines[index] = "- " + lines[index]
    return [*lines, *extra] if (any(l for l in lines) or extra) else [""]


def _cell_text(cell, lists: frozenset) -> str:
    lines = _word_blocks(cell, lists)
    return squash(" ".join(l for l in lines if l and l != _PAGE))


def _word_table(table, lists: frozenset) -> list[str]:
    rows, header = [], None
    remembered: dict[int, str] = {}           # text of a vertically merged cell, by column
    for tr in table:
        if ln(tr) != "tr":
            continue
        props = next((c for c in tr if ln(c) == "trPr"), None)
        if not rows and props is not None and any(ln(c) == "tblHeader" for c in props):
            header = True
        cells, column = [], 0
        for tc in tr:
            if ln(tc) != "tc":
                continue
            cell_props = next((c for c in tc if ln(c) == "tcPr"), None)
            span, merge = 1, None
            if cell_props is not None:
                for prop in cell_props:
                    if ln(prop) == "gridSpan":
                        try:
                            span = max(1, min(int(prop.get(f"{W}val", "1")), 50))
                        except ValueError:
                            span = 1
                    elif ln(prop) == "vMerge":
                        merge = prop.get(f"{W}val", "continue")
            text = _cell_text(tc, lists)
            if merge == "restart":
                remembered[column] = text
            elif merge is not None:
                text = remembered.get(column, "")
            else:
                remembered.pop(column, None)
            cells.append(text)
            cells.extend([""] * (span - 1))
            column += span
        rows.append(cells)
    return common.table_lines(rows, header)


def _word_blocks(container, lists: frozenset = frozenset()) -> list[str]:
    out: list[str] = []
    for element in container:
        name = ln(element)
        if name == "p":
            out.extend(_paragraph(element, lists))
        elif name == "tbl":
            out.extend(["", *_word_table(element, lists), ""])
        elif name in ("sdt", "sdtContent", "ins", "customXml", "smartTag", "moveTo"):
            out.extend(_word_blocks(element, lists))
    return out


def _page_lines(lines: list[str]) -> list[str]:
    pages: list[list[str]] = [[]]
    for line in lines:
        if line == _PAGE:
            if any(l.strip() for l in pages[-1]):
                pages.append([])
        else:
            pages[-1].append(line)
    return ["\n".join(page) for page in pages if any(l.strip() for l in page)]


_PAGE_NUMBER_ONLY = re.compile(r"^(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?$", re.I)


def _side_lines(archive: zipfile.ZipFile, prefix: str, lists: frozenset) -> list[str]:
    """The distinct lines of the headers (or footers) of a Word file, except
    page numbers."""
    seen, found = set(), []
    names = sorted((n for n in archive.namelist() if n.startswith(f"word/{prefix}") and n.endswith(".xml")),
                   key=common.natural_key)
    for name in names:
        root = common.parse_xml(common.read_member(archive, name) or b"<x/>", "Word")
        for line in _word_blocks(root, lists):
            line = line.strip()
            if line and line != _PAGE and not _PAGE_NUMBER_ONLY.match(line) and line not in seen:
                seen.add(line)
                found.append(line)
    return found


def _footnote_lines(archive: zipfile.ZipFile, lists: frozenset) -> list[str]:
    found = []
    for name, tag in (("word/footnotes.xml", "footnote"), ("word/endnotes.xml", "endnote")):
        data = common.read_member(archive, name)
        if not data:
            continue
        for note in common.parse_xml(data, "Word"):
            if ln(note) == tag and note.get(f"{W}type") in (None, "normal"):
                text = squash(" ".join(l for l in _word_blocks(note, lists) if l and l != _PAGE))
                if text:
                    found.append(text)
    return found


def read_docx(path: str) -> Extracted:
    with common.open_zip(path, "Word") as archive:
        main = _main_part(archive, "word/document.xml")
        data = common.read_member(archive, main)
        if data is None:
            raise ReaderError("This isn't a valid Word file.")
        body = next((c for c in common.parse_xml(data, "Word") if ln(c) == "body"), None)
        if body is None:
            raise ReaderError("This Word file has no content.")
        lists = _list_styles(archive)
        lines = _word_blocks(body, lists)
        headers, footers = _side_lines(archive, "header", lists), _side_lines(archive, "footer", lists)
        notes = _footnote_lines(archive, lists)

    pages = _page_lines(lines)
    if not pages and (headers or footers or notes):
        pages = [""]
    if headers and pages:
        pages[0] = "\n".join(headers) + "\n\n" + pages[0]
    tail = [*footers, *notes]
    if tail and pages:
        pages[-1] = pages[-1] + "\n\n" + "\n".join(tail)
    return Extracted(pages=pages, flow=len(pages) == 1,
                     images=common.zip_images(path, "Word", ("word/media/",)))


# --------------------------------------------------------------------------- #
# PowerPoint
# --------------------------------------------------------------------------- #

_BOILERPLATE = {"sldNum", "ftr", "dt", "hdr"}


def _placeholder(shape) -> str | None:
    for element in shape.iter(f"{P}ph"):
        return element.get("type") or "body"
    return None


def _drawing_paragraph(paragraph) -> str:
    parts = []
    for run in paragraph:
        name = ln(run)
        if name == "r":
            parts.extend(t.text or "" for t in run if ln(t) == "t")
        elif name == "br":
            parts.append(" ")
        elif name == "fld" and not (run.get("type") or "").startswith("slidenum"):
            parts.extend(t.text or "" for t in run if ln(t) == "t")
    text = squash("".join(parts))
    props = next((c for c in paragraph if ln(c) == "pPr"), None)
    if text and props is not None and any(ln(c) in ("buChar", "buAutoNum") for c in props):
        text = "- " + text
    return text


def _text_body(body) -> list[str]:
    return [line for line in (_drawing_paragraph(p) for p in body if ln(p) == "p") if line]


def _drawing_table(table) -> list[str]:
    rows = []
    for tr in table:
        if ln(tr) != "tr":
            continue
        cells = []
        for tc in tr:
            if ln(tc) != "tc":
                continue
            body = next((c for c in tc if ln(c) == "txBody"), None)
            text = " ".join(_text_body(body)) if body is not None else ""
            continued = tc.get("hMerge") in ("1", "true") or tc.get("vMerge") in ("1", "true")
            cells.append("" if continued else text)
        rows.append(cells)
    return common.table_lines(rows)


def _slide_shapes(container, notes: bool = False) -> list[str]:
    lines: list[str] = []
    for shape in container:
        name = ln(shape)
        if name == "sp":
            kind = _placeholder(shape)
            if kind in _BOILERPLATE or (notes and kind != "body") or (kind == "sldImg"):
                continue
            body = next((c for c in shape if ln(c) == "txBody"), None)
            if body is not None:
                lines.extend(_text_body(body))
        elif name == "graphicFrame":
            for table in shape.iter(f"{A}tbl"):
                lines.extend(["", *_drawing_table(table), ""])
        elif name == "grpSp":
            lines.extend(_slide_shapes(shape, notes))
        elif name == "AlternateContent":
            choice = next((c for c in shape if ln(c) == "Choice"), None) or next(iter(shape), None)
            if choice is not None:
                lines.extend(_slide_shapes(choice, notes))
    return lines


def _slide_text(archive: zipfile.ZipFile, part: str) -> str:
    data = common.read_member(archive, part)
    if not data:
        return ""
    tree = next((c for c in common.parse_xml(data, "PowerPoint").iter(f"{P}spTree")), None)
    lines = _slide_shapes(tree) if tree is not None else []
    for rel in _relationships(archive, part):
        if rel["type"] == "notesSlide":
            note_data = common.read_member(archive, rel["target"])
            note_tree = next(iter(common.parse_xml(note_data, "PowerPoint").iter(f"{P}spTree")), None) if note_data else None
            notes = _slide_shapes(note_tree, notes=True) if note_tree is not None else []
            if notes:
                lines.extend(["", "Notes: " + notes[0], *notes[1:]])
    return "\n".join(lines)


def read_pptx(path: str) -> Extracted:
    with common.open_zip(path, "PowerPoint") as archive:
        main = _main_part(archive, "ppt/presentation.xml")
        data = common.read_member(archive, main)
        if data is None:
            raise ReaderError("This isn't a valid PowerPoint file.")
        targets = {rel["id"]: rel["target"] for rel in _relationships(archive, main) if rel["type"] == "slide"}
        order = [targets[s.get(f"{R}id")] for s in common.parse_xml(data, "PowerPoint").iter(f"{P}sldId")
                 if s.get(f"{R}id") in targets]
        if not order:
            order = sorted((n for n in archive.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)),
                           key=common.natural_key)
        pages = [_slide_text(archive, part) for part in order]
    return Extracted(pages=pages, images=common.zip_images(path, "PowerPoint", ("ppt/media/",)))


# --------------------------------------------------------------------------- #
# Excel
# --------------------------------------------------------------------------- #

def _number(value: float) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if isinstance(value, float):
        if 1e-4 <= abs(value) < 1e15:
            return format(value, ".10f").rstrip("0").rstrip(".")
        return format(value, ".10g")
    return str(value)


def _cell_value(cell) -> str:
    """One cell as the text a person sees: a date as 09-Feb-2027 (the form the
    rest of the app reads dates in), a percentage with its % sign, a whole
    number without a decimal point."""
    value = getattr(cell, "value", None)
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, datetime):
        return value.strftime("%d-%b-%Y" if value.time() == time(0) else "%d-%b-%Y %H:%M")
    if isinstance(value, date):
        return value.strftime("%d-%b-%Y")
    if isinstance(value, time):
        return value.strftime("%H:%M" if value.second == 0 else "%H:%M:%S")
    if isinstance(value, timedelta):
        minutes = int(value.total_seconds() // 60)
        return f"{minutes // 60}:{minutes % 60:02d}"
    if isinstance(value, (int, float)):
        if "%" in str(getattr(cell, "number_format", "") or ""):
            return _number(round(value * 100, 6)) + "%"
        return _number(value)
    return squash(str(value))


def _sheet_rows(worksheet) -> tuple[list[list[str]], bool]:
    """The rows of a sheet, empty cells kept (so columns stay lined up), and
    whether it was cut off at SPREADSHEET_MAX_ROWS. Reading stops after a long
    run of empty rows: a sheet that claims a million rows is usually empty."""
    rows, blank_run, cut = [], 0, False
    for row in worksheet.iter_rows():
        values = [_cell_value(cell) for cell in row]
        if any(values):
            blank_run = 0
            if len(rows) >= config.SPREADSHEET_MAX_ROWS:
                cut = True
                break
        else:
            blank_run += 1
            if blank_run > 1000:
                break
        rows.append(values)
    while rows and not any(rows[-1]):
        rows.pop()
    return rows, cut


def read_xlsx(path: str) -> Extracted:
    try:
        import openpyxl
        common.open_zip(path, "Excel").close()               # refuses a zip bomb first
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except ReaderError:
        raise
    except Exception as exc:
        raise ReaderError("This isn't a valid Excel file, or it is damaged.") from exc
    pages = []
    try:
        sheets = [s for s in workbook.worksheets if getattr(s, "sheet_state", "visible") == "visible"]
        for sheet in sheets:
            rows, cut = _sheet_rows(sheet)
            lines = common.sheet_lines(rows)
            if not lines:
                continue
            if len(sheets) > 1 or not re.fullmatch(r"Sheet\d*", sheet.title, re.I):
                lines.insert(0, f"Sheet: {squash(sheet.title)}")
            if cut:
                lines.append(f"[Only the first {config.SPREADSHEET_MAX_ROWS} rows of this sheet were read.]")
            pages.append("\n".join(lines))
    except ReaderError:
        raise
    except Exception as exc:
        raise ReaderError("This Excel file could not be read.") from exc
    finally:
        workbook.close()
    return Extracted(pages=pages, images=common.zip_images(path, "Excel", ("xl/media/",)))
