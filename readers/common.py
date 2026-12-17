"""
The parts every format reader shares.

A reader turns one file into text laid out the way the OCR engine lays out a
page (ocr/processor.py), because everything downstream — cleaning and field
extraction (modules/text_processing), alerts, retrieval — was built for that:

  * a line is one line of the document;
  * columns are separated by runs of spaces (two cells become "Label: value");
  * a table with a header row is written as  "Row — Header: value; Header: value"
    (what text_processing renders an OCR'd table into), so a reader that knows
    which cell is which can say so instead of leaving it to be guessed from
    spacing — an empty cell would otherwise shift every value after it.

Nothing here is specific to one format.
"""

from __future__ import annotations

import codecs
import re
import zipfile
from dataclasses import dataclass
from typing import Callable, Iterator
from xml.etree import ElementTree as ET

import config
from modules.text_processing import _NUMBERED_HEADERS, _ROW_SEP


class ReaderError(RuntimeError):
    """A file that can't be read. The message is shown to the user."""


@dataclass
class Extracted:
    """What a reader found in one file."""
    pages: list[str]                       # one string per page, slide or sheet
    flow: bool = False                     # pages is ONE piece of running text: cut it into pages by size
    # The pictures inside the file, for the OCR fallback (readers.read): called
    # only when the file has hardly any text of its own.
    images: Callable[[], Iterator[tuple[str, bytes]]] | None = None


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #

_BOMS = ((codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
         (codecs.BOM_UTF8, "utf-8-sig"), (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"))


def decode_text(data: bytes, hint: str | None = None) -> str:
    """Bytes to text whatever the encoding: a byte-order mark, then UTF-8 (which
    other encodings almost never happen to be valid as), then the encoding the
    file says it is (`hint`), then a statistical guess."""
    for bom, encoding in _BOMS:
        if data.startswith(bom):
            return data.decode(encoding, errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    if hint:
        try:
            return data.decode(codecs.lookup(hint).name)
        except (LookupError, UnicodeDecodeError):
            pass
    # Mostly plain ASCII with a few accented letters is almost always Windows
    # Latin text; a statistical guess is poor on so little to go on (it reads
    # the "ã" of "São Paulo" as Central European "ă").
    if data and sum(byte >= 0x80 for byte in data) < 0.1 * len(data):
        try:
            return data.decode("cp1252")
        except UnicodeDecodeError:
            pass
    from charset_normalizer import from_bytes
    best = from_bytes(data).best()
    return str(best) if best is not None else data.decode("cp1252", errors="replace")


# Control characters and zero-width marks that only get in the way. U+200C and
# U+200D (zero-width non-joiner / joiner) are NOT here: Hindi, Marathi and the
# other Indian scripts use them inside words.
_STRIP = {c: None for c in (*range(0, 9), *range(14, 32), 0x7F, 0x200B, 0x2060, 0xFEFF, 0xAD)}
_SPACES = {0xA0: " ", 0x2007: " ", 0x202F: " ", 0x2009: " ", 0x200A: " ", 0x3000: " "}


def clean_text(text: str) -> str:
    """Line endings, stray control characters and trailing spaces tidied up; a
    tab becomes a column gap (a run of spaces), as in OCR'd text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0b", "\n").replace("\x0c", "\n")
    text = text.translate(_STRIP).translate(_SPACES).replace("\t", "    ")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n")


def squash(text: str | None) -> str:
    """All runs of whitespace as one space — for a table cell or a heading."""
    return re.sub(r"\s+", " ", (text or "").translate(_STRIP).translate(_SPACES)).strip()


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #

_DATE_LIKE = re.compile(r"^\d{1,4}[-/. ][A-Za-z0-9]{1,9}[-/. ]\d{1,4}$")


def _is_label_cell(cell: str) -> bool:
    """Text that could name a column: it has a letter, and is not a date."""
    return bool(re.search(r"[^\W\d_]", cell)) and not _DATE_LIKE.match(cell)


def looks_like_header(first: list[str], following: list[list[str]]) -> bool:
    """Whether the first row of a table names its columns — judged by the
    cells alone, for tables that don't say so themselves: at least three
    short, distinct, non-numeric labels filling most of the row, with rows of
    data after it. (Two columns are a list of "Label  value" pairs far more
    often than a table, and are left as that.)"""
    cells = [c for c in first if c]
    if len(cells) < 3 or len(cells) < 0.6 * len(first):
        return False
    if any(len(c) > 40 or len(c.split()) > 6 or not _is_label_cell(c) for c in cells):
        return False
    if len({c.lower() for c in cells}) != len(cells):
        return False
    return any(sum(1 for c in row if c) >= 2 for row in following[:3])


def _plain_row(row: list[str]) -> str:
    return "    ".join(c for c in row if c)


def _header_row_line(header: list[str], row: list[str]) -> str:
    """One data row as "Row — Header: value; Header: value" (see the module
    docstring). The first non-empty cell names the row; a serial-number column
    ("Sr. No.") is skipped, as text_processing does for OCR'd tables."""
    filled = [(i, c) for i, c in enumerate(row) if c]
    if not filled:
        return ""
    if len(filled) == 1:
        return filled[0][1]                       # a title row inside the table
    skip = {0} if header and header[0].lower().rstrip(".") in _NUMBERED_HEADERS else set()
    named = [(i, c) for i, c in filled if i not in skip]
    if len(named) == 1:
        return named[0][1]
    label_index, label = named[0]
    pairs = [(header[i] if i < len(header) and header[i] else f"Column {i + 1}", c)
             for i, c in named[1:]]
    return label + _ROW_SEP + "; ".join(f"{h}: {v}" for h, v in pairs)


def table_lines(rows: list[list[str | None]], header: bool | None = None) -> list[str]:
    """
    A table as lines of text. `header` says whether its first row names the
    columns: True/False when the file itself says so (an HTML <th>, a Word
    header row), None to judge from the cells (looks_like_header).
    """
    cells = [[squash(c) for c in row] for row in rows]
    cells = [row for row in cells if any(row)]
    if not cells:
        return []
    width = max(len(row) for row in cells)
    cells = [row + [""] * (width - len(row)) for row in cells]
    used = [i for i in range(width) if any(row[i] for row in cells)]     # drop columns nothing is in
    cells = [[row[i] for i in used] for row in cells]

    if header is None:
        header = looks_like_header(cells[0], cells[1:])
    if header and (len(cells) < 2 or sum(1 for c in cells[0] if c) < 2):
        header = False
    if not header:
        return [_plain_row(row) for row in cells]
    head = cells[0]
    lines = [" | ".join(c for c in head if c)]
    lines.extend(line for line in (_header_row_line(head, row) for row in cells[1:]) if line)
    return lines


def sheet_lines(rows: list[list[str]], header: bool | None = None) -> list[str]:
    """The rows of a spreadsheet sheet as lines. A sheet often holds several
    tables one under the other, separated by empty rows: each is written as its
    own table (and judged for a header row on its own). `header` is what the
    file says about the first one."""
    lines: list[str] = []
    block: list[list[str]] = []
    first = True
    for row in [*rows, []]:
        if any(row):
            block.append(row)
        elif block:
            lines.extend(table_lines(block, header if first else None))
            lines.append("")
            block, first = [], False
    while lines and not lines[-1]:
        lines.pop()
    return lines


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #

def _split_long_line(line: str, limit: int) -> list[str]:
    """A line longer than a page (a text file with no line breaks) cut after
    sentences, then at spaces, into pieces of at most `limit` characters."""
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?।॥])\s+", line):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit                # one word longer than a page: cut it
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + len(sentence) + 1 > limit:
            pieces.append(current)
            current = ""
        current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def paginate(text: str, limit: int | None = None) -> list[str]:
    """Running text cut into pages of about `limit` characters, at a blank line
    when there is one near (never inside a line): a document with no pages of
    its own still gets page numbers to cite."""
    limit = limit or config.TEXT_PAGE_CHARS
    lines: list[str] = []
    for line in text.split("\n"):
        lines.extend(_split_long_line(line, limit) if len(line) > limit * 1.5 else [line])
    pages, current, size = [], [], 0
    for line in lines:
        if current and size + len(line) + 1 > limit * 1.5:      # this line would overshoot
            pages.append("\n".join(current).strip("\n"))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
        if size >= limit and not line.strip():                  # a blank line once a page is full
            pages.append("\n".join(current).strip("\n"))
            current, size = [], 0
    if current:
        pages.append("\n".join(current).strip("\n"))
    return [page for page in pages if page.strip()]


def finish(extracted: Extracted) -> list[str]:
    """The pages of a reader's result, final: running text cut into pages,
    tidied, empty pages dropped, and the whole stopped at MAX_EXTRACTED_CHARS."""
    pages = [clean_text(p) for p in extracted.pages]
    if extracted.flow:
        pages = paginate("\n\n".join(p for p in pages if p))
    pages = [p for p in pages if p.strip()]
    budget = config.MAX_EXTRACTED_CHARS
    kept = []
    for page in pages:
        if budget <= 0:
            break
        if len(page) > budget:
            page = page[:budget].rsplit("\n", 1)[0] + "\n[The rest of this document was not read: it is too long.]"
        budget -= len(page)
        kept.append(page)
    return kept


# --------------------------------------------------------------------------- #
# Zip and XML
# --------------------------------------------------------------------------- #

_MEMBER_LIMIT = 100 * 1024 * 1024


def open_zip(path: str, what: str) -> zipfile.ZipFile:
    """A zip-based file (docx, xlsx, epub, ...), refused if it isn't one or if
    it would unpack to an absurd size (a "zip bomb")."""
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise ReaderError(f"This isn't a valid {what} file, or it is damaged.") from exc
    if sum(info.file_size for info in archive.infolist()) > config.MAX_UNPACKED_MB * 1024 * 1024:
        archive.close()
        raise ReaderError(f"This {what} file is too large once unpacked.")
    return archive


def read_member(archive: zipfile.ZipFile, name: str) -> bytes | None:
    try:
        info = archive.getinfo(name)
    except KeyError:
        return None
    if info.file_size > _MEMBER_LIMIT:
        raise ReaderError("A part of this file is too large to read.")
    return archive.read(info)


def parse_xml(data: bytes, what: str) -> ET.Element:
    """Parsed XML. These formats never need entity definitions, and they are
    how an "entity expansion" attack is written, so a file with any is refused."""
    if b"<!ENTITY" in data:
        raise ReaderError(f"This {what} file contains something unsafe and was not read.")
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise ReaderError(f"This {what} file is damaged and could not be read.") from exc


def ln(element: ET.Element) -> str:
    """An element's tag without its namespace."""
    tag = element.tag
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp")


def natural_key(name: str) -> list:
    """Sort key putting image2 before image10."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def zip_images(path: str, what: str, prefixes: tuple[str, ...]) -> Callable[[], Iterator[tuple[str, bytes]]]:
    """The pictures under `prefixes` in a zip file, in name order — loaded one
    at a time, and only if asked for."""
    def load() -> Iterator[tuple[str, bytes]]:
        with open_zip(path, what) as archive:
            names = sorted((n for n in archive.namelist()
                            if n.lower().startswith(prefixes) and n.lower().endswith(IMAGE_TYPES)),
                           key=natural_key)
            for name in names:
                data = read_member(archive, name)
                if data:
                    yield name, data
    return load
