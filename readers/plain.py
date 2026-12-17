"""
Text-based formats: plain text (.txt .text .log .yaml .yml), Markdown (.md),
comma/tab separated values (.csv .tsv), JSON, XML and Rich Text (.rtf).

Plain text is kept as it is — its own line breaks and column spacing are
exactly what text_processing expects. The structured ones are read for their
content rather than their syntax: Markdown loses its markup characters, CSV
becomes a table, JSON and XML become "Name: value" lines, RTF loses its control
words (and keeps accented and Indian-script letters).
"""

from __future__ import annotations

import codecs
import csv
import io
import json
import re

import config
from readers import common
from readers.common import Extracted, ReaderError, decode_text, ln, squash

csv.field_size_limit(10_000_000)


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def read_text(path: str) -> Extracted:
    return Extracted(pages=[decode_text(_read(path))], flow=True)


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #

_FENCE = re.compile(r"^\s*(?:```|~~~)")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_RULE = re.compile(r"^\s{0,3}(?:[-*_]\s*){3,}$")
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)[^)]*\)")
_EMPHASIS = [(re.compile(p), r"\1") for p in (
    r"\*\*(.+?)\*\*", r"__(.+?)__", r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])",
    r"(?<![\w_])_(?!\s)(.+?)(?<!\s)_(?![\w_])", r"~~(.+?)~~", r"`([^`]+)`")]


def _inline_markdown(line: str) -> str:
    line = _IMAGE.sub(r"\1", line)
    line = _LINK.sub(lambda m: m.group(1) if m.group(1) == m.group(2) else f"{m.group(1)} ({m.group(2)})", line)
    for pattern, replacement in _EMPHASIS:
        line = pattern.sub(replacement, line)
    line = re.sub(r"<[^>\n]+>", "", line)                     # inline HTML
    return line


def _markdown_cells(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    return [c.replace("\\|", "|").strip() for c in re.split(r"(?<!\\)\|", line)]


def read_markdown(path: str) -> Extracted:
    out: list[str] = []
    table: list[list[str]] = []
    ruled = False

    def flush() -> None:
        nonlocal table, ruled
        if table:
            out.extend(["", *common.table_lines([[_inline_markdown(c) for c in r] for r in table],
                                                True if ruled else None), ""])
        table, ruled = [], False

    fenced = False
    source = decode_text(_read(path)).replace("\r\n", "\n").split("\n")
    for index, raw in enumerate(source):
        if _FENCE.match(raw):
            flush()
            fenced = not fenced
            continue
        if fenced:
            out.append(raw.rstrip())
            continue
        if "|" in raw:
            if table and _TABLE_RULE.match(raw):
                ruled = len(table) == 1                      # the line under the header row
                continue
            following = source[index + 1] if index + 1 < len(source) else ""
            # A row of a table: written between pipes, already inside a table, or
            # the header row (the line after it is the ---|--- rule).
            if (table or _TABLE_ROW.match(raw)
                    or (_TABLE_RULE.match(following) and "|" in following)):
                table.append(_markdown_cells(raw))
                continue
        flush()
        if _RULE.match(raw):
            out.append("")
            continue
        line = re.sub(r"^\s{0,3}#{1,6}\s+|\s+#+\s*$", "", raw)
        line = re.sub(r"^(\s*)>+\s?", r"\1", line)
        line = re.sub(r"^(\s*)[*+]\s+", r"\1- ", line)
        line = re.sub(r"^(\s*)[-*+] \[[ xX]\]\s+", r"\1- ", line)
        out.append(_inline_markdown(line).rstrip())
    flush()
    return Extracted(pages=["\n".join(out)], flow=True)


# --------------------------------------------------------------------------- #
# CSV / TSV
# --------------------------------------------------------------------------- #

def _delimiter(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        counts = {d: sample.count(d) for d in ",;\t|"}
        return max(counts, key=counts.get) if any(counts.values()) else ","


def read_csv(path: str, extension: str = "csv") -> Extracted:
    text = decode_text(_read(path))
    delimiter = "\t" if extension == "tsv" else _delimiter(text[:16384])
    rows: list[list[str]] = []
    cut = False
    try:
        for row in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter):
            if len(rows) >= config.SPREADSHEET_MAX_ROWS:
                cut = True
                break
            rows.append(row)
    except csv.Error as exc:
        raise ReaderError(f"This file could not be read as a table: {exc}") from exc
    lines = common.sheet_lines(rows)
    if cut:
        lines.append(f"[Only the first {config.SPREADSHEET_MAX_ROWS} rows were read.]")
    return Extracted(pages=["\n".join(lines)], flow=True)


# --------------------------------------------------------------------------- #
# JSON and XML
# --------------------------------------------------------------------------- #

def _label(name: str) -> str:
    return squash(re.sub(r"[_\-]+", " ", str(name)))


def _scalar(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return squash(str(value))


def _flatten(value, trail: list[str], out: list[str], depth: int = 0) -> None:
    """JSON as "Label: value" lines. A value inside objects is labelled by its
    own name and its parent's ("holder name"), as short as stays clear; the
    items of a list of objects are separated by blank lines."""
    label = " ".join(trail[-2:])
    if depth > 40:
        out.append(f"{label}: …" if label else "…")
    elif isinstance(value, dict):
        for key, child in value.items():
            _flatten(child, [*trail, _label(key)], out, depth + 1)
    elif isinstance(value, list):
        if all(not isinstance(item, (dict, list)) for item in value):
            items = [s for s in (_scalar(item) for item in value) if s]
            if items:
                out.append(f"{label}: {', '.join(items)}" if label else ", ".join(items))
        else:
            for item in value:
                out.append("")
                _flatten(item, trail, out, depth + 1)
            out.append("")
    else:
        text = _scalar(value)
        if text:
            out.append(f"{label}: {text}" if label else text)


def read_json(path: str) -> Extracted:
    text = decode_text(_read(path))
    try:
        value = json.loads(text)
    except ValueError:
        return Extracted(pages=[text], flow=True)           # not strict JSON (JSON Lines ...): as plain text
    out: list[str] = []
    _flatten(value, [], out)
    return Extracted(pages=["\n".join(out)], flow=True)


def _xml_lines(element, trail: list[str], out: list[str], depth: int = 0) -> None:
    name = _label(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", ln(element)))
    label = " ".join([*trail[-1:], name]) if trail else name
    text = squash(element.text)
    children = [child for child in element if isinstance(child.tag, str)]
    if depth > 100:
        return
    if text:
        out.append(f"{label}: {text}")
    elif not children and element.attrib:
        out.append(f"{label}: " + ", ".join(f"{_label(ln_attr(k))}={squash(v)}" for k, v in element.attrib.items()))
    seen = {}
    for child in children:
        seen[ln(child)] = seen.get(ln(child), 0) + 1
    for child in children:
        if len(child) and seen[ln(child)] > 1:
            out.append("")                                   # one of several records
        _xml_lines(child, [name], out, depth + 1)
        tail = squash(child.tail)
        if tail:
            out.append(tail)


def ln_attr(key: str) -> str:
    return key.rsplit("}", 1)[-1]


def read_xml(path: str) -> Extracted:
    data = _read(path)
    root = common.parse_xml(data, "XML")
    if ln(root).lower() == "html":                           # XHTML saved as .xml
        from readers import web
        return Extracted(pages=["\n".join(web.html_lines(decode_text(data)))], flow=True)
    out: list[str] = []
    _xml_lines(root, [], out)
    return Extracted(pages=["\n".join(out)], flow=True)


# --------------------------------------------------------------------------- #
# Rich Text (.rtf)
# --------------------------------------------------------------------------- #

# Groups that hold settings, fonts, pictures or field codes — not text.
_RTF_SKIP = {"fonttbl", "colortbl", "stylesheet", "info", "pict", "object", "listtable",
             "listoverridetable", "rsidtbl", "generator", "themedata", "colorschememapping",
             "datastore", "latentstyles", "xmlnstbl", "fldinst", "bkmkstart", "bkmkend",
             "header", "footer", "headerl", "headerr", "headerf", "footerl", "footerr",
             "footerf", "revtbl", "private", "mmathPr", "pgdsc", "operator", "title",
             "subject", "author", "keywords", "comment", "company", "nonshppict", "shpinst"}
_RTF_WORD = re.compile(r"\\([A-Za-z]+)(-?\d+)? ?")
_RTF_BREAK = {"par", "sect", "page", "line", "row"}


def rtf_text(data: bytes) -> str:
    text = data.decode("latin-1")
    out: list[str] = []
    stack: list[tuple[bool, int]] = []
    skip, unicode_skip, to_skip = False, 1, 0
    encoding = "cp1252"
    raw = bytearray()                       # \'hh bytes waiting to be decoded together

    def flush_bytes() -> None:
        if raw:
            if not skip:
                out.append(bytes(raw).decode(encoding, errors="replace"))
            raw.clear()

    i, n = 0, len(text)
    while i < n:
        char = text[i]
        if char == "{":
            flush_bytes()
            stack.append((skip, unicode_skip))
            i += 1
        elif char == "}":
            flush_bytes()
            skip, unicode_skip = stack.pop() if stack else (False, 1)
            i += 1
        elif char == "\\":
            nxt = text[i + 1] if i + 1 < n else ""
            if nxt == "'":
                digits = text[i + 2:i + 4]
                if to_skip:
                    to_skip -= 1
                elif len(digits) == 2:
                    try:
                        raw.append(int(digits, 16))
                    except ValueError:
                        pass
                i += 4
                continue
            flush_bytes()
            if nxt in ("\\", "{", "}"):
                if not skip and not to_skip:
                    out.append(nxt)
                elif to_skip:
                    to_skip -= 1
                i += 2
            elif nxt == "*":
                skip = True                                   # an optional destination: not text
                i += 2
            elif nxt in ("\n", "\r"):
                out.append("\n")
                i += 2
            elif nxt == "~":
                out.append(" ")
                i += 2
            elif nxt == "_":
                out.append("-")
                i += 2
            elif nxt.isalpha():
                match = _RTF_WORD.match(text, i)
                word, param = match.group(1), match.group(2)
                i = match.end()
                if word in _RTF_SKIP:
                    skip = True
                elif word == "ansicpg" and param:
                    try:
                        encoding = codecs.lookup(f"cp{param}").name
                    except LookupError:
                        encoding = "cp1252"
                elif word == "uc" and param:
                    unicode_skip = max(0, int(param))
                elif word == "u" and param and not skip:
                    code = int(param)
                    out.append(chr(code + 65536 if code < 0 else code))
                    to_skip = unicode_skip
                elif word == "bin" and param:
                    i += int(param)
                elif skip:
                    pass
                elif word in _RTF_BREAK:
                    out.append("\n")
                elif word in ("tab", "cell", "nestcell"):
                    out.append("\t")
                elif word == "emdash":
                    out.append("—")
                elif word == "endash":
                    out.append("–")
                elif word in ("lquote", "rquote"):
                    out.append("'")
                elif word in ("ldblquote", "rdblquote"):
                    out.append('"')
                elif word == "bullet":
                    out.append("•")
            else:
                i += 2
        elif char in "\r\n":
            i += 1
        else:
            if to_skip:
                to_skip -= 1
            elif not skip:
                flush_bytes()
                out.append(char)
            i += 1
    flush_bytes()
    return "".join(out)


def read_rtf(path: str) -> Extracted:
    data = _read(path)
    if not data.lstrip().startswith(b"{\\rtf"):
        raise ReaderError("This isn't a valid RTF file.")
    return Extracted(pages=[rtf_text(data)], flow=True)
