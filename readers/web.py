"""
Web pages and the formats built on them: .html/.htm/.xhtml, a saved page
(.mhtml/.mht), an e-mail (.eml) and an e-book (.epub, a zip of pages).

A page is read the way a person reads it, not as markup: scripts, styles,
menus and hidden parts are left out; paragraphs, headings, lists and line
breaks become lines; a table becomes rows (common.table_lines), with its
header row naming the columns; a definition list ("Policy No." / "MSI/1")
becomes "Policy No.: MSI/1". If a page has a <main> part that holds most of
its text, only that is read, which drops the site's navigation and footer.
"""

from __future__ import annotations

import email
import email.policy
import html
import posixpath
import re
from urllib.parse import unquote

from bs4 import BeautifulSoup, NavigableString, Tag

from readers import common
from readers.common import Extracted, ReaderError, squash

# Content a reader never wants: code, styling, menus, embedded objects.
_SKIP = {"script", "style", "noscript", "template", "svg", "canvas", "iframe", "object",
         "embed", "nav", "head", "select", "datalist", "button", "rp", "audio", "video",
         "map", "dialog"}
_BLOCK = {"p", "div", "section", "article", "aside", "header", "footer", "main", "form",
          "fieldset", "address", "blockquote", "figure", "figcaption", "details", "summary",
          "ul", "ol", "li", "dl", "dt", "dd", "h1", "h2", "h3", "h4", "h5", "h6", "pre",
          "center", "body", "html", "table", "thead", "tbody", "tfoot", "tr", "td", "th",
          "caption", "legend", "menu"}
# Blank line around these, so paragraphs and headings stand apart.
_SPACED = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "hr", "figure"}
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)
_MAX_SPAN = 50


class _Lines:
    """Lines being built: inline pieces gather in `current` until a line ends."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.current: list[str] = []
        self.literal = False            # inside <pre>: keep the spacing
        self.join_next = False          # a <dt> just ended: its <dd> continues the line

    def text(self, piece: str) -> None:
        if not self.literal:
            self.current.append(piece)
            return
        parts = piece.split("\n")
        for index, part in enumerate(parts):
            self.current.append(part)
            if index < len(parts) - 1:
                self.newline()

    def newline(self) -> None:
        joined = "".join(self.current)
        line = joined.rstrip() if self.literal else squash(joined)
        if line.strip():
            self.lines.append(line)
        self.current = []

    def blank(self) -> None:
        self.newline()
        if self.lines and self.lines[-1] != "":
            self.lines.append("")

    def add_lines(self, lines: list[str]) -> None:
        self.newline()
        self.lines.extend(lines)

    def result(self) -> list[str]:
        self.newline()
        return self.lines


def _hidden(tag: Tag) -> bool:
    attrs = tag.attrs or {}
    if "hidden" in attrs or str(attrs.get("aria-hidden", "")).lower() == "true":
        return True
    if str(attrs.get("role", "")).lower() == "navigation":
        return True
    return bool(_HIDDEN_STYLE.search(str(attrs.get("style", ""))))


def _span(value) -> int:
    try:
        return max(1, min(int(str(value).strip()), _MAX_SPAN))
    except (TypeError, ValueError):
        return 1


def _table_rows(table: Tag) -> tuple[list[list[str]], bool | None]:
    """The cells of a data table, as a grid. A cell spanning columns leaves the
    columns it covers empty, and one spanning rows repeats its text down them,
    so every row still lines up with the header."""
    grid: list[list[str]] = []
    carried: dict[int, tuple[str, int]] = {}            # column -> (text, rows still to cover)
    header_row = False
    for row_index, tr in enumerate(table.find_all("tr")):
        cells = tr.find_all(["td", "th"], recursive=False)
        if row_index == 0 and cells and all(c.name == "th" for c in cells):
            header_row = True
        row: list[str] = []
        column = 0
        pending = iter(cells)
        while True:
            if column in carried:
                text, left = carried[column]
                row.append(text)
                carried[column] = (text, left - 1)
                if left - 1 <= 0:
                    del carried[column]
                column += 1
                continue
            cell = next(pending, None)
            if cell is None:
                break
            text = squash(cell.get_text(" "))
            rows_down, across = _span(cell.get("rowspan")), _span(cell.get("colspan"))
            for offset in range(across):
                row.append(text if offset == 0 else "")
                if rows_down > 1:
                    carried[column] = (text if offset == 0 else "", rows_down - 1)
                column += 1
        # Columns still carried beyond the last cell of this row.
        while column in carried:
            text, left = carried[column]
            row.append(text)
            carried[column] = (text, left - 1)
            if left - 1 <= 0:
                del carried[column]
            column += 1
        grid.append(row)
    in_thead = table.find("thead") is not None and bool(grid)
    header = True if (header_row or in_thead) else None
    return grid, header


def _table(table: Tag, out: _Lines) -> None:
    rows, header = _table_rows(table)
    caption = table.find("caption")
    out.blank()
    if caption is not None and squash(caption.get_text(" ")):
        out.add_lines([squash(caption.get_text(" "))])
    out.add_lines(common.table_lines(rows, header))
    out.blank()


def _is_data_table(table: Tag) -> bool:
    """A table of data, as opposed to one used to lay a page out (which has
    other tables inside it): the layout kind is read like any other block."""
    return table.find("table") is None


def _walk(root: Tag, out: _Lines) -> None:
    stack: list[tuple[object, bool]] = [(root, False)]
    while stack:
        node, closing = stack.pop()
        if isinstance(node, Tag):
            name = node.name
            if closing:
                _end(node, name, out)
                continue
            if name in _SKIP or _hidden(node):
                continue
            if name == "table" and _is_data_table(node):
                _table(node, out)
                continue
            _begin(node, name, out)
            stack.append((node, True))
            stack.extend((child, False) for child in reversed(node.contents))
        elif type(node) is NavigableString:      # not a comment, script, style, doctype ...
            out.text(str(node))


def _begin(node: Tag, name: str, out: _Lines) -> None:
    if name == "br":
        out.newline()
    elif name == "hr":
        out.blank()
    elif name == "dd" and out.join_next and out.current:
        out.current.append(" ")
        out.join_next = False
    elif name in _SPACED:
        out.blank()
    elif name in _BLOCK:
        out.newline()
        out.join_next = False
    if name == "li":
        out.current.append("- ")
    elif name == "pre":
        out.literal = True


def _end(node: Tag, name: str, out: _Lines) -> None:
    if name == "pre":
        out.newline()
        out.literal = False
    if name == "dt":
        # A term ends with a colon and its definition continues the same line:
        # "Customer: Anita Rao".
        line = "".join(out.current).rstrip()
        out.current = [line if line.endswith(":") else line + ":"] if line else []
        out.join_next = bool(line)
        return
    if name == "a":
        href = str(node.get("href", ""))
        if href.lower().startswith(("mailto:", "tel:")):
            target = unquote(href.split(":", 1)[1].split("?", 1)[0]).strip()
            if target and target.lower().replace(" ", "") not in node.get_text().lower().replace(" ", ""):
                out.text(f" ({target})")
    if name in _SPACED:
        out.blank()
    elif name in _BLOCK:
        out.newline()


def _words(tag: Tag) -> int:
    return len(tag.get_text(" ").split())


def _content_root(soup: BeautifulSoup) -> Tag:
    body = soup.body or soup
    mains = soup.find_all("main") or soup.find_all(attrs={"role": "main"})
    if len(mains) == 1 and _words(mains[0]) >= 0.5 * max(_words(body), 1):
        return mains[0]
    return body


def _fallback_text(markup: str) -> str:
    """Tags stripped by pattern, for a page nested too deeply to parse properly."""
    markup = re.sub(r"(?is)<(script|style|noscript|template|head)\b.*?</\1\s*>", " ", markup)
    markup = re.sub(r"(?i)<(br|/p|/div|/li|/tr|/h[1-6])\b[^>]*>", "\n", markup)
    return html.unescape(re.sub(r"(?s)<!--.*?-->|<[^>]+>", " ", markup))


def html_lines(markup: str) -> list[str]:
    """The readable lines of an HTML page."""
    try:
        soup = BeautifulSoup(markup, "html.parser")
        out = _Lines()
        _walk(_content_root(soup), out)
        lines = out.result()
        title = squash(soup.title.get_text(" ")) if soup.title else ""
    except RecursionError:
        return [line.strip() for line in _fallback_text(markup).splitlines() if line.strip()]
    if title and not any(title.lower() in line.lower() for line in lines[:3]):
        lines.insert(0, title)
    return lines


def _charset_hint(data: bytes) -> str | None:
    match = re.search(rb"""<meta[^>]+charset\s*=\s*["']?\s*([A-Za-z0-9_\-:.]+)""", data[:4096], re.I)
    return match.group(1).decode("ascii", "ignore") if match else None


def read_html(path: str) -> Extracted:
    with open(path, "rb") as f:
        data = f.read()
    text = html_lines(common.decode_text(data, _charset_hint(data)))
    return Extracted(pages=["\n".join(text)], flow=True)


# --------------------------------------------------------------------------- #
# Saved page (.mhtml) and e-mail (.eml)
# --------------------------------------------------------------------------- #

def _message(path: str):
    with open(path, "rb") as f:
        return email.message_from_binary_file(f, policy=email.policy.default)


def _body_lines(message) -> list[str]:
    part = message.get_body(preferencelist=("html", "plain"))
    if part is None:
        return []
    try:
        content = part.get_content()
    except (LookupError, UnicodeDecodeError):
        content = common.decode_text(part.get_payload(decode=True) or b"")
    if part.get_content_type() == "text/html":
        return html_lines(content)
    return content.splitlines()


def read_mhtml(path: str) -> Extracted:
    message = _message(path)
    if message.is_multipart() or message.get_content_type().startswith("text/"):
        lines = _body_lines(message)
        if lines:
            return Extracted(pages=["\n".join(lines)], flow=True)
    raise ReaderError("No readable page was found in this saved web page.")


def read_eml(path: str) -> Extracted:
    message = _message(path)
    lines = []
    for header in ("Subject", "From", "To", "Cc", "Date"):
        value = squash(str(message.get(header, "")))
        if value:
            lines.append(f"{header}: {value}")
    body = _body_lines(message)
    names =[a.get_filename() for a in message.iter_attachments() if a.get_filename()]
    if names:
        body.extend(["", *(f"Attachment: {squash(name)}" for name in names)])
    if not any(line.strip() for line in body) and not names:
        raise ReaderError("This e-mail has no readable text.")
    return Extracted(pages=["\n".join([*lines, "", *body])], flow=True)


# --------------------------------------------------------------------------- #
# E-book (.epub)
# --------------------------------------------------------------------------- #

def read_epub(path: str) -> Extracted:
    with common.open_zip(path, "EPUB") as archive:
        container = common.read_member(archive, "META-INF/container.xml")
        if container is None:
            raise ReaderError("This isn't a valid EPUB file.")
        rootfile = next((e for e in common.parse_xml(container, "EPUB").iter()
                         if common.ln(e) == "rootfile" and e.get("full-path")), None)
        opf_path = rootfile.get("full-path") if rootfile is not None else ""
        opf_bytes = common.read_member(archive, opf_path)
        if opf_bytes is None:
            raise ReaderError("This isn't a valid EPUB file.")
        opf = common.parse_xml(opf_bytes, "EPUB")
        base = posixpath.dirname(opf_path)

        manifest = {e.get("id"): e for e in opf.iter() if common.ln(e) == "item"}
        spine = [e.get("idref") for e in opf.iter() if common.ln(e) == "itemref"]
        details = [f"{label}: {squash(e.text)}" for label, tag in (("Title", "title"), ("Author", "creator"))
                   for e in opf.iter() if common.ln(e) == tag and squash(e.text)][:4]

        pages: list[str] = []
        for idref in spine:
            item = manifest.get(idref)
            if item is None or "nav" in (item.get("properties") or "").split():
                continue
            if "html" not in (item.get("media-type") or ""):
                continue
            member = posixpath.normpath(posixpath.join(base, unquote(item.get("href") or "")))
            data = common.read_member(archive, member)
            if not data:
                continue
            chapter = "\n".join(html_lines(common.decode_text(data, _charset_hint(data))))
            pages.extend(common.paginate(common.clean_text(chapter)))
    if details and pages:
        pages[0] = "\n".join(details) + "\n\n" + pages[0]
    return Extracted(pages=pages, images=common.zip_images(path, "EPUB", ("",)))
