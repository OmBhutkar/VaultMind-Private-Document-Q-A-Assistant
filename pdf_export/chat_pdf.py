"""
The saved chat history (chat_history.store.load) as a PDF, with reportlab Platypus.

    build(user_id, messages, username=None, subtitle="Chat history") -> BytesIO

  * a gradient banner (_Banner): app name, "Chat history", whose it is, export date and
    a message-count badge; then summary cards (questions, answers, documents cited, the
    dates it spans) and the documents the answers came from;
  * the conversation as a chat: a date divider whenever the day changes, each question
    a right-aligned indigo bubble labelled "You", each answer a white card with a green
    edge labelled "AI Assistant" and its sources underneath — an answer that found
    nothing in an amber card, so it stands apart; a question is kept on the same page
    as its answer whenever the two fit on one;
  * "- " / "•" lines become real bullets, "1." lines a real numbered list, nested by indent;
  * "| A | B |" lines become a real table — header row shaded, cells wrapped, columns
    sized to what they hold (a short key column narrow, a comparison's columns shared
    evenly), a row repeated word for word shown once, long tables split across pages
    with their header repeated;
  * a running title on every page after the first, "Page N of M" in every footer.

Turns are one-column tables with ONE ROW PER PARAGRAPH, so a long answer splits
across pages between paragraphs (a single-cell table cannot split and would fail);
an answer's table goes in as rows of at most _TABLE_ROWS_PER_PART rows for the same reason.

Text is drawn in Nirmala UI on Windows — Latin plus every Indian script — or a Noto /
DejaVu font elsewhere, falling back to Helvetica (Latin only). reportlab places glyphs
without complex-script shaping, so Devanagari/Tamil conjuncts and vowel signs can sit
slightly differently than in a browser; the characters themselves are all there.
"""

from __future__ import annotations

import io
import os
import re
from datetime import datetime
from functools import lru_cache
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import Flowable, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

APP_NAME = "Document AI"

INK = colors.HexColor("#111827")
MUTED = colors.HexColor("#6b7280")
FAINT = colors.HexColor("#9ca3af")
BRAND = colors.HexColor("#4f46e5")
BRAND_2 = colors.HexColor("#7c3aed")          # the banner's gradient runs BRAND -> BRAND_2
BRAND_DARK = colors.HexColor("#3730a3")
BRAND_SOFT = colors.HexColor("#e0e7ff")
USER_BG = colors.HexColor("#eef2ff")
USER_EDGE = colors.HexColor("#818cf8")
QUESTION_BG = BRAND                            # a question: an indigo bubble, white text
ASSISTANT_BG = colors.HexColor("#ffffff")
ASSISTANT_EDGE = colors.HexColor("#10b981")
NOT_FOUND_BG = colors.HexColor("#fffbeb")      # an answer that found nothing: amber
NOT_FOUND_EDGE = colors.HexColor("#f59e0b")
NOT_FOUND_BORDER = colors.HexColor("#fde68a")
DAY_BG = colors.HexColor("#f3f4f6")
CARD_BORDER = colors.HexColor("#e5e7eb")
STAT_ACCENTS = ("#4f46e5", "#10b981", "#f59e0b", "#0ea5e9")   # the summary cards' top edges
RULE = colors.HexColor("#e5e7eb")
TABLE_HEAD = colors.HexColor("#eef2ff")
TABLE_ZEBRA = colors.HexColor("#f9fafb")
TABLE_GRID = colors.HexColor("#d1d5db")

MARGIN = 18 * mm
WIDTH = A4[0] - 2 * MARGIN
_CARD_PADDING = 11 + 10                 # left + right padding of a message card
_INNER = WIDTH - _CARD_PADDING          # what a table inside a card may be wide

_WINDOWS_FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
# (regular file, its index in a .ttc, bold file, its index)
_FONT_CANDIDATES = (
    (os.path.join(_WINDOWS_FONTS, "Nirmala.ttc"), 0, os.path.join(_WINDOWS_FONTS, "Nirmala.ttc"), 1),
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", 0,
     "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0, "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
    (os.path.join(_WINDOWS_FONTS, "arial.ttf"), 0, os.path.join(_WINDOWS_FONTS, "arialbd.ttf"), 0),
)

_BULLET_LINE = re.compile(r"^(\s*)[-•*–]\s+(.*\S)\s*$")
_NUMBERED_LINE = re.compile(r"^(\s*)(\d{1,3}|[a-z]|[ivx]{1,4})[.)]\s+(.*\S)\s*$")
_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_RULE = re.compile(r"^\s*\|?[\s:|-]*-{2,}[\s:|-]*\|?\s*$")
_LONG_PARAGRAPH = 1500      # characters; longer ones are cut at a space so every table row fits a page
_TABLE_ROWS_PER_PART = 8    # an answer's table goes in as parts this long, so a page can break between them
_KEY_COLUMN = 24            # a first column whose cells are all this short is a key column (dates, labels)


@lru_cache(maxsize=1)
def _fonts() -> tuple[str, str]:
    """(regular, bold) font names, registered once."""
    for regular, regular_index, bold, bold_index in _FONT_CANDIDATES:
        if not (os.path.exists(regular) and os.path.exists(bold)):
            continue
        try:
            pdfmetrics.registerFont(TTFont("ChatSans", regular, subfontIndex=regular_index))
            pdfmetrics.registerFont(TTFont("ChatSans-Bold", bold, subfontIndex=bold_index))
        except Exception:  # a broken font file: try the next one
            continue
        pdfmetrics.registerFontFamily("ChatSans", normal="ChatSans", bold="ChatSans-Bold",
                                      italic="ChatSans", boldItalic="ChatSans-Bold")
        return "ChatSans", "ChatSans-Bold"
    return "Helvetica", "Helvetica-Bold"


@lru_cache(maxsize=1)
def _styles() -> dict:
    regular, bold = _fonts()
    body = ParagraphStyle("body", fontName=regular, fontSize=10, leading=14.5, textColor=INK, spaceAfter=1.5)
    return {
        "title": ParagraphStyle("title", fontName=bold, fontSize=18, leading=22, textColor=colors.white),
        "subtitle": ParagraphStyle("subtitle", fontName=regular, fontSize=10, leading=14, textColor=BRAND_SOFT),
        "meta": ParagraphStyle("meta", fontName=regular, fontSize=9, leading=13, textColor=colors.white,
                               alignment=2),
        "label": ParagraphStyle("label", fontName=bold, fontSize=9.5, leading=13, textColor=INK, spaceAfter=3),
        "body": body,
        "bullets": [ParagraphStyle(f"bullet{depth}", parent=body, leftIndent=14 + 14 * depth,
                                   bulletIndent=3 + 14 * depth, bulletFontName=regular)
                    for depth in range(5)],
        "numbered": [ParagraphStyle(f"numbered{depth}", parent=body, leftIndent=18 + 14 * depth,
                                    bulletIndent=2 + 14 * depth, bulletFontName=bold, bulletColor=BRAND)
                     for depth in range(5)],
        "cell": ParagraphStyle("cell", fontName=regular, fontSize=9, leading=12.5, textColor=INK),
        "head_cell": ParagraphStyle("head_cell", fontName=bold, fontSize=9, leading=12.5, textColor=BRAND_DARK),
        "sources": ParagraphStyle("sources", fontName=regular, fontSize=8, leading=11, textColor=MUTED,
                                  spaceBefore=4),
        "stat_value": ParagraphStyle("stat_value", fontName=bold, fontSize=16, leading=19, textColor=INK),
        "stat_small": ParagraphStyle("stat_small", fontName=bold, fontSize=10.5, leading=19, textColor=INK),
        "stat_label": ParagraphStyle("stat_label", fontName=regular, fontSize=8, leading=10, textColor=MUTED),
        "empty": ParagraphStyle("empty", parent=body, textColor=MUTED, alignment=1, spaceBefore=24),
        "question": ParagraphStyle("question", parent=body, textColor=colors.white),
        "question_label": ParagraphStyle("question_label", fontName=bold, fontSize=9, leading=13,
                                         textColor=colors.white, spaceAfter=2),
        "not_found": ParagraphStyle("not_found", parent=body, textColor=colors.HexColor("#92400e")),
        "section": ParagraphStyle("section", fontName=bold, fontSize=11.5, leading=15, textColor=INK),
        "documents": ParagraphStyle("documents", fontName=regular, fontSize=8.5, leading=15, textColor=MUTED),
        "day": ParagraphStyle("day", fontName=bold, fontSize=7.5, leading=10, textColor=MUTED, alignment=1),
    }


def _pieces(text: str) -> list[str]:
    """`text` in pieces of at most _LONG_PARAGRAPH characters, cut at spaces."""
    pieces = []
    while len(text) > _LONG_PARAGRAPH:
        cut = text.rfind(" ", 0, _LONG_PARAGRAPH)
        cut = cut if cut > 0 else _LONG_PARAGRAPH
        pieces.append(text[:cut])
        text = text[cut:].lstrip()
    return pieces + [text] if text else pieces


_BOLD_SPAN = re.compile(r"\*\*(.+?)\*\*")


def _markup(piece: str) -> str:
    """A piece of an answer as reportlab markup: escaped, its "**bold**" spans (the
    key values the chat model highlights, modules/rag.SYSTEM_PROMPT) drawn bold, and
    any "**" left unpaired (a span split across pieces) dropped rather than printed."""
    return _BOLD_SPAN.sub(r"<b>\1</b>", escape(piece)).replace("**", "")


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #

def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _table_rows(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    """(header, rows) of "| a | b |" lines: every row as wide as the header (a short one
    padded, a long one's extra cells joined into the last), a row repeated word for
    word kept once (answers saved before modules/answer_format dropped them)."""
    head, *rest = [_cells(line) for line in lines if not _TABLE_RULE.match(line)]
    width = len(head)
    rows, seen = [], set()
    for row in rest:
        row = row[:width - 1] + [" | ".join(row[width - 1:])] if len(row) > width else row + [""] * (width - len(row))
        key = tuple(" ".join(cell.split()).casefold() for cell in row)
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
    return head, rows


def _column_widths(head: list[str], rows: list[list[str]], total: float) -> list[float]:
    """A short first column (dates, labels) gets what it needs; the other columns share
    the rest by how much they hold, none narrower than a fair minimum."""
    count = len(head)
    if count == 1:
        return [total]
    lengths = [max([len(head[i])] + [len(row[i]) for row in rows]) for i in range(count)]
    widths: list[float] = []
    rest_total, columns = total, list(range(count))
    if lengths[0] <= _KEY_COLUMN:
        key = min(max(lengths[0] * 5.6 + 16, 52), total * 0.32)
        widths.append(key)
        rest_total -= key
        columns = columns[1:]
    weights = [max(min(lengths[i], 400), 12) ** 0.5 for i in columns]   # sentences don't starve short columns
    floor = rest_total / len(columns) * 0.45
    shares = [max(rest_total * w / sum(weights), floor) for w in weights]
    scale = rest_total / sum(shares)
    return widths + [share * scale for share in shares]


def _table(lines: list[str], total: float = _INNER) -> list[Table]:
    """An answer's markdown table as real tables: parts of _TABLE_ROWS_PER_PART rows,
    each with the header, so a long one breaks across pages cleanly."""
    styles = _styles()
    head, rows = _table_rows(lines)
    widths = _column_widths(head, rows, total)
    header = [Paragraph(_markup(cell), styles["head_cell"]) for cell in head]
    parts = []
    for start in range(0, max(len(rows), 1), _TABLE_ROWS_PER_PART):
        chunk = rows[start:start + _TABLE_ROWS_PER_PART]
        data = [header] + [[Paragraph(_markup(cell) or "&nbsp;", styles["cell"]) for cell in row] for row in chunk]
        table = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
        commands = [
            ("BACKGROUND", (0, 0), (-1, 0), TABLE_HEAD),
            ("LINEBELOW", (0, 0), (-1, 0), 0.9, BRAND),
            ("BOX", (0, 0), (-1, -1), 0.6, TABLE_GRID),
            ("INNERGRID", (0, 1), (-1, -1), 0.35, TABLE_GRID),
            ("LINEAFTER", (0, 0), (-2, 0), 0.35, TABLE_GRID),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ]
        commands += [("BACKGROUND", (0, r), (-1, r), TABLE_ZEBRA) for r in range(2, len(data), 2)]
        table.setStyle(TableStyle(commands))
        parts.append(table)
    return parts


# --------------------------------------------------------------------------- #
# one message
# --------------------------------------------------------------------------- #

def _body(text: str, plain: str = "body") -> list:
    """The message text as flowables: one paragraph per line, "- " lines as bullets,
    "1." lines as a numbered list, "| a | b |" lines as a real table. `plain`: the style
    of an ordinary line (a not-found answer's amber text)."""
    styles = _styles()
    flowables: list = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if _TABLE_LINE.match(line):
            block = []
            while i < len(lines) and _TABLE_LINE.match(lines[i]):
                block.append(lines[i])
                i += 1
            if any(not _TABLE_RULE.match(row) for row in block):
                flowables += [Spacer(1, 3), *_table(block), Spacer(1, 4)]
            continue
        i += 1
        if not line.strip():
            continue
        bullet = _BULLET_LINE.match(line)
        numbered = None if bullet else _NUMBERED_LINE.match(line)
        if bullet:
            depth = min(len(bullet.group(1).expandtabs(4)) // 2, len(styles["bullets"]) - 1)
            for n, piece in enumerate(_pieces(bullet.group(2))):
                flowables.append(Paragraph(_markup(piece), styles["bullets"][depth],
                                           bulletText=("•" if depth == 0 else "–") if n == 0 else None))
        elif numbered:
            depth = min(len(numbered.group(1).expandtabs(4)) // 2, len(styles["numbered"]) - 1)
            for n, piece in enumerate(_pieces(numbered.group(3))):
                flowables.append(Paragraph(_markup(piece), styles["numbered"][depth],
                                           bulletText=f"{numbered.group(2)}." if n == 0 else None))
        else:
            flowables += [Paragraph(_markup(piece), styles[plain]) for piece in _pieces(line.strip())]
    return flowables or [Paragraph("&nbsp;", styles[plain])]


def _sources(sources: list[dict]) -> Paragraph | None:
    seen, names = set(), []
    for source in sources or []:
        name, page = source.get("filename") or "", source.get("page_number")
        if not name or (name, page) in seen:
            continue
        seen.add((name, page))
        names.append(f"{name} (p. {page})" if page is not None else name)
    if not names:
        return None
    chips = ' <font color="#d1d5db">·</font> '.join(f'<font color="#4f46e5">{escape(n)}</font>' for n in names)
    return Paragraph(f'<b>Sources:</b> {chips}', _styles()["sources"])


def _time(timestamp: str) -> str:
    try:
        return datetime.fromisoformat(timestamp).strftime("%H:%M")
    except (TypeError, ValueError):
        return ""


# The app's "nothing found" answers (modules/extractive.NOT_FOUND_MESSAGE and the
# chat model's own sentence): drawn in amber, so a reader sees at once what wasn't found.
_NOT_FOUND = re.compile(r"^\s*(?:information not found|i could not find|i couldn't find|no information)", re.I)


def _question(message: dict) -> Table:
    """A question: a right-aligned indigo bubble, as wide as its text needs."""
    styles = _styles()
    regular, bold = _fonts()
    text = message.get("text", "")
    when = _time(message.get("timestamp", ""))
    lines = [line.strip() for line in text.splitlines() if line.strip()] or [""]
    label = 'You' + (f'<font color="#c7d2fe" size="8">&nbsp;&nbsp;{escape(when)}</font>' if when else "")
    needed = max([pdfmetrics.stringWidth(line, regular, 10) for line in lines]
                 + [pdfmetrics.stringWidth(f"You  {when}", bold, 9)]) + 30
    width = min(max(needed, WIDTH * 0.28), WIDTH * 0.8)
    rows = [Paragraph(label, styles["question_label"])]
    rows += [Paragraph(_markup(piece), styles["question"]) for line in lines for piece in _pieces(line) or [""]]
    table = Table([[row] for row in rows], colWidths=[width], hAlign="RIGHT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), QUESTION_BG),
        ("ROUNDEDCORNERS", [10, 10, 10, 10]),
        ("LEFTPADDING", (0, 0), (-1, -1), 13),
        ("RIGHTPADDING", (0, 0), (-1, -1), 13),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
        ("TOPPADDING", (0, 0), (-1, 0), 8),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 9),
    ]))
    return table


def _answer(message: dict) -> Table:
    """An answer: a white card with a green edge and an "AI" tag (amber when it found
    nothing), its sources under a hairline at the bottom."""
    styles = _styles()
    text = message.get("text", "")
    missing = bool(_NOT_FOUND.match(text))
    when = _time(message.get("timestamp", ""))
    tag, name = ("#f59e0b", "#b45309") if missing else ("#10b981", "#047857")
    label = Paragraph(f'<font backColor="{tag}" color="#ffffff" size="7.5">&nbsp;AI&nbsp;</font>&nbsp;&nbsp;'
                      f'<font color="{name}">Assistant</font>'
                      + (f'&nbsp;&nbsp;<font size="8" color="#9ca3af">{escape(when)}</font>' if when else ""),
                      styles["label"])
    rows = [label, *_body(text, plain="not_found" if missing else "body")]
    sources = _sources(message.get("sources"))
    if sources:
        rows.append(sources)
    table = Table([[row] for row in rows], colWidths=[WIDTH], hAlign="LEFT")
    commands = [
        ("BACKGROUND", (0, 0), (-1, -1), NOT_FOUND_BG if missing else ASSISTANT_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, NOT_FOUND_BORDER if missing else CARD_BORDER),
        ("LINEBEFORE", (0, 0), (0, -1), 3, NOT_FOUND_EDGE if missing else ASSISTANT_EDGE),
        ("ROUNDEDCORNERS", [8, 8, 8, 8]),
        ("LEFTPADDING", (0, 0), (-1, -1), 13),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
        ("TOPPADDING", (0, 0), (-1, 0), 9),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
    ]
    if sources:
        commands += [("LINEABOVE", (0, -1), (-1, -1), 0.4, CARD_BORDER), ("TOPPADDING", (0, -1), (-1, -1), 6)]
    table.setStyle(TableStyle(commands))
    return table


def _turn(message: dict) -> Table:
    return _question(message) if message.get("role") == "user" else _answer(message)


def _day_divider(day: str) -> Table:
    """ "TUESDAY, 20 OCTOBER 2026" in a small grey pill, centred: the chat's days."""
    regular, bold = _fonts()
    label = day.upper()
    width = pdfmetrics.stringWidth(label, bold, 7.5) + 26
    pill = Table([[Paragraph(escape(label), _styles()["day"])]], colWidths=[width], hAlign="CENTER")
    pill.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), DAY_BG), ("ROUNDEDCORNERS", [8, 8, 8, 8]),
                              ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return pill


def _pill(message: dict) -> Table:
    """A scope change ("Switched to Insurance.") — a centred note, as in the chat."""
    style = ParagraphStyle("pill", parent=_styles()["sources"], alignment=1, spaceBefore=0, textColor=BRAND_DARK)
    pill = Table([[Paragraph(escape(message.get("text", "")), style)]], colWidths=[WIDTH * 0.6], hAlign="CENTER")
    pill.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BRAND_SOFT), ("ROUNDEDCORNERS", [8, 8, 8, 8]),
                              ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return pill


# --------------------------------------------------------------------------- #
# the page
# --------------------------------------------------------------------------- #

class _Banner(Flowable):
    """The first page's header: a rounded indigo-to-violet gradient with the app's mark
    and name, the title, whose export it is and when, and a count badge on the right.
    Drawn by itself (no page template needed), so text_export's PDF uses it too."""

    def __init__(self, title: str, meta: str, badge: str, height: float = 34 * mm):
        super().__init__()
        self.title, self.meta, self.badge, self.height = title, meta, badge, height

    def wrap(self, available_width, available_height):
        # as wide as the cards and tables under it (WIDTH: the frame's own 6 pt padding
        # included), centred on the frame
        self.width = max(WIDTH, available_width)
        self._shift = (available_width - self.width) / 2
        return available_width, self.height

    @staticmethod
    def _fit(text: str, font: str, size: float, room: float, smallest: float) -> tuple[str, float]:
        """`text` at the largest size down to `smallest` that fits `room`, else cut short."""
        while size > smallest and pdfmetrics.stringWidth(text, font, size) > room:
            size -= 1
        while len(text) > 4 and pdfmetrics.stringWidth(text, font, size) > room:
            text = text[:-2].rstrip() + "…"
        return text, size

    def draw(self):
        c, w, h = self.canv, self.width, self.height
        regular, bold = _fonts()
        c.translate(self._shift, 0)
        c.saveState()
        shape = c.beginPath()
        shape.roundRect(0, 0, w, h, 12)
        c.clipPath(shape, stroke=0, fill=0)
        c.linearGradient(0, h, w, 0, (BRAND, BRAND_2), extend=True)
        c.setFillColor(colors.white)                     # soft light circles, top right and bottom
        c.setFillAlpha(0.09)
        c.circle(w - 40, h + 6, 62, stroke=0, fill=1)
        c.circle(w - 150, -46, 58, stroke=0, fill=1)
        c.setFillAlpha(0.06)
        c.circle(w * 0.46, h + 30, 48, stroke=0, fill=1)
        c.restoreState()

        # the mark: a white sparkle in a translucent tile, then the app's name
        c.saveState()
        c.setFillColor(colors.white)
        c.setFillAlpha(0.2)
        c.roundRect(16, h - 27, 15, 15, 4, stroke=0, fill=1)
        c.setFillAlpha(1)
        x, y, r = 23.5, h - 19.5, 5
        star = c.beginPath()
        star.moveTo(x, y + r)
        for dx, dy in ((1.3, 1.3), (r, 0), (1.3, -1.3), (0, -r), (-1.3, -1.3), (-r, 0), (-1.3, 1.3)):
            star.lineTo(x + dx, y + dy)
        star.close()
        c.drawPath(star, stroke=0, fill=1)
        c.restoreState()
        c.setFillColor(BRAND_SOFT)
        c.setFont(bold, 9)
        c.drawString(37, h - 23, APP_NAME)

        badge_width = pdfmetrics.stringWidth(self.badge, bold, 8.5) + 22
        title, size = self._fit(self.title, bold, 21, w - 32 - badge_width - 20, 13)
        c.setFillColor(colors.white)
        c.setFont(bold, size)
        c.drawString(16, h / 2 - size * 0.32 - 2, title)
        meta, _ = self._fit(self.meta, regular, 9, w - 32, 9)
        c.setFillColor(colors.HexColor("#e0e7ff"))
        c.setFont(regular, 9)
        c.drawString(16, 13, meta)

        c.saveState()                                    # the badge: "9 messages"
        c.setFillColor(colors.white)
        c.setFillAlpha(0.18)
        c.roundRect(w - 16 - badge_width, h / 2 - 9, badge_width, 19, 9.5, stroke=0, fill=1)
        c.restoreState()
        c.setFillColor(colors.white)
        c.setFont(bold, 8.5)
        c.drawCentredString(w - 16 - badge_width / 2, h / 2 - 2.6, self.badge)


def _header(username: str | None, count: int, subtitle: str, noun: str = "message") -> _Banner:
    """The banner: `subtitle` as its title ("Chat history", "Chat about invoice.pdf",
    "Extracted text"), whose it is and when, and "N messages" (or pages) as its badge."""
    exported = f"Exported {datetime.now().strftime('%d %b %Y, %H:%M')}"
    meta = f"{username} · {exported}" if username else exported
    return _Banner(subtitle, meta, f"{count} {noun}{'' if count == 1 else 's'}")


def _period(days: list) -> str:
    """The dates a chat spans, short: "20 Oct 2026", "20 – 21 Oct 2026", "28 Oct – 2 Nov 2026"."""
    if not days:
        return "—"
    first, last = days[0], days[-1]
    if first == last:
        return first.strftime("%d %b %Y")
    if (first.year, first.month) == (last.year, last.month):
        return f"{first.day:02d} – {last.strftime('%d %b %Y')}"
    if first.year == last.year:
        return f"{first.strftime('%d %b')} – {last.strftime('%d %b %Y')}"
    return f"{first.strftime('%d %b %Y')} – {last.strftime('%d %b %Y')}"


def _summary(messages: list[dict]) -> Table | None:
    """A row of white cards, each with its own coloured top edge: questions, answers,
    documents cited, the dates the chat spans."""
    if not messages:
        return None
    styles = _styles()
    questions = sum(1 for m in messages if m.get("role") == "user" and m.get("kind") != "switch")
    answers = sum(1 for m in messages if m.get("role") == "assistant" and m.get("kind") != "switch")
    documents = {s.get("filename") for m in messages for s in m.get("sources") or [] if s.get("filename")}
    days = sorted({d for d in (_date(m.get("timestamp", "")) for m in messages) if d})
    cards = [(str(questions), "Questions"), (str(answers), "Answers"), (str(len(documents)), "Documents cited"),
             (_period(days), "Dates")]
    cells = [[Paragraph(escape(value), styles["stat_value"] if i < 3 else styles["stat_small"]),
              Paragraph(label, styles["stat_label"])] for i, (value, label) in enumerate(cards)]
    gap = 7
    width = (WIDTH - gap * 3) / 4
    table = Table([[cells[0], "", cells[1], "", cells[2], "", cells[3]]],
                  colWidths=[width, gap, width, gap, width, gap, width])
    commands = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9), ("LEFTPADDING", (0, 0), (-1, -1), 11)]
    for n, column in enumerate((0, 2, 4, 6)):
        commands += [("BACKGROUND", (column, 0), (column, 0), colors.white),
                     ("BOX", (column, 0), (column, 0), 0.6, CARD_BORDER),
                     ("LINEABOVE", (column, 0), (column, 0), 2.5, colors.HexColor(STAT_ACCENTS[n]))]
    table.setStyle(TableStyle(commands))
    return table


def _documents(messages: list[dict]) -> Paragraph | None:
    """ "Documents in this chat" and each one's name in a soft chip, most cited first."""
    counts: dict[str, int] = {}
    for message in messages:
        for name in {s.get("filename") for s in message.get("sources") or [] if s.get("filename")}:
            counts[name] = counts.get(name, 0) + 1
    if not counts:
        return None
    names = sorted(counts, key=lambda n: (-counts[n], n.casefold()))
    chips = "&nbsp;&nbsp;".join(f'<font backColor="#eef2ff" color="#3730a3">&nbsp;{escape(n)}&nbsp;</font>'
                                for n in names[:10])
    more = f'&nbsp;&nbsp;and {len(names) - 10} more' if len(names) > 10 else ""
    return Paragraph(f'<b>Documents in this chat</b>&nbsp;&nbsp;&nbsp;{chips}{more}', _styles()["documents"])


def _date(timestamp: str):
    try:
        return datetime.fromisoformat(timestamp).date()
    except (TypeError, ValueError):
        return None


def _day(timestamp: str) -> str:
    try:
        return datetime.fromisoformat(timestamp).strftime("%d %b %Y")
    except (TypeError, ValueError):
        return ""


def _numbered_canvas(footer: str, running: str | None = None):
    """A canvas class that writes "Page N of M" once the total is known — and, given
    `running`, a small running title at the top of every page after the first."""
    regular, bold = _fonts()

    class NumberedCanvas(rl_canvas.Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_pages = []

        def showPage(self):
            self._saved_pages.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total = len(self._saved_pages)
            for state in self._saved_pages:
                self.__dict__.update(state)
                if running and self._pageNumber > 1:
                    self.setFillColor(BRAND)
                    self.rect(MARGIN, A4[1] - 11 * mm, 3, 4.2 * mm, stroke=0, fill=1)
                    self.setFont(bold, 8.5)
                    self.setFillColor(INK)
                    self.drawString(MARGIN + 7, A4[1] - 10 * mm, APP_NAME)
                    self.setFont(regular, 8.5)
                    self.setFillColor(MUTED)
                    self.drawRightString(A4[0] - MARGIN, A4[1] - 10 * mm, running[:90])
                    self.setStrokeColor(RULE)
                    self.line(MARGIN, A4[1] - 12.5 * mm, A4[0] - MARGIN, A4[1] - 12.5 * mm)
                self.setFont(regular, 8)
                self.setFillColor(MUTED)
                self.setStrokeColor(RULE)
                self.line(MARGIN, 12 * mm, A4[0] - MARGIN, 12 * mm)
                self.drawString(MARGIN, 7.6 * mm, footer)
                number = f"Page {self._pageNumber} of {total}"        # in a small indigo pill
                width = pdfmetrics.stringWidth(number, bold, 7.5) + 14
                self.setFillColor(USER_BG)
                self.roundRect(A4[0] - MARGIN - width, 6.2 * mm, width, 4.6 * mm, 2.3 * mm, stroke=0, fill=1)
                self.setFont(bold, 7.5)
                self.setFillColor(BRAND_DARK)
                self.drawCentredString(A4[0] - MARGIN - width / 2, 7.65 * mm, number)
                super().showPage()
            super().save()

    return NumberedCanvas


def build(user_id: str, messages: list[dict], username: str | None = None,
          subtitle: str = "Chat history") -> io.BytesIO:
    """The PDF, ready to send. `user_id` names the document's owner in its metadata;
    the history itself is `messages` (chat_history.store.load / readable); `subtitle`
    is the header's second line ("Chat about invoice.pdf" for one document's chat)."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN, bottomMargin=18 * mm,
                            title=f"{APP_NAME} — {subtitle}", author=username or user_id,
                            subject="Chat with My Documents")
    styles = _styles()
    story = [_header(username, len(messages), subtitle), Spacer(1, 10)]
    summary = _summary(messages)
    if summary is not None:
        story += [summary, Spacer(1, 8)]
    documents = _documents(messages)
    if documents is not None:
        story += [documents, Spacer(1, 4)]
    if not messages:
        story.append(Paragraph("No messages yet.", styles["empty"]))
    else:
        story += [Spacer(1, 8), Paragraph("Conversation", styles["section"]), Spacer(1, 6)]

    # A question and its answer go in together (KeepTogether), with the day divider before
    # them when the day changes: on the same page whenever they fit on one — never a
    # question (or a divider) at the foot of a page and its answer overleaf.
    day, group = None, []

    def flush(*then):
        nonlocal group
        if group:
            story.append(KeepTogether(group))
            story.append(Spacer(1, 14))
        group = []
        story.extend(then)

    for message in messages:
        if message.get("role") == "user" or message.get("kind") == "switch":
            flush()
            today = _day(message.get("timestamp", ""))
            if today and today != day:
                day = today
                group = [Spacer(1, 2), _day_divider(datetime.fromisoformat(message["timestamp"])
                                                    .strftime("%A, %d %B %Y")), Spacer(1, 10)]
        if message.get("kind") == "switch":
            group.append(_pill(message))
            flush()
        elif message.get("role") == "user":
            group.append(_question(message))
        else:
            group += [Spacer(1, 6), _answer(message)] if group else [_answer(message)]
            flush()
    flush()
    footer = f"{APP_NAME} · {username}" if username else APP_NAME
    doc.build(story, canvasmaker=_numbered_canvas(footer, running=subtitle))
    buffer.seek(0)
    return buffer
