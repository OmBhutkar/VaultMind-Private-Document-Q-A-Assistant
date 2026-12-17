"""
Turns raw OCR page text into clean, structured, chunkable text.

ocr/processor.py renders each page with its 2-D layout preserved: columns are
separated by runs of spaces. That's faithful, but awkward for retrieval and
for an LLM ("Registration Number           MH 12 QR 4488", table rows with
their column headers several lines above). This module:

  1. removes repeated stock-photo watermarks ("Adobe Stock" ...),
  2. rewrites each line into an explicit structure:
       two columns           ->  "Registration Number: MH 12 QR 4488"
       label/value pairs     ->  "NAME: John Smith; AGE: 34"
       table row + header    ->  "Roadside assistance — Included: Yes; Limit: Unlimited within 100 km"
     (a table header carries across a page break when the rows continue),
  3. extracts those fields as structured data (stored with the document),
  4. chunks by whole lines, so a field is never split from its value.

Nothing here is specific to any one document type.
"""

from __future__ import annotations

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

_CELL_SPLIT = re.compile(r"\s{2,}")
_ROW_SEP = " — "
_NUMBERED_HEADERS = {"#", "no", "no.", "sr", "sr.", "s.no", "s.no.", "sl", "sl.", "sno"}

# "IDV (Insured Declared Value) Rs. 6,45,000" — a label followed by a
# number/amount with only one space between them (the layout renderer
# collapses the gap when columns are close).
_LABEL_THEN_NUMBER = re.compile(
    r"^(?P<label>[A-Za-z][A-Za-z ()/&.'\-]{1,60}?)\s+"
    r"(?P<value>(?:Rs\.?|INR|USD|EUR|\$|€|₹)?\s?\d.*)$")
_TRAILING_FUNCTION_WORDS = {"at", "on", "in", "of", "for", "to", "the", "a", "an",
                            "by", "with", "from", "and", "or", "is", "are", "was"}


# --------------------------------------------------------------------------- #
# Watermarks
# --------------------------------------------------------------------------- #

_FRAGMENT_PROXIMITY_LINES = 2


def _watermark_words(text: str) -> set[str]:
    """
    Words of a stock-photo style watermark: a two-word phrase repeated many
    times on the page AND also showing up nearby as truncated fragments
    ("dobe", "Stoc") — the fragmenting is what separates a watermark from
    legitimately repeated text such as transaction descriptions on a bank
    statement. "Nearby" (within a couple of lines of an actual occurrence)
    matters: a repeated real phrase ("TRANSFER TO SAVINGS ACCOUNT" on every
    row of a statement) can coincidentally share a substring with unrelated
    words elsewhere on the page ("Trans ID", "Saving Bank Account" in a
    header far above the transaction rows) — those don't make it a
    watermark, since they aren't part of the same repeating overlay.
    """
    lines = text.splitlines()
    line_words = [re.findall(r"[A-Za-z]{3,}", line) for line in lines]
    lowered_lines = [[w.lower() for w in words] for words in line_words]

    bigram_lines: dict[tuple[str, str], list[int]] = {}
    for i, lowered in enumerate(lowered_lines):
        for a, b in zip(lowered, lowered[1:]):
            if a != b:
                bigram_lines.setdefault((a, b), []).append(i)

    marks: set[str] = set()
    for (a, b), line_nos in bigram_lines.items():
        if len(line_nos) < 4:
            continue
        pair = {a, b}
        nearby = {i for n in line_nos
                 for i in range(n - _FRAGMENT_PROXIMITY_LINES, n + _FRAGMENT_PROXIMITY_LINES + 1)}
        fragments = sum(1 for i in nearby if 0 <= i < len(lowered_lines)
                        for w in lowered_lines[i]
                        if w not in pair and any(w in m and w != m for m in pair))
        if fragments >= 2:
            marks |= pair
    return marks


def _strip_watermarks(text: str) -> str:
    marks = _watermark_words(text)
    if not marks:
        return text

    def is_mark(token: str) -> bool:
        bare = re.sub(r"[^A-Za-z]", "", token).lower()
        return len(bare) >= 3 and any(bare == m or bare in m for m in marks)

    def is_scrap(token: str) -> bool:
        # Only a piece of a watermark word ("e", "St", "Ad") — never a real
        # short token like "NY", "QD" or "Dr." that happens to sit beside one.
        bare = re.sub(r"[^A-Za-z]", "", token).lower()
        return (0 < len(bare) <= 2 and not re.search(r"\d", token)
                and any(bare in m for m in marks))

    lines = []
    for line in text.splitlines():
        leading = re.match(r"\s*", line).group(0)
        tokens = line.split()
        gaps = [len(g) for g in re.findall(r"\s+", line.strip())]  # gaps[i] follows tokens[i]
        noise = [is_mark(t) for t in tokens]
        # Tiny scraps ("e", "St", "S") glued to a watermark are part of it.
        for i, token in enumerate(tokens):
            if not noise[i] and is_scrap(token) and (
                    (i > 0 and noise[i - 1]) or (i + 1 < len(tokens) and noise[i + 1])):
                noise[i] = True

        # Rebuild, keeping the widest original gap across each removed run,
        # so real column gaps survive but removal never invents new ones.
        out, pending_gap = "", 0
        for i, token in enumerate(tokens):
            gap_after = gaps[i] if i < len(gaps) else 0
            if noise[i]:
                pending_gap = max(pending_gap, gap_after)
                continue
            if out:
                out += " " * max(1, pending_gap)
            out += token
            pending_gap = gap_after

        # A line left with only scraps was watermark residue.
        if out and all(is_scrap(t) for t in out.split()):
            out = ""
        lines.append(leading + out if out else "")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Line structuring
# --------------------------------------------------------------------------- #

def _cells(line: str) -> list[str]:
    return [c.strip() for c in _CELL_SPLIT.split(line.strip()) if c.strip()]


def _looks_like_header(cells: list[str]) -> bool:
    return len(cells) >= 3 and all(len(c.split()) <= 3 and not re.search(r"\d", c)
                                   for c in cells)


# A candidate continuation row that's SHORTER than the header and whose own
# first cell ends in one of these common field-label words ("Policy
# Number", "Expiry Date") is much more likely an ordinary field that simply
# follows a table with no blank line in between, than a genuinely
# partially-populated table row — real table row descriptions ("Engine
# protection", "Own damage") don't end this way. A FULL-width row (as many
# cells as the header) is always treated as a row regardless, since there's
# no ambiguity to resolve there.
_FIELD_LABEL_SUFFIXES = {"number", "no", "date", "name", "id", "code", "holder",
                        "amount", "address", "email", "phone", "type"}


def _looks_like_standalone_field(cells: list[str], header: list[str]) -> bool:
    if len(cells) >= len(header) or not cells or not cells[0].split():
        return False
    last_word = cells[0].split()[-1].lower().rstrip(":")
    return last_word in _FIELD_LABEL_SUFFIXES


def _render_row(header: list[str], cells: list[str]) -> str:
    if header[0].lower() in _NUMBERED_HEADERS and len(cells) >= 2:
        row, pairs = cells[1], list(zip(header[2:], cells[2:]))
    else:
        row, pairs = cells[0], list(zip(header[1:], cells[1:]))
    pairs = [(h, v) for h, v in pairs if v]
    if not pairs:
        return row
    return row + _ROW_SEP + "; ".join(f"{h}: {v}" for h, v in pairs)


def _render_single(cell: str) -> str:
    if ":" in cell or len(cell) > 80:
        return cell
    match = _LABEL_THEN_NUMBER.match(cell)
    if not match:
        return cell
    label, value = match.group("label").strip(), match.group("value").strip()
    if (len(label.split()) > 5 or len(value.split()) > 6
            or label.split()[-1].lower() in _TRAILING_FUNCTION_WORDS):
        return cell
    return f"{label}: {value}"


def _render_cells(cells: list[str]) -> str:
    if len(cells) == 1:
        return _render_single(cells[0])
    if len(cells) == 2:
        label, value = cells
        return f"{label.rstrip(':')}: {value}"
    # "NAME  John Smith  AGE  34" -> alternating label/value pairs.
    if len(cells) % 2 == 0 and all(
            len(c.split()) <= 3 and not re.search(r"\d", c) for c in cells[0::2]):
        return "; ".join(f"{a.rstrip(':')}: {b}" for a, b in zip(cells[0::2], cells[1::2]))
    return " | ".join(cells)


def clean_pages(pages: list[dict]) -> list[dict]:
    """
    Adds "clean_text" to each page dict (the raw "text" is left untouched
    for display). A table header detected on one page keeps applying to
    matching rows at the top of the next page.
    """
    header: list[str] | None = None
    for page in pages:
        text = _strip_watermarks(page.get("text") or "")
        out: list[str] = []
        lines = text.splitlines()
        seen_content = False
        for index, line in enumerate(lines):
            if not line.strip():
                # A gap inside a page ends the table; leading blank lines
                # don't, so a table can continue from the previous page.
                if seen_content:
                    header = None
                out.append("")
                continue
            seen_content = True
            cells = _cells(line)

            # Rows under an active header are data even when they happen to
            # look header-like themselves ("Own damage | Yes | Up to IDV") —
            # but an ordinary field that just follows the table with no
            # blank line ("Policy Number   MSI/1234/5678") ends the table
            # instead of being force-fit into it (_looks_like_standalone_field).
            if (header and 2 <= len(cells) <= len(header)
                    and not _looks_like_standalone_field(cells, header)):
                out.append(_render_row(header, cells))
                continue

            if _looks_like_header(cells):
                # Walk indices rather than slicing lines[index + 1:]: a slice copies the
                # rest of the page for every header-looking line (quadratic on long pages).
                upcoming = next((_cells(lines[j]) for j in range(index + 1, len(lines))
                                 if lines[j].strip()), [])
                if len(upcoming) >= len(cells) - 1:
                    header = cells
                    out.append(" | ".join(cells))
                    continue

            header = None
            out.append(_render_cells(cells))

        cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
        page["clean_text"] = cleaned
    return pages


# --------------------------------------------------------------------------- #
# Structured fields
# --------------------------------------------------------------------------- #

# The layout renderer can wrap a two-word label so its first word ends the
# PREVIOUS line's value ("... Insurance Ltd. Policy" / "Number: MSI/...").
_CONTINUATION_WORDS = {"number", "no", "code", "date", "id", "name", "amount"}


def parse_fields(text: str) -> list[dict]:
    """
    Every field in cleaned text, as
        {"label", "value", "row", "header"}
    "row"/"header" are set for table cells ("Roadside assistance", "Limit").
    """
    fields: list[dict] = []
    for line_no, line in enumerate(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        if _ROW_SEP in line:
            row, _, rest = line.partition(_ROW_SEP)
            for pair in rest.split("; "):
                header, sep, value = pair.partition(": ")
                if sep and value.strip():
                    fields.append({"label": f"{row.strip()} {header.strip()}",
                                   "value": value.strip(), "row": row.strip(),
                                   "header": header.strip(), "line": line_no})
            continue
        for pair in line.split("; "):
            label, sep, value = pair.partition(": ")
            if sep and label.strip() and value.strip() and len(label) <= 60:
                fields.append({"label": label.strip(), "value": value.strip(),
                               "row": None, "header": None, "line": line_no})

    # Repair the wrapped-label artifact described above. Only ever applies
    # across a genuine LINE BREAK (that's the only way this OCR artifact
    # happens) — never between two fields split from the same line by "; ",
    # which are already unambiguous and must not be merged.
    for prev, cur in zip(fields, fields[1:]):
        words = prev["value"].split()
        if (cur["line"] == prev["line"] + 1
                and cur["row"] is None and prev["row"] is None
                and cur["label"].lower() in _CONTINUATION_WORDS and len(words) > 1
                and words[-1].isalpha() and words[-1][0].isupper()):
            cur["label"] = f"{words[-1]} {cur['label']}"
            prev["value"] = " ".join(words[:-1])

    for field in fields:
        field.pop("line", None)
    return fields


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #

def _long_line_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(chunk_size=config.RAG_CHUNK_SIZE,
                                          chunk_overlap=config.RAG_CHUNK_OVERLAP)


def _chunk_lines(lines: list[str]) -> list[str]:
    """
    Packs whole lines into chunks of up to RAG_CHUNK_SIZE characters,
    preferring to break at blank lines (section boundaries), carrying a
    few trailing lines forward as overlap otherwise. Only a single line
    longer than the chunk size (a prose paragraph) is ever cut mid-line.

    No chunk is ever longer than RAG_CHUNK_SIZE: `length` counts every line
    in `current` plus one newline each (blank lines included) — one more than
    the joined text, so the bound is safe by a character — and the carried
    overlap gives way to the incoming line. A chunk that overshoots risks the
    embedding model's token limit on dense OCR tables, where it would be
    silently truncated.
    """
    size, overlap = config.RAG_CHUNK_SIZE, config.RAG_CHUNK_OVERLAP
    chunks: list[str] = []
    current: list[str] = []
    length = 0

    def emit():
        text = "\n".join(current).strip()
        if text:
            chunks.append(re.sub(r"\n{3,}", "\n\n", text))

    for line in lines:
        if not line.strip():
            if length >= size * 0.5:
                emit()
                current, length = [], 0
            elif current and current[-1]:
                # One blank per run: emit() collapses longer runs to a single blank
                # line anyway, so this keeps `length` in step with what emit() produces.
                current.append("")
                length += 1
            continue

        if len(line) > size:
            emit()
            current, length = [], 0
            chunks.extend(_long_line_splitter().split_text(line))
            continue

        if current and length + len(line) + 1 > size:
            emit()
            tail, tail_len = [], 0
            for previous in reversed(current):
                if not previous.strip() or tail_len + len(previous) + 1 > overlap:
                    break
                tail.insert(0, previous)
                tail_len += len(previous) + 1
            # Overlap is context, the incoming line is content: carry only the
            # most recent lines that still leave room for it.
            while tail and tail_len + len(line) + 1 > size:
                tail_len -= len(tail.pop(0)) + 1
            current, length = tail, tail_len

        current.append(line)
        length += len(line) + 1

    emit()
    return chunks


def chunk_pages(pages: list[dict], document_id: str, filename: str, category: str) -> list[dict]:
    """
    Chunks each page's clean_text. Returns
        [{"chunk_id", "text", "embed_text", "page_number"}, ...]
    "embed_text" prefixes the chunk with its document's name/category/page,
    so e.g. "when does my insurance expire?" can match a chunk that only
    says "Expiry Date: 09-Feb-2027".
    """
    chunks: list[dict] = []
    counter = 0
    for page in pages:
        # clean_text is authoritative whenever cleaning ran — an empty one means the
        # page was nothing but noise (e.g. only stock-photo watermarks), and falling
        # back to the raw text would index exactly that noise. Only a page that was
        # never cleaned uses its raw text.
        text = (page["clean_text"] if "clean_text" in page else page.get("text")) or ""
        for piece in _chunk_lines(text.splitlines()):
            counter += 1
            page_number = page.get("page_number", 1)
            chunks.append({
                "chunk_id": f"{document_id}_{counter:03d}",
                "text": piece,
                "embed_text": f"Document: {filename} | Category: {category} | Page {page_number}\n{piece}",
                "page_number": page_number,
            })
    return chunks
