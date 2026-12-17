"""
How a finished chat answer is laid out — structure only, never content.

    format_answer(answer, question="") -> str

  * a list the model wrote ("- ", "* ", "• ", "1.", "1)") becomes
        numbered "1. 2. 3."  for steps, actions, reasons or an order: the question
                             asks how / why / which steps / in what order, the model
                             numbered it itself, or most items start with an action verb
        bullets  "• "        for facts and items otherwise
  * an enumeration written inside a sentence — "in this order: (1) most wins,
    (2) higher net run rate, (3) ..." — becomes the same numbered list;
  * "Label: a, b, c and d" — three or more short items after a colon — becomes a list;
  * a one-item "list" is just its line, and a short direct answer is left alone;
  * spacing: a blank line between a paragraph and a list, none inside a list.

Every word, name, date and number is kept exactly as it was — only list markers, line
breaks, indentation and the capital letter that starts an item can change. It runs after
the answer has been checked against the documents (modules/grounding) and translated
(modules/translation), so neither of them ever sees a different text.
"""

from __future__ import annotations

import re

BULLET = "•"

_LIST_LINE = re.compile(r"^(?P<indent>[ \t]*)(?P<marker>[-*•–]|\d{1,2}[.)])[ \t]+(?P<text>\S.*?)\s*$")
_NUMBERED_MARKER = re.compile(r"\d{1,2}[.)]")
# "| Date | Match |": a table row (modules/plan) — kept exactly as it is
_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")

# The question asks for steps, actions, reasons or an order -> number the list.
_ORDER_QUESTION = re.compile(
    r"\b(how (?:do|can|to|should|would)|steps?|process|procedure|instructions?|order|sequence|stages?|"
    r"phases?|reasons?|why|what (?:should|do|must) (?:i|we)|what to do|rank(?:ing)?|priority|"
    r"tie[- ]?break(?:er|ing)?|first|in turn|one by one)\b", re.IGNORECASE)
# ... or the sentence that introduces the list says so.
_ORDER_INTRO = re.compile(r"\b(steps?|order|sequence|stages?|phases?|reasons?|procedure|process|"
                          r"instructions?|as follows|do the following|follow these)\b", re.IGNORECASE)

# Items that start with one of these are actions -> numbered.
_ACTION_VERBS = frozenset("""
apply attach book bring call carry check choose claim click collect complete consider contact
download enter ensure fill follow get go inform inspect keep log make monitor notify open pay
print provide read register renew replace report request schedule select send sign submit take
update upload use verify visit
""".split())

_INLINE_NUMBER = re.compile(r"\((\d{1,2})\)\s*")
_SENTENCE_END = re.compile(r"[.!?](?:\s|$)")


def _capitalised(text: str) -> str:
    """The item's first letter in capitals when its first word is plain lower-case
    ("most wins" -> "Most wins"); never for "iPhone", "eKYC", numbers or other scripts."""
    first = text.split(" ", 1)[0]
    if first.isascii() and first.isalpha() and first.islower():
        return text[0].upper() + text[1:]
    return text


def _clean_item(text: str) -> str:
    text = text.strip().rstrip(",;").rstrip()
    return re.sub(r"\s+(?:and|or)$", "", text)


def _split_outside_brackets(text: str, separator: re.Pattern) -> list[str]:
    """`text` split at `separator`, never inside (...) — "(Hyundai Shield Plus,
    Policy No. HSP-2024-88213)" stays one piece."""
    pieces, depth, start = [], 0, 0
    i = 0
    while i < len(text):
        char = text[i]
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            match = separator.match(text, i)
            if match:
                pieces.append(text[start:i])
                start = i = match.end()
                continue
        i += 1
    pieces.append(text[start:])
    return pieces


# --------------------------------------------------------------------------- #
# lists written inside a sentence
# --------------------------------------------------------------------------- #

def _inline_enumeration(line: str) -> list[str] | None:
    """"... in this order: (1) a, (2) b, (3) c." -> [intro, "1. a", "2. b", "3. c."], or None.
    Only for (1), (2), (3) ... counting up from 1, at least two of them."""
    marks = list(_INLINE_NUMBER.finditer(line))
    if len(marks) < 2 or any(int(m.group(1)) != n for n, m in enumerate(marks, start=1)):
        return None
    intro = line[:marks[0].start()].rstrip()
    items = [_clean_item(line[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(line))])
             for i, m in enumerate(marks)]
    if not all(items):
        return None
    if items[-1].endswith(".") and not items[-1].endswith("..") and not any(i.endswith(".") for i in items[:-1]):
        items[-1] = items[-1][:-1]      # the sentence's full stop, not part of the last item
    lines = []
    if intro:
        lines.append(intro if intro.endswith(":") else intro.rstrip(",;") + ":")
    lines += [f"{n}. {_capitalised(item)}" for n, item in enumerate(items, start=1)]
    return lines


_LIST_SEPARATOR = re.compile(r",\s*(?:and\s+|or\s+)?|\s+and\s+(?=[^,]*$)")


def _colon_list(line: str) -> list[str] | None:
    """"Jobs carried out: oil change, air filter cleaning, wheel alignment and battery
    check." -> [intro, items...] when, after one colon, it is nothing but three or more
    short items; otherwise None (a sentence that only happens to have commas)."""
    intro, colon, rest = line.partition(": ")
    if not colon or not intro or len(intro) > 90 or intro.count(" ") > 12:
        return None
    rest = rest.strip()
    body = rest[:-1] if rest.endswith(".") else rest
    if _SENTENCE_END.search(body):              # a second sentence: not a plain list
        return None
    items = [_clean_item(piece) for piece in _split_outside_brackets(body, _LIST_SEPARATOR)]
    if len(items) < 3 or not all(items) or any(len(item) > 80 for item in items):
        return None
    return [intro + ":"] + [f"- {item}" for item in items]


# --------------------------------------------------------------------------- #
# the whole answer
# --------------------------------------------------------------------------- #

def _expanded(lines: list[str]) -> list[str]:
    """Lists written inside sentences, written out as list lines."""
    out = []
    for line in lines:
        if _LIST_LINE.match(line) or _TABLE_LINE.match(line):
            out.append(line)
            continue
        out.extend(_inline_enumeration(line) or _colon_list(line) or [line])
    return out


def _numbered(block: list[dict], question: str, intro: str) -> bool:
    top = [item for item in block if item["level"] == 0]
    if any(_NUMBERED_MARKER.fullmatch(item["marker"]) for item in top):
        return True
    if _ORDER_QUESTION.search(question or "") or _ORDER_INTRO.search(intro or ""):
        return True
    verbs = sum(1 for item in top if item["text"].split(" ", 1)[0].lower() in _ACTION_VERBS)
    return len(top) >= 2 and verbs * 3 >= len(top) * 2


def _levels(block: list[dict]) -> None:
    """Nesting depth from indentation, whatever widths the model used."""
    widths = sorted({item["indent"] for item in block})
    for item in block:
        item["level"] = min(widths.index(item["indent"]), 3)


def _render_block(block: list[dict], question: str, intro: str) -> list[str]:
    _levels(block)
    if len(block) == 1 and block[0]["level"] == 0:
        return [block[0]["text"]]                 # one item: just a line, no forced bullet
    numbered = _numbered(block, question, intro)
    lines, n = [], 0
    for item in block:
        text = _capitalised(item["text"])
        if item["level"] == 0 and numbered:
            n += 1
            lines.append(f"{n}. {text}")
        else:
            lines.append(f"{'  ' * item['level']}{BULLET} {text}")
    return lines


_TABLE_RULE = re.compile(r"^\s*\|?[\s:|-]*-{2,}[\s:|-]*\|?\s*$")


def _table_cells(line: str) -> tuple[str, ...]:
    return tuple(" ".join(cell.split()).casefold() for cell in line.strip().strip("|").split("|"))


def _tidy_tables(lines: list[str]) -> list[str]:
    """A table row repeated word for word is kept once — a small model asked for a table
    sometimes writes the same rows over and over. Nothing else in a table changes."""
    out: list[str] = []
    seen: set[tuple[str, ...]] = set()
    for line in lines:
        if not _TABLE_LINE.match(line):
            seen = set()                          # a new table starts after any other line
            out.append(line)
            continue
        if _TABLE_RULE.match(line):
            out.append(line)
            continue
        cells = _table_cells(line)
        if cells in seen:
            continue
        seen.add(cells)
        out.append(line)
    return out


def format_answer(answer: str, question: str = "", expand: bool = True) -> str:
    """The answer laid out for reading (see the module docstring); the same words.
    expand=False: lists written inside sentences stay as written — a plan
    (modules/plan) is laid out already, and "Unit 2: Acids, Bases and Salts" is a
    topic, not a list."""
    if not answer or not answer.strip():
        return answer
    lines = _tidy_tables([line.rstrip() for line in answer.replace("\r\n", "\n").split("\n")])
    if expand:
        lines = _expanded(lines)

    out: list[str] = []
    block: list[dict] = []
    previous_text = ""          # the paragraph a list follows: it may say "steps" / "in this order"

    def close_block():
        nonlocal block
        if not block:
            return
        if len(out) >= 2 and not out[-1] and out[-2].endswith(":"):
            out.pop()                             # "... as follows:" sits right above its list
        if out and out[-1] and not out[-1].endswith(":"):
            out.append("")                        # a paragraph, then a blank line, then the list
        out.extend(_render_block(block, question, previous_text))
        block = []

    for line in lines:
        match = _LIST_LINE.match(line)
        if match:
            block.append({"indent": len(match.group("indent").expandtabs(4)),
                          "marker": match.group("marker"), "text": match.group("text")})
            continue
        if not line.strip():
            close_block()
            if out and out[-1]:
                out.append("")
            continue
        if block:
            close_block()
            out.append("")                        # the list, then a blank line, then text
        out.append(line.strip() if not line.startswith(" ") else line.rstrip())
        previous_text = line
    close_block()

    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
