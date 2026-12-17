"""
Plans made from the user's own documents — asked for in plain chat, no button:
"create a plan from this document", "make a date-wise plan", "make a timetable",
"organize this information", "create an action plan" (query_processing.wants_plan).

    make_plan(question, chunks, llm, clean, choose=..., linked_chunks=...) -> PlanResult

1. Which documents. In a document's own chat: that document (and what the user added
   to it with "Add info"). In the main chat: the document the question points at —
   by its words ("the cricket tournament", "my prescription") or by the kind of plan
   asked for ("medicine schedule") — or, when that isn't clear, the user is asked
   which one, with a button per document. "...from all my documents" uses them all.
2. What kind of plan. The user's own words first (checklist, itinerary, study plan,
   medicine schedule ...), then what the document is: a prescription becomes a
   medicine schedule, a tournament a date-wise match plan, an insurance policy a
   renewal/action plan, a travel booking a day-wise itinerary, study material a study
   plan, anything with dates a date-wise schedule, anything else numbered steps. The
   local model is told exactly which layout to write (a small model follows "a table
   with these columns" far better than "choose the best format").
3. A medicine schedule, match plan or study plan whose document already lays its rows
   out cleanly (one medicine / fixture / unit per line) is read straight off those
   rows: exact, and there in a second, where the 1.5B model takes a minute or more,
   mixes columns up and pads a study plan with general study tips.
4. Anything else is written by the local LLM from the document's text in page order,
   then checked line by line (the summary's rule, made stricter for plans):
     * a date the model reformatted is put back in the document's own spelling, a
       time likewise; a weekday the document never states is removed (a small model
       can't work weekdays out reliably);
     * a line with a number, date or time that isn't in the document is dropped — or,
       for a list line, just that date or time is ("Session 1 ... (01-Jan-2027)");
     * a line naming something the document doesn't (an invented medicine, team or
       place — a word that is neither in the document nor ordinary English) is dropped;
     * an empty table cell, "-" or "N/A" becomes "Not specified in the document.";
     * dated table rows are put in date order; an action plan is laid out as numbered
       steps, then "Keep ready:";
     * a dated line of the document the plan left out is listed under "Also in the
       document:", word for word — no deadline goes missing.
5. No local LLM, or nothing survived the checks: the plan is built from the document's
   own lines instead (dated lines in date order, medicine lines split into their dose,
   timing, food and duration, match lines, topics) — nothing is generated, so nothing
   can be invented.

Tables are written as "| a | b |" lines; the chat shows them as real tables
(static/js/chat.js).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import config
from alerts import date_parser
from modules import grounding, retrieval
from modules import query_processing as qp
from modules import text_processing as tp
from modules.extractive import NOT_FOUND_MESSAGE
from modules.llm import LLMError

logger = logging.getLogger(__name__)

NOT_SPECIFIED = "Not specified in the document."

# The same on every plan, so the model's state after it is reused (modules/llm
# static_prompt); what differs per plan goes in the user turn.
PLAN_SYSTEM_PROMPT = """You turn the user's own document into a clear, structured plan using ONLY the DOCUMENT CONTEXT given.

- Use only facts written in the context. Never invent or guess dates, times, names, teams, medicines, doses, amounts, places or anything else.
- Copy dates, times, names, numbers and amounts exactly as written. Never reformat a date and never add a weekday.
- When a detail the plan needs is not in the context, write: Not specified in the document.
- Follow the FORMAT given. Put dated or timed items in date and time order.
- Include every relevant item from the context, and nothing that isn't part of the plan.
- Plain text only, no ** or #. A table is written with | between columns, one row per line, header row first.
- Write only the plan: no introduction and no closing remarks."""

PLAN_USER_PROMPT = "REQUEST:\n{question}\n\nFORMAT:\n{format}\n\nDOCUMENT CONTEXT:\n{context}\n\nPLAN:"


@dataclass(frozen=True)
class Kind:
    key: str
    title: str
    format: str


KINDS = {k.key: k for k in (
    Kind("medicine", "Medicine schedule",
         "A medicine schedule. A table with the columns | Medicine | Dose | When to take | Food | Duration |, "
         "one row per medicine. 'When to take' copies the timing as written (for example 1-0-1, twice daily, "
         "at bedtime). Then the heading 'Other instructions:' with a '- ' line for each other instruction "
         "(tests, diet, next visit), if there are any."),
    Kind("matches", "Match schedule (date-wise)",
         "A date-wise match schedule. A table with the columns | Date | Time | Match | Venue |, one row per "
         "match, earliest first. 'Match' names both teams exactly as written."),
    Kind("itinerary", "Day-wise itinerary",
         "A day-wise itinerary. For each day a heading line 'Day 1 - <date as written>:', then '- ' lines for "
         "that day's travel, stay and activities with their times, in order."),
    Kind("study", "Study plan",
         "A study plan. Numbered sessions 'Session 1: <topic>' in the order the topics appear, each followed "
         "by '- ' lines saying what to study or practise, taken from the context. Give a session a date only "
         "if the context gives that date; then list the context's own dates (exams, submissions) under "
         "'Important dates:'."),
    Kind("action", "Action plan",
         "An action plan. Numbered steps '1. ', '2. ' in the order they must be done, each starting with its "
         "date or deadline from the context (for example '1. Before 09-Feb-2027: Renew the policy'). Then a "
         "line 'Keep ready:' (not numbered) and a '- ' line for each number, contact or amount from the context "
         "that the steps need."),
    Kind("timetable", "Timetable",
         "A timetable. A table with the columns | Date | Time | Activity | Details |, one row per item, "
         "earliest first."),
    Kind("dated", "Date-wise plan",
         "A date-wise schedule. A table with the columns | Date | What | Details |, one row per dated item, "
         "earliest first."),
    Kind("checklist", "Checklist",
         "A checklist: one '- [ ] ' line per task or item, under short headings when that helps."),
    Kind("steps", "Plan",
         "Numbered steps '1. ', '2. ' in a sensible order, each short, with any date or deadline from the "
         "context."),
)}

# -- what kind of plan --------------------------------------------------------

_ASKED_KIND = [   # the user's own words, strongest first
    ("checklist", re.compile(r"\b(?:check[\s-]?list|to[\s-]?do)\b", re.I)),
    ("medicine", re.compile(r"\b(?:medicines?|medications?|dose|dosage|tablets?|pills?|drugs?|prescriptions?)\b", re.I)),
    ("matches", re.compile(r"\b(?:match(?:es)?|fixtures?|games?|tournaments?|league)\b", re.I)),
    ("itinerary", re.compile(r"\b(?:it[ie]n[ae]r[ae]r?y|itenary|trip|travel|tour|journey|holiday|vacation)\b", re.I)),
    ("study", re.compile(r"\b(?:study|studies|revision|revise|exams?|syllabus|learning|preparation)\b", re.I)),
]
_ASKED_FORMAT = [
    ("action", re.compile(r"\b(?:action\s+(?:plan|items?)|plan\s+of\s+action|what\s+(?:should|do|must)\s+i\s+do|"
                          r"what\s+to\s+do|renewals?|renew)\b", re.I)),
    ("timetable", re.compile(r"\btime[\s-]?tab(?:le|el)s?\b", re.I)),
    ("dated", re.compile(r"\b(?:date|day|week|month)[\s-]*wise\b|chronolog|\bby\s+date\b|\btimeline\b|"
                         r"\bin\s+date\s+order\b|\bs(?:c|ch|h)edule?s?\b", re.I)),
]

_MEDICINE_LINE = re.compile(
    r"\b(?:tab|tabs|tablet|tablets|cap|caps|capsule|capsules|syp|syrup|inj|injection|drops?|oint|ointment|"
    r"cream|gel|inhaler|sachet|suspension)\b\.?|\b\d+(?:\.\d+)?\s?(?:mg|ml|mcg|iu)\b|"
    r"\b[01½]\s*-\s*[01½]\s*-\s*[01½]\b|\b(?:od|bd|bid|tds|tid|qid|hs|sos)\b|"
    r"\b(?:once|twice|thrice)\s+(?:a\s+)?(?:day|daily)\b|\b(?:before|after)\s+(?:food|meals?|breakfast|lunch|dinner)\b",
    re.I)
_SIGNALS = {
    "medicine": (_MEDICINE_LINE, re.compile(r"\b(?:rx|prescription|prescribed|dosage|diagnosis)\b", re.I)),
    "matches": (re.compile(r"\s(?:vs\.?|v/s|versus)\s", re.I),
                re.compile(r"\b(?:match(?:es)?|fixtures?|tournament|league|innings|overs|semi[\s-]?finals?|"
                           r"finals?|toss|stadium|team)\b", re.I)),
    "itinerary": (re.compile(r"\b(?:flight|pnr|boarding|departure|arrival|depart|arrive|hotel|check[\s-]?in|"
                             r"check[\s-]?out|itinerary|sightseeing|airport|terminal|resort|train|coach)\b", re.I),),
    "study": (re.compile(r"\b(?:chapter|unit|topic|lesson|module|syllabus|exam|examination|semester|"
                         r"assignment|lecture|course|subject|revision|practice)\b", re.I),),
    "action": (re.compile(r"\b(?:policy|premium|renewal|renew|expiry|expires|expiration|due\s+date|insured|"
                          r"insurer|nominee|claim|emi|loan|warranty|deadline|valid\s+(?:till|until|upto))\b", re.I),),
}
_CATEGORY_KIND = {"medical": "medicine", "education": "study", "insurance": "action", "bank": "action",
                  "warranty": "action", "property": "action", "travel": "itinerary"}
_MIN_SIGNAL = 3


def _document_kind(chunks: list[dict]) -> str | None:
    """What the document itself is, by how often its kind's words occur (None: unclear)."""
    text = "\n".join(c["text"] for c in chunks)
    scores = {kind: sum(len(p.findall(text)) for p in patterns) for kind, patterns in _SIGNALS.items()}
    for chunk in chunks[:1]:
        kind = _CATEGORY_KIND.get((chunk.get("category") or "").strip().lower())
        if kind:
            scores[kind] += 2
    best = max(scores, key=scores.get)
    return best if scores[best] >= _MIN_SIGNAL and list(scores.values()).count(scores[best]) == 1 else None


def _asked_kind(question: str) -> str | None:
    return next((key for key, pattern in _ASKED_KIND if pattern.search(question)), None)


# kinds that say what the document must be about (a checklist can be made of anything)
_DOMAIN_KINDS = {"medicine", "matches", "itinerary", "study"}


def choose_kind(question: str, chunks: list[dict]) -> Kind:
    asked = _asked_kind(question)
    if asked:
        return KINDS[asked]
    found = _document_kind(chunks)
    fmt = next((key for key, pattern in _ASKED_FORMAT if pattern.search(question)), None)
    if fmt == "timetable" and found not in ("medicine", "matches"):   # those two are tables already
        return KINDS["timetable"]
    if found:
        return KINDS[found]
    if fmt:
        return KINDS[fmt]
    return KINDS["dated" if len(_dated_lines(_lines(chunks))) >= 2 else "steps"]


# -- which documents ------------------------------------------------------------

_ALL_DOCUMENTS = re.compile(r"\b(?:all|every|each)\s+(?:of\s+)?(?:my\s+|the\s+)?(?:documents?|docs?|files?|uploads)\b|"
                            r"\beverything\b|\bacross\s+(?:my\s+|the\s+)?(?:documents?|files?)\b", re.I)
# words that say what to make, not what it is about
_PLAN_WORDS = {qp.stem(w) for w in """
plan plans planner schedule schedules timetable itinerary agenda roadmap routine timeline checklist todo list
create make prepare generate build draft design write organize organise arrange structure format convert turn
transform give show get need want suggest provide date dates wise day days week weeks month months daily weekly
monthly action actions item items step steps information info details detail data document documents doc docs
file files table tabular order chronological chronologically sort sequence please everything into from using
based help put together simple clear proper detailed full complete new
""".split()}

_REFERENCE = re.compile(r"\s+(?:from|of|for|using|based\s+on|in|with)\s+(?:this|that|the|my|these|those|all|it)?\s*"
                        r"(?:documents?|docs?|files?|pdfs?|information|info|uploads?)?\s*[?.!]*\s*$", re.I)


@dataclass
class PlanResult:
    answer: str
    chunks: list[dict]
    method: str
    clarify: list[str] = field(default_factory=list)


def _groups(chunks: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for chunk in chunks:
        groups.setdefault(chunk["document_id"], []).append(chunk)
    return groups


def _topic_score(question: str, chunks: list[dict]) -> int:
    topic = {t for t in qp.content_terms(question) if t not in _PLAN_WORDS and not t.isdigit()}
    if not topic:
        return 0
    first = chunks[0]
    words = grounding._terms(f"{first['filename']} {first.get('category', '')} " + " ".join(c["text"] for c in chunks))
    return len(topic & words)


def _choose_documents(question: str, groups: dict[str, list[dict]]) -> tuple[list[str], list[str]]:
    """(chosen document ids, []) or ([], the documents to ask about) — or ([], []):
    nothing here is what was asked for ("a medicine schedule", and no prescription)."""
    ids = list(groups)
    if _ALL_DOCUMENTS.search(question) and len(ids) > 1:
        return [i for i in ids if _dated_lines(_lines(groups[i]))] or ids, []
    asked = _asked_kind(question)
    scores = {}
    for i in ids:
        score = _topic_score(question, groups[i]) * 2
        if asked and _document_kind(groups[i]) == asked:
            score += 3
        scores[i] = score
    best = max(scores.values(), default=0)
    if asked in _DOMAIN_KINDS and best == 0:
        return [], []
    if len(ids) <= 1:
        return ids, []
    if best > 0:
        top = [i for i in ids if scores[i] == best]
        if len(top) <= 2:
            return top, []
        return [], top
    # nothing points at one: ask, the documents with the most to plan first (not the
    # user's own "Add info" notes — they come along with the document they're about)
    documents = [i for i in ids if (groups[i][0].get("category") or "").lower() != "notes"] or ids
    if len(documents) == 1:
        return documents, []
    return [], sorted(documents, key=lambda i: -_plannable(groups[i]))


def _options(question: str, names: list[str]) -> list[str]:
    base = _REFERENCE.sub("", question.strip()).rstrip(" ?.!") or "Make a plan"
    base = base[0].upper() + base[1:]
    return [f"{base} from {name}" for name in names]


# -- the document's lines ---------------------------------------------------------

_TIME = re.compile(r"(?<![\d:.])(\d{1,2})(?:[:.](\d{2}))?\s*([ap])\.?\s?m\b|(?<![\d:.])(\d{1,2}):(\d{2})(?!\d)", re.I)


def _in_page_order(chunks: list[dict]) -> list[dict]:
    return sorted(chunks, key=lambda c: (c.get("page_number", 0), c.get("chunk_id", 0)))


def _flat(text: str) -> str:
    return " ".join(text.split())


def _lines(chunks: list[dict]) -> list[str]:
    """Every distinct line, in reading order, with its own spacing (a table's columns).
    Chunks overlap, so a line can repeat, or come back as a piece of itself."""
    seen, out = set(), []
    for chunk in _in_page_order(chunks):
        for raw in chunk["text"].splitlines():
            line = raw.strip()
            key = _flat(line).casefold()
            if len(key) < 3 or key in seen:
                continue
            seen.add(key)
            out.append(line)
    # a piece of a line comes from the overlap of two neighbouring chunks, so it sits
    # near its whole line: only lines close by are compared (a long document stays fast)
    keys = [_flat(line).casefold() for line in out]
    return [line for i, (line, key) in enumerate(zip(out, keys))
            if not any(key != other and key in other for other in keys[max(0, i - 12):i + 13])]


def _dated_lines(lines: list[str]) -> list[tuple]:
    out = []
    for line in lines:
        found = date_parser.find_dates(line)
        if found:
            out.append((found[0], line))
    return out


def _plannable(chunks: list[dict]) -> int:
    text = "\n".join(c["text"] for c in chunks)
    return (len(date_parser.find_dates(text)) * 2 + len(_TIME.findall(text))
            + len(_MEDICINE_LINE.findall(text)) + len(_SIGNALS["matches"][0].findall(text)))


def _context_chunks(groups: dict[str, list[dict]], ids: list[str], extra: list[dict]) -> list[dict]:
    """The chosen documents' chunks in page order, the most plannable kept when a
    document is longer than the budget."""
    per_document = max(1, config.MAX_SUMMARY_CHUNKS_PER_DOCUMENT)
    budget = config.LLM_PLAN_CONTEXT_CHARS
    chosen: list[dict] = []
    for document_id in ids:
        chunks = _in_page_order(groups[document_id])
        if len(chunks) > per_document:
            keep = sorted(chunks, key=lambda c: -_plannable([c]))[:per_document]
            chunks = [c for c in chunks if c in keep]
        chosen.extend(chunks)
    chosen.extend(_in_page_order(extra))
    shown, size = [], 0
    for chunk in chosen:
        if shown and size + len(chunk["text"]) > budget:
            continue
        shown.append(chunk)
        size += len(chunk["text"])
    return shown


# -- checking what the model wrote ------------------------------------------------

_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_CHECKBOX = re.compile(r"^(\s*)(?:[-*•]\s*)?\[\s?[xX ]?\s?\]\s*")
_PLACEHOLDER = {"", "-", "--", "—", "–", "n/a", "na", "none", "nil", "null", "not mentioned", "not specified",
                "not given", "not available", "not provided", "unknown", "not stated", "not in the document",
                "not specified in the document", "not mentioned in the document", "?", "..."}
_SERIAL_HEADER = {"#", "no", "no.", "s.no", "s.no.", "s. no.", "sr", "sr.", "sr. no.", "sr.no.", "sl", "sl.no",
                  "sl. no.", "serial", "s no", "sno"}
# the model's own title or preamble (the answer gets its own title, with the filename)
_INTRO = re.compile(r"^(?:here\s+is|here's|below\s+is|sure|okay|ok|certainly|of\s+course)\b|"
                    r"^(?:[A-Za-z'\-]+\s+){0,5}(?:plan|schedule|timetable|itinerary|checklist)"
                    r"(?:\s+(?:for|of|from)\s+[\w .'\-]{0,40})?\s*:?\s*$", re.I)
_OUTRO = re.compile(r"^(?:i\s+hope|hope\s+this|let\s+me\s+know|feel\s+free|this\s+plan\s+(?:is|was|has|will)|"
                    r"please\s+(?:note\s+that\s+)?(?:consult|verify|check\s+with))", re.I)
_LABEL_NUMBER = re.compile(r"\b(?:day|week|session|step|phase|part|stage|month|round)\s+\d{1,2}\b", re.I)
_LIST_NUMBER = re.compile(r"^\s*(?:[-*•]\s+)?\d{1,2}[.)]\s+")
_WEEKDAY = re.compile(r"(?i:\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b)|"
                      r"\b(?:Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun)\b\.?")
_MONTH = "|".join(sorted(date_parser._MONTHS, key=len, reverse=True))
_DAY_MONTH = re.compile(rf"(?<![\w/.\-])(\d{{1,2}})(?:st|nd|rd|th)?[\s\-/.]*({_MONTH})\b\.?(?![\s,\-/.]*\d)", re.I)
_MONTH_DAY = re.compile(rf"(?<![\w/.\-])({_MONTH})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?![\s,\-/.]*\d)", re.I)

# Words a plan may use that its document needn't contain.
_PLAN_VOCABULARY = {qp.stem(w) for w in """
morning afternoon evening night bedtime daily day days week weeks month months before after food meal meals
breakfast lunch dinner empty stomach take taking dose doses dosage medicine medicines schedule plan timetable
itinerary checklist session sessions step steps phase deadline date dates time times venue match matches
details activity activities renew renewal pay payment review revise revision study practice practise read
prepare pack travel check keep ready specified other instructions instruction notes note task tasks item items
duration once twice thrice hours hour minutes start end due upcoming next first last then later remaining
within each every continue complete visit call contact submit carry bring book confirm arrange ensure remember
collect update apply sign follow monitor what when where team teams verify
""".split()}


def _context_dates(context: str) -> dict:
    spelled = {}
    for match in date_parser.find_dates(context):
        spelled.setdefault(match.date, match.text)
    return spelled


def _canonical_time(match: re.Match) -> tuple[int, int] | None:
    if match.group(3):
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if not 1 <= hour <= 12 or minute > 59:
            return None
        return hour % 12 + (12 if match.group(3).lower() == "p" else 0), minute
    hour, minute = int(match.group(4)), int(match.group(5))
    return (hour, minute) if hour < 24 and minute < 60 else None


def _context_times(context: str) -> dict:
    spelled = {}
    for match in _TIME.finditer(context):
        key = _canonical_time(match)
        if key:
            spelled.setdefault(key, match.group(0).strip())
    return spelled


def _repair(line: str, dates: dict, times: dict, context_lower: str) -> str:
    """The document's own spelling of each date and time the model rewrote, and no
    weekday the document doesn't state."""
    for match in reversed(date_parser.find_dates(line)):
        spelled = dates.get(match.date)
        if spelled and spelled != match.text:
            line = line[:match.start] + spelled + line[match.end:]
    for pattern, day_group, month_group in ((_DAY_MONTH, 1, 2), (_MONTH_DAY, 2, 1)):
        for match in reversed(list(pattern.finditer(line))):
            day, month = int(match.group(day_group)), date_parser._MONTHS[match.group(month_group).lower()]
            same = {d: s for d, s in dates.items() if d.day == day and d.month == month}
            if len(same) == 1:
                line = line[:match.start()] + next(iter(same.values())) + line[match.end():]
    for match in reversed(list(_TIME.finditer(line))):
        key = _canonical_time(match)
        spelled = times.get(key) if key else None
        if spelled and spelled != match.group(0):
            line = line[:match.start()] + spelled + line[match.end():]
    if _WEEKDAY.search(line):
        words = set(re.findall(r"[a-z]+", context_lower))
        line = _WEEKDAY.sub(lambda m: m.group(0) if m.group(0).lower().rstrip(".") in words else "", line)
        line = re.sub(r"\(\s*\)", "", line)
        line = re.sub(r"\s+,", ",", line)
        line = re.sub(r"(^|\|)\s*,\s*", r"\1 ", line)
        line = re.sub(r",\s*(?=\||$)", "", line)
        line = re.sub(r",\s*,", ",", line)
        line = re.sub(r"[ \t]{2,}", " ", line)
    return line


def _for_checking(line: str) -> str:
    """What carries facts: without list numbering, "Day 2"-style labels and the
    'Not specified' wording."""
    line = _LIST_NUMBER.sub("", line)
    line = _LABEL_NUMBER.sub(" ", line)
    return line.replace(NOT_SPECIFIED, " ")


_english: tuple[frozenset, bool] | None = None


def _english_words() -> tuple[frozenset, bool]:
    """(ordinary English words, whether the list is a full one). The chat model's own
    vocabulary has ordinary words whole ("departure", "receipts", "verify") and rare
    names in pieces ("Azithromycin", "Gahunje", an invented "Zorvexamide"), so a word
    outside it that the document doesn't have is most likely a name the model made
    up. Without it (no tokenizer loaded), only the embedding model's word list is known
    and only capitalised words are checked."""
    global _english
    if _english is None:
        from modules import fuzzy_query   # here: it loads the embedding tokenizer
        words, full = set(fuzzy_query._common()), False
        try:
            from transformers import AutoTokenizer

            from modules import llm
            tokenizer = AutoTokenizer.from_pretrained(llm.tokenizer_source(), local_files_only=True)
            words |= {t[1:].lower() for t in tokenizer.get_vocab()
                      if t.startswith("Ġ") and len(t) > 3 and t[1:].isascii() and t[1:].isalpha()}
            full = True
        except Exception:   # not a local Hugging Face model
            logger.info("Plan check: the chat model's word list isn't available; checking names only")
        _english = (frozenset(words), full)
    return _english


def _foreign_words(line: str, context_terms: set[str]) -> list[str]:
    """Words of `line` that are neither in the document nor ordinary English."""
    words, full = _english_words()
    if not words:
        return []
    out = []
    for word in re.findall(r"[A-Za-z]+", line):
        low = word.lower()
        if len(low) < 3 or low in qp.STOPWORDS or low in context_terms or qp.stem(low) in context_terms:
            continue
        if qp.stem(low) in _PLAN_VOCABULARY or low in words or (not full and not word[0].isupper()):
            continue
        out.append(low)
    return out


def _cells(line: str) -> list[str]:
    inner = line.strip()
    if inner.startswith("|"):
        inner = inner[1:]
    if inner.endswith("|"):
        inner = inner[:-1]
    return [cell.strip() for cell in inner.split("|")]


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _is_table_line(line: str) -> bool:
    return line.strip().startswith("|") and line.count("|") >= 2


def _cell_value(cell: str, context_lower: str) -> str:
    plain = cell.strip().strip("*").strip()
    if plain.lower().rstrip(".") in _PLACEHOLDER and not (plain and plain.lower() in context_lower and len(plain) > 3):
        return NOT_SPECIFIED
    return plain


def _row_date(cells: list[str]):
    for cell in cells:
        found = date_parser.find_dates(cell)
        if found:
            return found[0].date
    return None


def _tidy_table(rows: list[str], check) -> list[str]:
    header = _cells(rows[0])
    serial = [i for i, cell in enumerate(header) if cell.lower() in _SERIAL_HEADER]
    keep_columns = [i for i in range(len(header)) if i not in serial]
    width = len(header)
    out_rows, seen = [], set()
    for raw in rows[1:]:
        cells = _cells(raw)
        if len(cells) > width:
            cells = cells[:width - 1] + [" ".join(c for c in cells[width - 1:] if c)]
        cells += [""] * (width - len(cells))
        cells = [check.cell(c) for c in cells]
        cells = [cells[i] for i in keep_columns]
        if all(c == NOT_SPECIFIED for c in cells):
            continue
        row = _row(cells)
        key = row.casefold()
        if key in seen or not check.line(row):
            continue
        seen.add(key)
        out_rows.append((cells, row))
    if not out_rows:
        return []
    dated = [_row_date(cells) for cells, _ in out_rows]
    if len(out_rows) > 1 and all(dated):
        order = sorted(range(len(out_rows)), key=lambda i: dated[i])
        out_rows = [out_rows[i] for i in order]
    return [_row([header[i] for i in keep_columns])] + [row for _, row in out_rows]


# What comes right before a date that IS the line's point ("starts on", "due", "Date:"),
# not an aside like "(01-Jan-2027)".
_DATE_IS_THE_POINT = re.compile(r"(?:\b(?:on|by|before|after|from|until|till|due|deadline|starts?|begins?|ends?|"
                                r"expires?|dates?|scheduled|held|at)|:|-|–|—)\s*$", re.I)


class _Checker:
    """Everything a plan line is checked against: the document's text, words, dates
    and times."""

    def __init__(self, context: str):
        self.context = context
        self.lower = context.lower()
        self.terms = grounding._terms(context)
        self.dates = _context_dates(context)
        self.times = _context_times(context)
        # the words of each document line that has a date / a time, by that date / time
        self.date_lines: dict = {}
        self.time_lines: dict = {}
        for line in context.splitlines():
            words = grounding._terms(line)
            for match in date_parser.find_dates(line):
                self.date_lines.setdefault(match.date, []).append(words)
            for match in _TIME.finditer(line):
                if key := _canonical_time(match):
                    self.time_lines.setdefault(key, []).append(words)

    def _content(self, claim: str) -> set[str]:
        """The line's own words: not filler, not a plan's ordinary vocabulary."""
        words = set()
        for token in qp.tokenize(claim):
            if token.isalpha() and len(token) >= 3 and token not in qp.STOPWORDS and qp.stem(token) not in _PLAN_VOCABULARY:
                words.add(token)
        return words

    def _known(self, word: str, terms: set[str]) -> bool:
        return word in terms or qp.stem(word) in terms

    def _unanchored(self, claim: str) -> str | None:
        """Why the line isn't the document's: most of its own words aren't in it, or a
        date / time comes with words that never appear beside it in the document."""
        content = self._content(claim)
        if not content:
            return None
        known = {w for w in content if self._known(w, self.terms)}
        if len(known) * 2 < len(content):
            return f"words the document doesn't have ({', '.join(sorted(content - known))})"
        for match in date_parser.find_dates(claim):
            beside = self.date_lines.get(match.date, [])
            if beside and not any(self._known(w, words) for words in beside for w in content):
                return f"{match.text} next to things the document doesn't put on that date"
        for match in _TIME.finditer(claim):
            key = _canonical_time(match)
            beside = self.time_lines.get(key, []) if key else []
            if beside and not any(self._known(w, words) for words in beside for w in content):
                return f"{match.group(0)} next to things the document doesn't put at that time"
        return None

    def cell(self, cell: str) -> str:
        value = _cell_value(cell, self.lower)
        if value == NOT_SPECIFIED:
            return value
        value = _repair(value, self.dates, self.times, self.lower).strip(" ,")
        return value or NOT_SPECIFIED

    def _invented_times(self, claim: str) -> list[str]:
        return [m.group(0) for m in _TIME.finditer(claim) if (key := _canonical_time(m)) and key not in self.times]

    def line(self, line: str, quiet: bool = False) -> bool:
        claim = _for_checking(line)
        problem = None
        if grounding.has_unsupported_facts(claim, self.context) or self._invented_times(claim):
            problem = "a number, date or time that isn't in the document"
        elif foreign := _foreign_words(claim, self.terms):
            problem = f"{foreign}, which the document doesn't name"
        else:
            problem = self._unanchored(claim)
        if problem and not quiet:
            logger.warning("Dropped a plan line with %s: %r", problem, line)
        return problem is None

    def salvage(self, line: str) -> str | None:
        """A list line whose only problem is a date or time the document doesn't have
        ("Session 1: Unit 1 ... (01-Jan-2027)"): the line without it — or None."""
        out = line
        for match in reversed(date_parser.find_dates(out)):
            if match.date not in self.dates:
                if _DATE_IS_THE_POINT.search(out[:match.start]):
                    return None              # "Term starts on 01-Mar-2027": nothing true is left
                out = out[:match.start] + out[match.end:]
        for match in reversed(list(_TIME.finditer(out))):
            key = _canonical_time(match)
            if key and key not in self.times:
                if _DATE_IS_THE_POINT.search(out[:match.start()]):
                    return None
                out = out[:match.start()] + out[match.end():]
        if out == line:
            return None
        out = re.sub(r"\(\s*\)|\[\s*\]", "", out)
        out = re.sub(r"\b(?:on|by|before|after|from|until|till|at|due)\s*(?=[,.;:)\-–—]|$)", "", out, flags=re.I)
        out = re.sub(r"\s+([,.;:])", r"\1", out)
        out = re.sub(r"[ \t]{2,}", " ", out).rstrip(" ,;:-–—")
        if not re.search(r"[A-Za-z]{3}", _LIST_NUMBER.sub("", out)) or not self.line(out, quiet=True):
            return None
        logger.warning("Removed a date/time the document doesn't have from a plan line: %r", line)
        return out


def tidy(text: str, context: str) -> str:
    """The model's plan with every line checked against `context` (see the module
    docstring); "" when nothing of substance is left."""
    check = _Checker(context)
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and (not lines[0].strip() or _INTRO.search(lines[0].strip())):
        lines.pop(0)
    while lines and (not lines[-1].strip() or _OUTRO.search(lines[-1].strip())):
        lines.pop()

    out: list[str] = []
    table: list[str] = []
    seen: set[str] = set()

    def close_table():
        nonlocal table
        if table:
            tidied = _tidy_table(table, check)
            if tidied:
                if out and out[-1].strip():
                    out.append("")
                out.extend(tidied)
                out.append("")
            table = []

    for line in lines:
        if _SEPARATOR.match(line):
            continue
        if _is_table_line(line):
            table.append(line)
            continue
        close_table()
        if not line.strip():
            if out and out[-1].strip():
                out.append("")
            continue
        line = _CHECKBOX.sub(lambda m: f"{m.group(1)}- ☐ ", line)
        line = _repair(line, check.dates, check.times, check.lower)
        stripped = line.strip()
        if re.fullmatch(r"(?:[-*•]\s*)?(?:☐\s*)?", stripped):
            continue
        key = stripped.casefold()
        if key in seen:
            continue
        if not check.line(stripped):
            salvaged = check.salvage(line)
            if salvaged is None:
                continue
            line, stripped = salvaged, salvaged.strip()
        seen.add(key)
        out.append(line)
    close_table()

    # a heading with nothing under it
    cleaned: list[str] = []
    for i, line in enumerate(out):
        stripped = line.strip()
        if stripped.endswith(":") and not _is_table_line(stripped):
            following = next((l.strip() for l in out[i + 1:] if l.strip()), "")
            if not following or (following.endswith(":") and not re.search(r"\d", following)
                                 and not _is_table_line(following)):
                continue
        cleaned.append(line)
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned)).strip()
    substantive = [l for l in result.splitlines()
                   if l.strip() and not (l.strip().endswith(":") and not re.search(r"\d", l))]
    tables = [l for l in result.splitlines() if _is_table_line(l)]
    if not substantive or (tables and len(tables) == len(substantive) and len(tables) < 2):
        return ""
    return result


# -- built from the document's own lines (no model, or nothing survived) -----------

_DOSE = re.compile(r"\b\d+(?:\.\d+)?\s?(?:mg|ml|mcg|iu|g|units?)\b", re.I)
_WHEN = re.compile(r"\b[01½]\s*-\s*[01½]\s*-\s*[01½](?:\s*-\s*[01½])?\b|"
                   r"\b(?:once|twice|thrice|three\s+times|four\s+times)\s+(?:a\s+)?(?:day|daily)\b|"
                   r"\b(?:od|bd|bid|tds|tid|qid|hs|sos|stat)\b|"
                   r"\b(?:at\s+|in\s+the\s+)?(?:morning|afternoon|evening|night|bedtime)"
                   r"(?:\s+(?:and|&)\s+(?:morning|afternoon|evening|night|bedtime))*\b", re.I)
_FOOD = re.compile(r"\b(?:before|after|with)\s+(?:food|meals?|breakfast|lunch|dinner)\b|\bempty\s+stomach\b", re.I)
_DURATION = re.compile(r"\b(?:x\s*|for\s+)?\d+\s*(?:days?|weeks?|months?)\b|\bx\s*\d+\s*d\b", re.I)
_FORM = (r"(?:tab|tabs|tablet|cap|caps|capsule|syp|syrup|inj|injection|drops?|oint|ointment|cream|gel|inhaler|"
         r"sachet|suspension)")
_FORM_WORD = re.compile(rf"^(?:\d{{1,2}}[.)]\s*)?(?:(?:take|give|apply|use|continue|start)\s+)?(?:{_FORM}\b\.?\s*)?",
                        re.I)
_STARTS_WITH_FORM = re.compile(rf"^(?:\d{{1,2}}[.)]\s*)?{_FORM}\b", re.I)
_INSTRUCTION = re.compile(r"\b(?:advice|advised|review|follow[\s-]?up|next\s+visit|revisit|avoid|drink|diet|rest|"
                          r"test|x-?ray|report|inhalation|exercise|walk)\b", re.I)
# teams are capitalised words ("Mumbai Indians vs Chennai Super Kings at Wankhede")
_VS = re.compile(r"(?P<a>[A-Z][\w&'.\-]*(?:\s+[A-Z][\w&'.\-]*){0,3})\s+(?i:vs\.?|v/s|versus)\s+"
                 r"(?P<b>[A-Z][\w&'.\-]*(?:\s+[A-Z][\w&'.\-]*){0,3})")
_FIXTURE_WORD = re.compile(r"\b(?:match|final|semi[\s-]?final|quarter[\s-]?final|qualifier|eliminator|fixture|"
                           r"game|round)\b", re.I)
_TOPIC = re.compile(r"^\s*(?:\d{1,2}[.)]\s*)?(?:chapter|unit|topic|lesson|module|part|section|week)\b\s*[\w.:\-]*",
                    re.I)
_ACTION_WORD = re.compile(r"\b(?:renew|renewal|pay|payment|submit|carry|bring|contact|call|visit|apply|due|deadline|"
                          r"last\s+date|grace|must|should|before|report|register|collect|claim)\b", re.I)
_SEGMENTS = re.compile(r"\s*\|\s*|\t+|\s{2,}")


def _found(pattern: re.Pattern, text: str) -> str:
    match = pattern.search(text)
    return _flat(match.group(0)) if match else NOT_SPECIFIED


def _cell(text: str) -> str:
    """A cell for a "| a | b |" row: one line, no "|" of its own."""
    return _flat(text).replace(" | ", ", ").replace("|", "/").strip() or NOT_SPECIFIED


def _rest(line: str, *spans: str) -> str:
    """The line without the spans already shown in their own columns."""
    for span in spans:
        if span and span != NOT_SPECIFIED:
            line = line.replace(span, " ")
    pieces = [_flat(p).strip(" ,;:–—-") for p in _SEGMENTS.split(line)]
    return ", ".join(p for p in pieces if p) or NOT_SPECIFIED


def _medicine_table(lines: list[str]) -> str:
    rows, other = [], []
    for line in lines:
        if _STARTS_WITH_FORM.match(line) or (_DOSE.search(line) and _WHEN.search(line)):
            name = _FORM_WORD.sub("", line)
            # "Pan-D 40mg", "Dolo-650 1-0-1": a hyphen inside the name stays
            name = re.split(r"\s*\||\s+\d|\s+[-–]\s|\s*[(:]|\s+(?:once|twice|thrice|od|bd|tds|before|after|at)\b",
                            name, maxsplit=1, flags=re.I)[0].strip(" .,-")
            if re.search(r"[A-Za-z]{3}", name):
                rows.append(_row([_cell(name), _found(_DOSE, line), _found(_WHEN, line), _found(_FOOD, line),
                                  _found(_DURATION, line)]))
                continue
        if _INSTRUCTION.search(line):
            other.append(f"- {_flat(line)}")
    if not rows:
        return ""
    table = "\n".join([_row(["Medicine", "Dose", "When to take", "Food", "Duration"]), *rows])
    return table + ("\n\nOther instructions:\n" + "\n".join(other) if other else "")


def _match_table(lines: list[str]) -> str:
    rows, notes, current = [], [], None
    for line in lines:
        dates = date_parser.find_dates(line)
        if dates:
            current = dates[0]
        # a line of its own date naming a fixture ("Final | 22-Nov-2026 ..."), or a
        # "A vs B" line under the last date heading
        if current is None or not (_VS.search(line) or (dates and _FIXTURE_WORD.search(line))):
            if _ACTION_WORD.search(line) or re.search(r"\b(?:reporting|rules?|note)\b", line, re.I):
                notes.append(f"- {_flat(line)}")
            continue
        when = dates[0].text if dates else current.text
        time = _found(_TIME, line)
        segments = [s for s in (_flat(p) for p in _SEGMENTS.split(line)) if s]
        fixture = next((s for s in segments if _VS.search(s)), None)
        if fixture is None and len(segments) == 1 and _VS.search(line):
            found = _VS.search(line)
            fixture = f"{found.group('a')} vs {found.group('b')}"
        if fixture is None:
            fixture = next((s for s in segments if _FIXTURE_WORD.search(s) and s not in (when, time)), None)
        if fixture is None:
            continue
        details = _rest(line, when, time, fixture) if len(segments) == 1 else ", ".join(
            s for s in segments if s not in (when, time, fixture)) or NOT_SPECIFIED
        rows.append((dates[0].date if dates else current.date, _row([when, time, _cell(fixture), _cell(details)])))
    if not rows:
        return ""
    rows.sort(key=lambda r: r[0])
    table = "\n".join([_row(["Date", "Time", "Match", "Details"]), *(r for _, r in rows)])
    return table + ("\n\nNotes:\n" + "\n".join(notes) if notes else "")


def extractive_plan(kind: Kind, chunks: list[dict]) -> tuple[Kind, str]:
    """(the kind actually made, the plan) from the document's own lines, each kept
    word for word; "" when the document has nothing to make a plan of."""
    lines = _lines(chunks)
    if kind.key == "medicine":
        table = _medicine_table(lines)
        if table:
            return kind, table
    if kind.key == "matches":
        table = _match_table(lines)
        if table:
            return kind, table
    dated = sorted(_dated_lines(lines), key=lambda d: d[0].date)
    if kind.key == "study" or (not dated and kind.key != "checklist"):
        topics = [_flat(line) for line in lines if _TOPIC.match(line)]
        if topics:
            plan = "\n".join(f"{n}. {t}" for n, t in enumerate(topics, start=1))
            if dated:
                plan += "\n\nImportant dates:\n" + "\n".join(f"- {_flat(line)}" for _, line in dated)
            return KINDS["study"], plan
    if dated and kind.key != "checklist":
        if kind.key == "itinerary":
            out, day = [], None
            days = sorted({m.date for m, _ in dated})
            for match, line in dated:
                if match.date != day:
                    day = match.date
                    out += ["", f"Day {days.index(day) + 1} - {match.text}:"]
                out.append(f"- {_flat(line)}")
            return kind, "\n".join(out).strip()
        if kind.key in ("action", "steps"):
            # "Policy Period: 10-Feb-2026 to 09-Feb-2027": what to act on is its end
            due = []
            for match, line in dated:
                found = date_parser.find_dates(line)
                end = found[1] if date_parser.date_range(line) and len(found) > 1 else match
                due.append((end, line))
            due.sort(key=lambda d: d[0].date)
            steps = [f"{m.text}: {_flat(line)}" for m, line in due]
            dated_lines = {line for _, line in dated}
            steps += [_flat(line) for line in lines if line not in dated_lines and _ACTION_WORD.search(line)]
            return KINDS["action"], "\n".join(f"{n}. {s}" for n, s in enumerate(steps, start=1))
        if kind.key == "timetable":
            table = [_row(["Date", "Time", "Details"])] + [_row([m.text, _found(_TIME, line), _cell(line)])
                                                         for m, line in dated]
            return kind, "\n".join(table)
        table = [_row(["Date", "Details"])] + [_row([m.text, _cell(line)]) for m, line in dated]
        return KINDS["dated"], "\n".join(table)
    points, seen = [], set()
    for chunk in _in_page_order(chunks):
        for item in tp.parse_fields(chunk["text"]):
            value = item["value"].strip()
            key = (item["label"].lower(), value)
            if not value or key in seen:
                continue
            seen.add(key)
            points.append(f"{item['label']}: {value}")
    if not points:
        points = [_flat(line) for line in lines[:12]]
    if not points:
        return kind, ""
    if kind.key == "checklist":
        return kind, "\n".join(f"- ☐ {p}" for p in points[:15])
    return KINDS["steps"], "\n".join(f"{n}. {p}" for n, p in enumerate(points[:15], start=1))


# -- the whole request --------------------------------------------------------------


def _names(chunks: list[dict], ids: list[str]) -> str:
    names = []
    for document_id in ids:
        first = next(c for c in chunks if c["document_id"] == document_id)
        names.append(first["filename"])
    if len(names) > 3:
        return f"{len(names)} documents"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# plans that are the document's own rows when it lays them out cleanly: medicine lines,
# fixtures, a syllabus's units, a booking's dated lines (the small model pads a study
# plan with general study tips and an itinerary with meals and outings of its own)
_ROW_KINDS = {"medicine", "matches", "study", "itinerary"}
# plans in which no dated item of the document may go missing
_DATED_KINDS = {"matches", "dated", "timetable", "itinerary", "action"}


def _clean_rows(kind: Kind, plan_text: str) -> bool:
    """Did the document's rows come out whole? (A medicine row with at least two of
    dose / timing / food / duration; at least two matches.)"""
    if kind.key == "study":
        return sum(1 for line in plan_text.splitlines() if _LIST_NUMBER.match(line)) >= 2
    if kind.key == "itinerary":
        return sum(1 for line in plan_text.splitlines() if re.match(r"Day \d+ - ", line)) >= 2
    rows = [_cells(line) for line in plan_text.splitlines() if _is_table_line(line)][1:]
    if kind.key == "medicine":
        return bool(rows) and all(sum(c != NOT_SPECIFIED for c in row[1:]) >= 2 for row in rows)
    return len(rows) >= 2


def _asked_months(question: str) -> set[int]:
    """The months a request names ("the plan for March", "November matches"); "may"
    only when it clearly is the month ("in May", "May 2027")."""
    months = set()
    for match in re.finditer(rf"\b({_MONTH})\b\.?", question, re.I):
        word = match.group(1).lower()
        if word == "may" and not re.search(r"\b(?:in|for|of|during|till|until|by)\s+may\b|\bmay\s+\d{4}\b",
                                           question, re.I):
            continue
        months.add(date_parser._MONTHS[word])
    return months


def _only_months(plan_text: str, months: set[int]) -> str:
    """The plan without its lines dated only in other months."""
    return "\n".join(line for line in plan_text.splitlines()
                     if not (found := date_parser.find_dates(line)) or any(m.date.month in months for m in found))


def _missed_dates(plan_text: str, chunks: list[dict], months: set[int] | None = None) -> list[str]:
    """The document's dated lines the plan left out, word for word: none of its dates
    is in the plan, or none of its times ("Check-in: 12-Dec-2026 after 2:00 PM" when
    the plan has 12-Dec-2026 only for the flight)."""
    shown_dates = {m.date for m in date_parser.find_dates(plan_text)}
    shown_times = {key for m in _TIME.finditer(plan_text) if (key := _canonical_time(m))}
    missed = []
    for match, line in _dated_lines(_lines(chunks)):
        if months and not any(m.date.month in months for m in date_parser.find_dates(line)):
            continue
        times = {key for m in _TIME.finditer(line) if (key := _canonical_time(m))}
        dated = any(m.date in shown_dates for m in date_parser.find_dates(line))
        if not dated or (times and not times & shown_times):
            missed.append(f"- {_flat(line)}")
    return missed[:10]


_KEEP_READY = re.compile(r"^(?:\d{1,2}[.)]\s*)?keep\s+ready\s*:?\s*(?P<items>.*)$", re.I)


def _shape_steps(plan_text: str) -> str:
    """An action plan as numbered steps (their own '- ' details under them), then
    'Keep ready:' and its items — however the model laid it out. Layout only: every
    word stays."""
    steps: list[tuple[str, list[str]]] = []
    keep: list[str] = []
    in_keep = False
    for line in plan_text.splitlines():
        text = line.strip()
        if not text or _is_table_line(text):
            if _is_table_line(text):
                return plan_text            # a table: not a list of steps
            continue
        found = _KEEP_READY.match(text)
        if found:
            in_keep = True
            items = found.group("items").strip()
            keep += [p.strip(" .") for p in re.split(r",\s*(?![^()]*\))", items) if p.strip(" .")]
            continue
        bullet = re.match(r"^[-*•☐]\s*(.+)$", text)
        if bullet:
            if in_keep:
                keep.append(bullet.group(1).strip())
            elif steps:
                steps[-1][1].append(bullet.group(1).strip())
            else:
                steps.append((bullet.group(1).strip(), []))
            continue
        in_keep = False
        steps.append((_LIST_NUMBER.sub("", text).strip(), []))
    if not steps:
        return plan_text
    out = []
    for n, (step, details) in enumerate(steps, start=1):
        out.append(f"{n}. {step}")
        out += [f"   - {d}" for d in details]
    if keep:
        out += ["", "Keep ready:"] + [f"- {k}" for k in keep]
    return "\n".join(out)


def make_plan(question: str, chunks: list[dict], llm, clean, *, choose: bool = False,
              linked_chunks=None) -> PlanResult:
    """
    The plan `question` asks for, from `chunks` — everything this chat may read.
    choose: several documents may be in `chunks` (the main chat): pick the one(s) the
    question is about, or ask. linked_chunks(document_ids): the user's own added
    information for those documents ("Add info"), read along with them.
    clean: modules/rag._clean_llm_answer.
    """
    if not chunks:
        return PlanResult("", [], "no_context")
    groups = _groups(chunks)
    ids = list(groups)
    if choose:
        ids, ask = _choose_documents(question, groups)
        if not ids and not ask:
            return PlanResult(NOT_FOUND_MESSAGE, [], "plan_not_found")
        if not ids:
            names = [groups[i][0]["filename"] for i in ask[:6]]
            listed = "\n".join(f"- {name}" for name in names)
            return PlanResult(f"Which document should I make it from?\n{listed}", [], "clarify",
                              clarify=_options(question, names))
    extra = [c for c in (linked_chunks(ids) if linked_chunks else []) if c["document_id"] not in ids]
    used = _context_chunks(groups, ids, extra)
    kind = choose_kind(question, used)
    names = _names(chunks + extra, ids)
    months = _asked_months(question)      # "the plan for March"

    answer, method, truncated = "", "plan", False
    if kind.key in _ROW_KINDS:
        # A prescription's medicine lines or a fixtures list are already rows: read
        # straight off the document they are exact, and there in a second — the small
        # model, minutes later, mixes up their columns.
        exact_kind, exact = extractive_plan(kind, used)
        if months:
            exact = _only_months(exact, months)
        if exact_kind.key == kind.key and _clean_rows(kind, exact):
            answer, method = exact, "plan_extractive"
    if not answer and llm is not None:
        context = retrieval.build_context(used)
        try:
            raw = llm.generate(PLAN_SYSTEM_PROMPT,
                               PLAN_USER_PROMPT.format(question=question, format=kind.format, context=context),
                               max_new_tokens=config.LLM_PLAN_MAX_NEW_TOKENS)
        except LLMError:
            logger.exception("Local LLM failed while making a plan")
            raw = ""
        truncated = bool(getattr(raw, "truncated", False))
        source_text = "\n".join(f"{c['filename']} {c.get('category', '')} {c['text']}" for c in used)
        answer = tidy(clean(raw), source_text) if raw else ""
        if answer and kind.key in ("action", "steps"):
            answer = _shape_steps(answer)
        if answer and months:
            answer = _only_months(answer, months)
        if answer and kind.key in _DATED_KINDS:
            missed = _missed_dates(answer, used, months)
            if missed:
                answer += "\n\nAlso in the document:\n" + "\n".join(missed)
    if not answer:
        kind, answer = extractive_plan(kind, used)
        method, truncated = "plan_extractive", False
        if answer and months:
            answer = _only_months(answer, months)
        if not answer:
            return PlanResult(f"I couldn't find anything in {names} to make a plan from — it has no dates, "
                              f"steps or items to arrange.", used[:1], "plan_extractive")
    if months and kind.key in _DATED_KINDS and not any(m.date.month in months
                                                        for m in date_parser.find_dates(answer)):
        wanted = " or ".join(max((n for n, v in date_parser._MONTHS.items() if v == month), key=len).title()
                             for month in sorted(months))
        return PlanResult(f"Nothing in {names} is dated in {wanted}.", used[:1], "plan_extractive")
    title = f"{kind.title} from {names}:"
    if method == "plan_extractive":
        title = f"{kind.title} from {names} (arranged from the document's own lines):"
    answer = f"{title}\n\n{answer}"
    if truncated:
        answer += ("\n\nThis plan was cut short to keep the answer quick. Ask for a part of it "
                   "(for example \"the plan for March\") to see the rest.")
    return PlanResult(answer, grounding.supporting_chunks(answer, question, used), method)
