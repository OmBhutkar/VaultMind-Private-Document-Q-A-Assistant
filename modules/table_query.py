"""
Questions about spreadsheets, answered from the sheet's own rows — counted, added,
averaged and ranked in code, never by the LLM (which, given a few chunks of a 600-row
sheet, guesses: "5 male students" when there are 75).

    load_tables(owner_id, records) -> [Table]       every table of the user's xlsx / csv files
    answer(question, tables) -> TableAnswer | None   None: not a question about them

What a question can ask (in plain words, typos already repaired by modules/fuzzy_query):
    how many / number of / count       "How many male students are there?"
    average / mean                     "average total marks of female students"
    total / sum                        "total credits of computer engineering courses"
    highest / lowest / top / least     "who has the highest total marks?"
    percentage                         "what percentage of students got a scholarship?"
    list / show / which / who          "list female students in mechanical engineering"
    ... by / per / each / -wise        "how many students per department"
    a lookup                           "total marks of STU022", "grade of Om Bhutkar in ME201"

Conditions are the sheet's own values found in the question — "male" (not inside
"female"), "Mechanical Engineering" or just "mechanical", "Pune", "second year"/"2nd
year", "sem 3", "grade A", "with / without scholarship", "failed" (grade F) — and
comparisons with a number column ("total marks above 80", "less than 40 attended").
Sheets that share a column ("Student ID") are joined when the question needs both:
"average total marks of male students" reads Marks, and Gender from Students.

Every answer says exactly what was counted and where ("Student ID counted once where
Gender is Male — college_results.xlsx, sheet Students"), so it can be checked.
"""

from __future__ import annotations

import csv
import io
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from modules import query_processing as qp
from utils import file_utils

logger = logging.getLogger(__name__)

SPREADSHEETS = {"xlsx", "xlsm", "csv", "tsv"}
# Part of the answer cache's key (answer_cache/keys.py): answers made before these
# table answers existed — an LLM's guess at a count — are not served again.
VERSION = "1"
_LIST_LIMIT = 25


# --------------------------------------------------------------------------- #
# the tables
# --------------------------------------------------------------------------- #

@dataclass
class Table:
    filename: str
    document_id: str
    sheet: str
    page: int                       # the sheet's page in the document (sources open it)
    columns: list[str]
    rows: list[list[str]]
    numbers: dict[int, list] = field(default_factory=dict)   # column -> Decimal | None per row

    @property
    def where(self) -> str:
        return f"{self.filename}, sheet “{self.sheet}”" if self.sheet else self.filename

    def number_column(self, index: int) -> bool:
        values = [v for v in self.numbers.get(index, []) if v is not None]
        filled = sum(1 for row in self.rows if row[index].strip())
        return bool(values) and len(values) >= 0.8 * filled

    def distinct(self, index: int) -> set[str]:
        return {row[index] for row in self.rows if row[index].strip()}


_NUMBER = re.compile(r"^\s*(?:₹|rs\.?|inr|\$)?\s*(-?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)\s*%?\s*$", re.I)


def _number(text: str):
    match = _NUMBER.match(text or "")
    if not match:
        return None
    try:
        return Decimal(match.group(1).replace(",", ""))
    except InvalidOperation:
        return None


def _blocks(rows: list[list[str]]) -> list[list[list[str]]]:
    """A sheet's tables: rows split at empty rows."""
    blocks, block = [], []
    for row in [*rows, []]:
        if any(c.strip() for c in row):
            block.append(row)
        elif block:
            blocks.append(block)
            block = []
    return blocks


def _tables_from_rows(rows: list[list[str]], filename: str, document_id: str, sheet: str, page: int) -> list[Table]:
    from readers import common
    tables = []
    for block in _blocks(rows):
        width = max(len(r) for r in block)
        block = [r + [""] * (width - len(r)) for r in block]
        used = [i for i in range(width) if any(r[i].strip() for r in block)]
        block = [[r[i].strip() for i in used] for r in block]
        if len(block) < 2 or not common.looks_like_header(block[0], block[1:]):
            continue
        header = [h or f"Column {i + 1}" for i, h in enumerate(block[0])]
        table = Table(filename, document_id, sheet, page, header, block[1:])
        table.numbers = {i: [_number(r[i]) for r in table.rows] for i in range(len(header))}
        _add_attendance(table)
        tables.append(table)
    return tables


def _add_attendance(table: Table) -> None:
    """ "Classes Held" + "Classes Attended": an "Attendance %" column worked out per row,
    so "average attendance" / "attendance below 75" can be answered."""
    words = [set(_column_words(c)) for c in table.columns]
    held = next((i for i, w in enumerate(words) if {"held", "conducted", "total"} & w and
                 {"classes", "lectures", "sessions", "days"} & w), None)
    attended = next((i for i, w in enumerate(words) if {"attended", "present"} & w), None)
    if held is None or attended is None or any("attendance" in w for w in words):
        return
    table.columns.append("Attendance %")
    out = []
    for row in table.rows:
        h, a = _number(row[held]), _number(row[attended])
        value = (a * 100 / h).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) if h and a is not None else None
        row.append("" if value is None else f"{value}")
        out.append(value)
    table.numbers[len(table.columns) - 1] = out


def _xlsx_tables(path: str, filename: str, document_id: str) -> list[Table]:
    import openpyxl
    from readers import ooxml
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        tables, page = [], 0
        for sheet in workbook.worksheets:
            if getattr(sheet, "sheet_state", "visible") != "visible":
                continue
            rows, _cut = ooxml._sheet_rows(sheet)
            if not any(any(r) for r in rows):
                continue
            page += 1
            tables += _tables_from_rows(rows, filename, document_id, sheet.title, page)
        return tables
    finally:
        workbook.close()


def _csv_tables(path: str, filename: str, document_id: str, extension: str) -> list[Table]:
    from readers import plain
    text = plain.decode_text(plain._read(path))
    delimiter = "\t" if extension == "tsv" else plain._delimiter(text[:16384])
    rows = [list(r) for r in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)]
    return _tables_from_rows(rows, filename, document_id, "", 1)


_cache: dict = {}
_cache_lock = threading.Lock()


def load_tables(owner_id: str, records: list[dict]) -> list[Table]:
    """The tables of these documents' spreadsheet files (cached until a file changes)."""
    tables = []
    for record in records:
        stored = record.get("stored_name") or ""
        extension = os.path.splitext(stored or record.get("filename", ""))[1].lstrip(".").lower()
        if extension not in SPREADSHEETS:
            continue
        path = os.path.join(file_utils.user_category_dir(owner_id, record["category"]), stored)
        try:
            stamp = os.stat(path)
        except OSError:
            continue
        key = (path, stamp.st_mtime, stamp.st_size)
        with _cache_lock:
            cached = _cache.get(key)
        if cached is None:
            try:
                cached = (_xlsx_tables(path, record["filename"], record["document_id"]) if extension != "csv"
                          and extension != "tsv" else
                          _csv_tables(path, record["filename"], record["document_id"], extension))
            except Exception:
                logger.exception("Could not read the tables of %s", record.get("filename"))
                cached = []
            with _cache_lock:
                if len(_cache) > 64:
                    _cache.clear()
                _cache[key] = cached
        tables += cached
    return tables


# --------------------------------------------------------------------------- #
# reading the question
# --------------------------------------------------------------------------- #

_ORDINALS = {"1st": "first", "2nd": "second", "3rd": "third", "4th": "fourth", "5th": "fifth", "6th": "sixth"}


def _norm(text: str) -> str:
    text = (text or "").lower().replace("&", " and ")
    text = re.sub(r"\b(\d)(?:st|nd|rd|th)?\s+sem(?:ester)?\b", r"sem \1", text)
    text = re.sub(r"\bsem(?:ester)?\s*-?\s*(\d)\b", r"sem \1", text)
    text = re.sub(r"\b(\d)(st|nd|rd|th)\b", lambda m: _ORDINALS.get(m.group(0), m.group(0)), text)
    text = re.sub(r"\b(?:e\s*and\s*tc|entc|extc)\b", "electronics and telecom", text)
    text = re.sub(r"[^\w%.+\-<>=]+", " ", text)
    return " ".join(text.split())


def _has(text: str, phrase: str) -> bool:
    return bool(phrase) and re.search(rf"(?<![\w+]){re.escape(phrase)}(?![\w+])", text) is not None


_COUNT = re.compile(r"\bhow\s+many\b|\bnumber\s+of\b|\bcount\b|\bno\s+of\b", re.I)
_AVERAGE = re.compile(r"\baverage\b|\bmean\b|\bavg\b", re.I)
_SUM = re.compile(r"\btotal\b|\bsum\b|\badd\s+up\b", re.I)
_MAX = re.compile(r"\bhighest\b|\bmaximum\b|\bmax\b|\btop(?:per|s)?\b|\bmost\b|\blargest\b|\bgreatest\b|\bbest\b", re.I)
_MIN = re.compile(r"\blowest\b|\bminimum\b|\bmin\b|\bleast\b|\bsmallest\b|\bworst\b|\bfewest\b", re.I)
_PERCENT = re.compile(r"\bpercent(?:age)?\b|%\s*of\b|\bwhat\s+share\b|\bproportion\b", re.I)
_LIST = re.compile(r"\blist\b|\bshow\b|\bwhich\b|\bwho\b|\bnames?\s+of\b|\bgive\s+me\b|\bdisplay\b", re.I)
_GROUP = re.compile(r"\b(?:by|per|each|every|for\s+each|for\s+every|across)\s+(?P<a>[a-z]+(?:\s+[a-z]+)?)|"
                    r"\b(?P<b>[a-z]+)[\s-]+wise\b|\bin\s+each\s+(?P<c>[a-z]+)", re.I)
_COMPARE = re.compile(
    r"(?P<op>above|over|more\s+than|greater\s+than|higher\s+than|at\s+least|minimum\s+of|>=|>|below|under|less\s+than|"
    r"lower\s+than|at\s+most|maximum\s+of|<=|<|equal\s+to|exactly|=)\s*(?P<n>\d+(?:\.\d+)?)", re.I)
_BETWEEN = re.compile(r"\bbetween\s+(?P<a>\d+(?:\.\d+)?)\s+and\s+(?P<b>\d+(?:\.\d+)?)", re.I)
_NEGATION = re.compile(r"\b(?:without|no|not|non|never|didn'?t|did\s+not|don'?t|haven'?t|hasn'?t)\b(?:\s+\w+){0,2}\s*$", re.I)
_YES = {"yes", "y", "true"}
_NO = {"no", "n", "false"}


@dataclass
class _Condition:
    table: Table
    column: int
    kind: str                       # "is" | "not" | ">" | ">=" | "<" | "<=" | "=" | "between"
    value: object
    weight: int
    span: str = ""                  # the words of the question it came from

    def text(self) -> str:
        name = self.table.columns[self.column]
        if self.kind == "is":
            return f"{name} is {self.value}"
        if self.kind == "not":
            return f"{name} is not {self.value}"
        if self.kind == "between":
            return f"{name} between {self.value[0]} and {self.value[1]}"
        words = {">": "above", ">=": "at least", "<": "below", "<=": "at most", "=": "equal to"}
        return f"{name} {words[self.kind]} {self.value}"

    def holds(self, row: list[str], numbers: dict) -> bool:
        if self.kind == "is":
            return row[self.column].strip().casefold() == str(self.value).casefold()
        if self.kind == "not":
            return row[self.column].strip().casefold() != str(self.value).casefold()
        value = _number(row[self.column])
        if value is None:
            return False
        if self.kind == "between":
            low, high = self.value
            return low <= value <= high
        target = self.value
        return {">": value > target, ">=": value >= target, "<": value < target, "<=": value <= target,
                "=": value == target}[self.kind]


def _column_words(name: str) -> list[str]:
    return [w for w in _norm(name).split() if w not in qp.STOPWORDS and re.search(r"[a-z0-9]", w)]


def _mentions(question: str, table: Table) -> dict[int, int]:
    """Columns the question names: 2 = every word of the name, 1 = its last (main) word."""
    found = {}
    for i, name in enumerate(table.columns):
        words = _column_words(name)
        if not words:
            continue
        if _has(question, " ".join(words)):
            found[i] = 2
        elif _has(question, words[-1]) or _has(question, words[-1].rstrip("s")) or _has(question, words[-1] + "s"):
            found[i] = 1
    return found


def _categorical(table: Table, index: int) -> bool:
    values = table.distinct(index)
    return 0 < len(values) <= max(12, len(table.rows) // 3) and not table.number_column(index)


def _conditions(question: str, raw: str, table: Table, mentioned: dict[int, int]) -> list[_Condition]:
    found: list[_Condition] = []
    for index, name in enumerate(table.columns):
        if table.number_column(index):
            continue
        values = table.distinct(index)
        lowered = {v.casefold() for v in values}
        name_words = _column_words(name)
        # yes / no columns: "with a scholarship", "without scholarship"
        said = next((w for w in (name_words[-1], name_words[-1].rstrip("s")) if _has(question, w)), None) \
            if name_words else None
        if lowered and lowered <= _YES | _NO and said:
            before = question[:re.search(rf"(?<!\w){re.escape(said)}(?!\w)", question).start()]
            wanted = "no" if _NEGATION.search(before) else "yes"
            value = next((v for v in values if v.casefold() in (_NO if wanted == "no" else _YES)), None)
            if value:
                found.append(_Condition(table, index, "is", value, 3, name_words[-1]))
            continue
        categorical = _categorical(table, index)
        best = None
        for value in sorted(values, key=len, reverse=True):
            plain = _norm(value)
            if not plain:
                continue
            weight = 0
            if len(plain) <= 2:                       # "A", "B+", "O": only next to the column's name
                if name_words and re.search(rf"\b{re.escape(name_words[-1])}s?\s+(?:of\s+|is\s+|=\s*)?"
                                            rf"{re.escape(plain)}(?![\w+])|(?<![\w+]){re.escape(plain)}\s+{re.escape(name_words[-1])}",
                                            question):
                    weight = 4
            elif _has(question, plain):
                weight = 4 if categorical else (4 if len(plain.split()) >= 2 or re.search(r"\d", plain) else 0)
            elif categorical and len(plain.split()) >= 2:
                first = plain.split()[0]
                others = [_norm(v).split()[0] for v in values if _norm(v) != plain and _norm(v)]
                if len(first) >= 4 and first not in others and _has(question, first) and first not in name_words:
                    weight = 3                            # "mechanical" for Mechanical Engineering
            if weight and (best is None or weight > best.weight):
                best = _Condition(table, index, "is", value, weight, plain if weight == 4 else plain.split()[0])
        if best:
            found.append(best)
        # a grade column: "failed" / "passed"
        if name_words and name_words[-1] in ("grade", "result", "status") and "f" in lowered:
            failed = next(v for v in values if v.casefold() == "f")
            if re.search(r"\bfail(?:ed|s|ing)?\b", question) and not any(c.column == index for c in found):
                found.append(_Condition(table, index, "is", failed, 3, "failed"))
            elif re.search(r"\bpass(?:ed|es|ing)?\b", question) and not any(c.column == index for c in found):
                found.append(_Condition(table, index, "not", failed, 3, "passed"))
    # comparisons with a number column named just before them: "total marks above 80"
    for match in [*_BETWEEN.finditer(question), *_COMPARE.finditer(question)]:
        if match.re is _COMPARE and any(c.kind == "between" and match.group(0) in c.span for c in found):
            continue                                   # the "and 80" of "between 60 and 80"
        before, after = question[:match.start()], question[match.end():]
        candidates = []
        for index, name in enumerate(table.columns):
            words = _column_words(name)
            if not table.number_column(index) or not words:
                continue
            spots = [before.rfind(" ".join(words)), before.rfind(words[-1])]
            spot = max(spots)
            if spot >= 0:
                candidates.append((spot + (1000 if spots[0] >= 0 else 0), index))
            else:       # "between 60 and 80 in total marks": named after the numbers
                later = [after.find(" ".join(words)), after.find(words[-1])]
                if max(later) >= 0:
                    candidates.append((-1000 + (500 if later[0] >= 0 else 0) - max(later), index))
        if not candidates:
            continue
        index = max(candidates)[1]
        if match.re is _BETWEEN:
            found.append(_Condition(table, index, "between", (Decimal(match.group("a")), Decimal(match.group("b"))),
                                    4, match.group(0)))
            continue
        op = re.sub(r"\s+", " ", match.group("op").lower())
        kind = {"above": ">", "over": ">", "more than": ">", "greater than": ">", "higher than": ">", ">": ">",
                "at least": ">=", "minimum of": ">=", ">=": ">=", "below": "<", "under": "<", "less than": "<",
                "lower than": "<", "<": "<", "at most": "<=", "maximum of": "<=", "<=": "<=",
                "equal to": "=", "exactly": "=", "=": "="}[op]
        found.append(_Condition(table, index, kind, Decimal(match.group("n")), 4, match.group(0)))
    return found


_ENTITY = re.compile(r"\b(student|course|subject|faculty|teacher|employee|customer|product|item|order|patient|"
                     r"member|user|record|row|entry|bill|invoice|class|department|city)(?:s|es)?\b", re.I)


def _entity(question: str) -> str | None:
    match = _ENTITY.search(question)
    return match.group(1).lower() if match else None


def _key_column(table: Table, entity: str | None) -> int | None:
    """The column naming one `entity` per value: "Student ID" for students."""
    if not entity:
        return None
    ranked = []
    for i, name in enumerate(table.columns):
        words = _column_words(name)
        if entity in words or (entity + "s") in words:
            ranked.append((0 if any(w in ("id", "code", "no", "number") for w in words) else 1, i))
    if entity in ("subject",) and not ranked:
        return _key_column(table, "course")
    return min(ranked)[1] if ranked else None


def _name_column(table: Table) -> int | None:
    for i, name in enumerate(table.columns):
        words = _column_words(name)
        if "name" in words and "course" not in words:
            return i
    for i, name in enumerate(table.columns):
        if "name" in _column_words(name):
            return i
    return None


# --------------------------------------------------------------------------- #
# answering
# --------------------------------------------------------------------------- #

@dataclass
class TableAnswer:
    answer: str
    sources: list[dict]


def _operation(question: str, masked: str) -> str | None:
    if _PERCENT.search(masked):
        return "percent"
    if _COUNT.search(masked):
        return "count"
    if _AVERAGE.search(masked):
        return "average"
    if _MAX.search(masked):
        return "max"
    if _MIN.search(masked):
        return "min"
    if _SUM.search(masked):
        return "sum"
    if _LIST.search(masked):
        return "list"
    return None


def _mask_columns(question: str, tables: list[Table]) -> str:
    """The question without the column names in it ("Total Marks" is a column, not a sum)."""
    masked = question
    names = sorted({" ".join(_column_words(c)) for t in tables for c in t.columns}, key=len, reverse=True)
    for name in names:
        if len(name.split()) >= 2:
            masked = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", masked)
    return masked


def _shared_key(a: Table, b: Table) -> tuple[int, int] | None:
    """A column both tables have that names the same things ("Student ID")."""
    for i, name in enumerate(a.columns):
        for j, other in enumerate(b.columns):
            if _norm(name) == _norm(other) and any(w in ("id", "code", "no", "number") for w in _column_words(name)):
                return i, j
    return None


@dataclass
class _Plan:
    base: Table
    conditions: list[_Condition]
    joins: dict                       # id(other table) -> (other, base key, other key)
    mentioned: dict[int, int]
    score: int


def _plan(question: str, raw: str, base: Table, tables: list[Table], op: str, entity: str | None) -> _Plan:
    mentioned = _mentions(question, base)
    conditions = _conditions(question, raw, base, mentioned)
    used_spans = {c.span for c in conditions}
    joins = {}
    for other in tables:
        if other is base or other.filename != base.filename:
            continue
        key = _shared_key(base, other)
        if not key:
            continue
        theirs = [c for c in _conditions(question, raw, other, _mentions(question, other))
                  if c.span not in used_spans and _norm(other.columns[c.column]) not in
                  {_norm(n) for n in base.columns}]
        if theirs:
            joins[id(other)] = (other, key[0], key[1])
            conditions += theirs
            used_spans |= {c.span for c in theirs}
    score = sum(c.weight for c in conditions) + sum(mentioned.values())
    key = _key_column(base, entity)
    if key is not None:
        score += 2
        values = [r[key] for r in base.rows]
        if len(set(values)) == len(values):     # one row per student: the main table for students
            score += 1
    if op in ("average", "sum", "max", "min") and not any(base.number_column(i) for i in mentioned):
        score -= 3
    score -= len(joins)
    return _Plan(base, conditions, joins, mentioned, score)


def _rows(plan: _Plan) -> list[int]:
    """The base table's rows that meet every condition (joined tables looked up by key)."""
    lookups = {}
    for other, mine, theirs in plan.joins.values():
        index = {}
        for row in other.rows:
            index.setdefault(row[theirs].strip().casefold(), []).append(row)
        lookups[id(other)] = (mine, index)
    out = []
    for n, row in enumerate(plan.base.rows):
        ok = True
        for condition in plan.conditions:
            if condition.table is plan.base:
                ok = condition.holds(row, plan.base.numbers)
            else:
                mine, index = lookups[id(condition.table)]
                partners = index.get(row[mine].strip().casefold(), [])
                ok = any(condition.holds(p, condition.table.numbers) for p in partners)
            if not ok:
                break
        if ok:
            out.append(n)
    return out


def _fmt(number: Decimal) -> str:
    if number == number.to_integral_value():
        return f"{int(number):,}"
    return f"{number.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,}"


def _target(plan: _Plan, op: str) -> int | None:
    """The number column to add up / average / rank."""
    numeric = {i: w for i, w in plan.mentioned.items() if plan.base.number_column(i)
               and not any(c.table is plan.base and c.column == i for c in plan.conditions)}
    if not numeric:
        numeric = {i: w for i, w in plan.mentioned.items() if plan.base.number_column(i)}
    if numeric:
        best = max(numeric.values())
        tops = [i for i, w in numeric.items() if w == best]
        total = [i for i in tops if "total" in _column_words(plan.base.columns[i])]
        return (total or tops)[0]
    columns = [i for i in range(len(plan.base.columns)) if plan.base.number_column(i)]
    return columns[0] if len(columns) == 1 else None


@dataclass
class _Grouping:
    name: str
    labels: list[str]               # one per base row


def _group(question: str, plan: _Plan, tables: list[Table]) -> _Grouping | None:
    """ "by department", "per city", "year-wise": the column to group by — on the base
    sheet, or on a sheet it shares a key with (Department of each student's marks)."""
    for match in _GROUP.finditer(question):
        words = (match.group("a") or match.group("b") or match.group("c") or "").split()
        for table in [plan.base] + [t for t in tables if t is not plan.base and t.filename == plan.base.filename]:
            key = None if table is plan.base else _shared_key(plan.base, table)
            if table is not plan.base and key is None:
                continue
            for i, name in enumerate(table.columns):
                column = _column_words(name)
                if not (column and any(w.rstrip("s") == column[-1].rstrip("s") for w in words)
                        and _categorical(table, i)):
                    continue
                if table is plan.base:
                    return _Grouping(name, [row[i].strip() or "(blank)" for row in table.rows])
                lookup = {}
                for row in table.rows:
                    lookup.setdefault(row[key[1]].strip().casefold(), row[i].strip())
                return _Grouping(name, [lookup.get(row[key[0]].strip().casefold(), "") or "(blank)"
                                        for row in plan.base.rows])
    return None


_PLURAL = {"faculty": "faculty", "class": "classes", "city": "cities", "entry": "entries", "staff": "staff"}


def _plural(entity: str | None) -> str:
    if not entity:
        return "rows"
    return _PLURAL.get(entity, entity + "s")


def _describe_row(table: Table, row: list[str], also: list[int], tables: list[Table]) -> str:
    """ "STU003 Kabir Sawant (HS101, Sem 3)" — its key, a name (looked up if need be), what else matters."""
    bits = []
    key = next((i for i, n in enumerate(table.columns) if {"id", "code"} & set(_column_words(n))), 0)
    bits.append(row[key])
    name = _name_column(table)
    if name is not None and name != key:
        bits.append(row[name])
    else:
        for other in tables:
            if other is table or other.filename != table.filename:
                continue
            shared = _shared_key(table, other)
            other_name = _name_column(other)
            if shared and shared[0] == key and other_name is not None:
                partner = next((r for r in other.rows if r[shared[1]].strip() == row[key].strip()), None)
                if partner:
                    bits.append(partner[other_name])
                    break
    extra = [f"{table.columns[i]}: {row[i]}" for i in also if i not in (key, name) and row[i].strip()]
    others = [row[i] for i in range(len(row)) if i not in (key, name) and i not in also and row[i].strip()
              and not table.number_column(i)][:2]
    tail = ", ".join(extra + others)
    return " ".join(b for b in bits if b) + (f" ({tail})" if tail else "")


def _is_condition(plan: _Plan, column: int) -> bool:
    return any(c.table is plan.base and c.column == column for c in plan.conditions)


def _named_row(plan: _Plan) -> bool:
    """Does the question pick out particular rows by an ID or a name ("STU022", "Om Bhutkar")?"""
    for c in plan.conditions:
        if c.table is plan.base and c.kind == "is":
            words = set(_column_words(plan.base.columns[c.column]))
            if {"id", "code", "no", "number", "name"} & words or re.search(r"\d", str(c.value)):
                return True
    return False


def answer(question: str, tables: list[Table]) -> TableAnswer | None:
    if not tables:
        return None
    raw = question or ""
    q = _norm(raw)
    masked = _mask_columns(q, tables)
    op = _operation(q, masked)
    entity = _entity(q)
    plans = [_plan(q, raw, table, tables, op or "lookup", entity) for table in tables]
    plan = max(plans, key=lambda p: p.score)
    if op is None:
        # a lookup: a named row's values ("total marks of STU022", "grade of Om Bhutkar")
        plans = [p for p in plans if _named_row(p)]
        if not plans:
            return None
        plan = max(plans, key=lambda p: (len([i for i in p.mentioned if not _is_condition(p, i)]), p.score))
        if not [i for i in plan.mentioned if not _is_condition(plan, i)]:
            return None
        op = "lookup"
    if plan.score <= 0 or (not plan.conditions and not plan.mentioned and _key_column(plan.base, entity) is None):
        return None
    base = plan.base
    rows = _rows(plan)
    conditions = " and ".join(c.text() for c in plan.conditions)
    where = f"{base.where} ({len(base.rows)} rows)"
    joined = sorted({f"“{c.table.sheet or c.table.filename}”" for c in plan.conditions if c.table is not base})
    if joined:
        where += f", with {', '.join(c.table.columns[c.column] for c in plan.conditions if c.table is not base)}" \
                 f" from sheet {' and '.join(joined)} (matched by {base.columns[next(iter(plan.joins.values()))[1]]})"
    sources = [{"filename": base.filename, "page_number": base.page, "document_id": base.document_id}]
    for other, _, _ in plan.joins.values():
        sources.append({"filename": other.filename, "page_number": other.page, "document_id": other.document_id})
    key = _key_column(base, entity)
    noun = _plural(entity)
    one = entity or "row"
    group = _group(q, plan, tables)
    repeats = key is not None and len({r[key].strip().casefold() for r in base.rows}) < len(base.rows)

    def counted(indexes: list[int]) -> int:
        if key is None:
            return len(indexes)
        return len({base.rows[i][key].strip().casefold() for i in indexes})

    how = (f"{base.columns[key]} counted once" if key is not None else "rows counted")
    how += f" where {conditions}" if conditions else ""

    if op in ("count", "percent", "list") and group is not None:
        groups: dict[str, list[int]] = {}
        for i in rows:
            groups.setdefault(group.labels[i], []).append(i)
        lines = [f"{noun.capitalize()} by {group.name}" + (f" (where {conditions})" if conditions else "") + ":",
                 "", f"| {group.name} | {noun.capitalize()} |"]
        for label, members in sorted(groups.items(), key=lambda kv: (-counted(kv[1]), kv[0])):
            lines.append(f"| {label} | {counted(members)} |")
        lines += ["", f"Total: {counted(rows)} {noun} — {how}. From {where}."]
        return TableAnswer("\n".join(lines), sources)

    if op == "count":
        n = counted(rows)
        headline = f"There {'is' if n == 1 else 'are'} {n} {noun if n != 1 else one}"
        if conditions:
            headline += (f" with at least one record where {conditions}." if repeats else f" where {conditions}.")
        else:
            headline += " in total."
        text = [headline, "", f"Counted in code: {how}, in {where}."]
        if 0 < len(rows) <= 10 and (_name_column(base) is not None or key is not None):
            text += ["", *(f"- {_describe_row(base, base.rows[i], [], tables)}" for i in rows)]
        return TableAnswer("\n".join(text), sources)

    if op == "percent":
        everyone = counted(list(range(len(base.rows))))
        n = counted(rows)
        if not everyone or not conditions:
            return None
        share = (Decimal(n) * 100 / Decimal(everyone)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return TableAnswer(f"{_fmt(share)}% of {noun} have {conditions} ({n} of {everyone}).\n\n"
                           f"Counted in code: {base.columns[key] if key is not None else 'rows'} counted once, "
                           f"in {where}.", sources)

    if op == "list":
        if not rows:
            return TableAnswer(f"No {noun} where {conditions} in {where}." if conditions else
                               f"{where} has no rows.", sources)
        shown = rows[:_LIST_LIMIT]
        n = counted(rows)
        text = [f"{n} {noun if n != 1 else one}" + (f" where {conditions}" if conditions else "") + ":", ""]
        text += [f"- {_describe_row(base, base.rows[i], list(plan.mentioned), tables)}" for i in shown]
        if len(rows) > len(shown):
            text.append(f"- … and {len(rows) - len(shown)} more")
        text += ["", f"From {where}."]
        return TableAnswer("\n".join(text), sources)

    if op == "lookup":
        wanted = [i for i in plan.mentioned if not any(c.column == i and c.table is base for c in plan.conditions)]
        if not rows or not wanted:
            return None
        text = []
        for i in rows[:_LIST_LIMIT]:
            row = base.rows[i]
            values = "; ".join(f"{base.columns[c]}: {row[c]}" for c in wanted)
            text.append(f"- {_describe_row(base, row, [], tables)} — {values}")
        head = f"Where {conditions}:" if conditions else "Found:"
        return TableAnswer("\n".join([head, *text, "", f"From {where}."]), sources)

    target = _target(plan, op)
    if target is None:
        numbers = [base.columns[i] for i in range(len(base.columns)) if base.number_column(i)]
        if not numbers:
            return None
        return TableAnswer(f"Which column should I use? {base.where} has these number columns: "
                           + ", ".join(numbers) + ".", sources)
    column = base.columns[target]
    values = [(i, base.numbers[target][i]) for i in rows if base.numbers[target][i] is not None]
    scope = f" where {conditions}" if conditions else ""
    if not values:
        return TableAnswer(f"No {column} values{scope} in {where}.", sources)

    if group is not None and op in ("average", "sum"):
        groups: dict[str, list] = {}
        for i, v in values:
            groups.setdefault(group.labels[i], []).append(v)
        title = "Average" if op == "average" else "Total"
        lines = [f"{title} {column} by {group.name}{scope}:", "", f"| {group.name} | {title} {column} | Rows |"]
        for label, nums in sorted(groups.items(), key=lambda kv: kv[0]):
            value = sum(nums, Decimal(0)) / (len(nums) if op == "average" else 1)
            lines.append(f"| {label} | {_fmt(value)} | {len(nums)} |")
        lines += ["", f"Worked out in code from {where}."]
        return TableAnswer("\n".join(lines), sources)

    if op in ("average", "sum"):
        total = sum((v for _, v in values), Decimal(0))
        value = total / len(values) if op == "average" else total
        title = "average" if op == "average" else "total"
        return TableAnswer(f"The {title} {column}{scope} is {_fmt(value)}.\n\n"
                           f"Worked out in code: {len(values)} rows, adding up to {_fmt(total)}"
                           + (f", divided by {len(values)}" if op == "average" else "") + f" — from {where}.", sources)

    best = max(v for _, v in values) if op == "max" else min(v for _, v in values)
    winners = [i for i, v in values if v == best]
    word = "highest" if op == "max" else "lowest"
    lines = [f"The {word} {column}{scope} is {_fmt(best)}" + (":" if winners else ".")]
    lines += [f"- {_describe_row(base, base.rows[i], [], tables)}" for i in winners[:_LIST_LIMIT]]
    if len(winners) > _LIST_LIMIT:
        lines.append(f"- … and {len(winners) - _LIST_LIMIT} more")
    lines += ["", f"Compared in code across {len(values)} rows of {where}."]
    return TableAnswer("\n".join(lines), sources)
