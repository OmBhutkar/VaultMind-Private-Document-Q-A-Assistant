"""
Values that depend on a CONDITION, as any document states them — read from its own
lines and worked out in code, never by the LLM. Nothing here knows a document type:
only the plain English of conditions (by, before, after, from, until, up to, above,
between, within N days of, per day / per unit ...).

    asks(question) -> bool                                  a question with a case to resolve
    answer(question, chunks, today) -> Calculation | None   None: no stated condition fits

What it reads, from any document (bill, fee notice, rent agreement, tariff, policy...):
    "If Paid by this Date: 09-JAN-2017: 1725.00"           a date bound      (on or before)
    "If paid before 10-Oct: Rs. 880"                       ...               (strictly before)
    "If Paid After this Date: 10-JAN-2017: 1745.00"        ...               (strictly after)
    "Due Date: 10-JAN-2017 1735.00"                        the deadline of the normal amount
    "Rs. 15,000 from 01-Apr-2026 to 31-Mar-2027"           a date range
    "within 30 days of the due date"                       a bound counted from another date
    "0-100 units: Rs. 3.46" / "Above 300 units: Rs. 10.32" number ranges with a unit
    "More than 48 hours before departure: 75% refund"      ... with a percentage value
    "Late fine: Rs. 50 per day after 30-Jun-2026"          a rate, counted per day / unit
    "EMI: Rs. 12,500 per month for 24 months"              a rate times a count

What it works out, for the case the question names (a date — "10 January 2017",
"10 jan 17", "June 2027", "today", "5 days late" — or a number with a unit — "150 units",
"30 hours before"):
    the value whose condition holds — the tightest one when several do ("by 09-JAN"
      before "by the due date"), the deadline's own amount when no tier does;
    a per-day / per-month rate: base + rate x the days / months past its start;
    a per-unit rate over number slabs: each slab's units at its own rate (slab by slab);
    a percentage: of the document's base amount (fare, fee, price...) when it states one;
    "how much would I save / how much extra": the difference between two cases;
    "a rate per month for N months": rate x N.
Every number shown is the document's own, written as it writes them; the answer lists
the conditions it read and marks the one used, so it can be checked.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP

from alerts import date_parser
from modules import grounding
from modules import query_processing as qp
from modules.calculate import Calculation, _close, _money, _topic, money_text

# --------------------------------------------------------------------------- #
# the grammar of a condition
# --------------------------------------------------------------------------- #

_MONTHS = "|".join(sorted(date_parser._MONTHS, key=len, reverse=True))
_DATE_WORDS = r"(?:the\s+)?(?:due\s+date|bill\s+date|invoice\s+date|date\s+of\s+(?:issue|bill|invoice))"

# date bounds: (pattern before the date, operator)
_DATE_OPS = [
    (r"on\s+or\s+before|not\s+later\s+than|no\s+later\s+than|latest\s+by|by|until|till|upto|up\s+to|"
     r"valid\s+(?:till|until|upto|up\s+to)|expir(?:es|y)(?:\s+(?:on|date))?|last\s+date|due\s+(?:on|by|date)|"
     r"pay(?:able)?\s+by", "<="),
    (r"before|prior\s+to", "<"),
    (r"on\s+or\s+after|from|w\.?\s?e\.?\s?f\.?|effective\s+(?:from|date)|starting|commencing|since", ">="),
    (r"after|beyond|later\s+than|post", ">"),
]
_NUMBER_UNIT = (r"(?P<n>\d+(?:\.\d+)?)\s*(?P<unit>%|[a-z]{2,12}\b)")
_NUM_OPS = [
    (r"up\s*to|upto|not\s+more\s+than|maximum(?:\s+of)?|max|within|first|less\s+than|below|under|fewer\s+than", "<="),
    (r"more\s+than|above|over|beyond|exceeding|greater\s+than|in\s+excess\s+of", ">"),
    (r"at\s+least|minimum(?:\s+of)?|min", ">="),
]
_STRICT_NUM = re.compile(r"less\s+than|below|under|fewer\s+than", re.I)

_PER = re.compile(r"\bper\s+(day|days|month|months|week|weeks|year|years|unit|units|kwh|night|nights|hour|hours|"
                  r"km|kg|person|head|member)\b|/\s*(day|month|unit|kwh|night|hour|km|kg)\b", re.I)
_FOR_COUNT = re.compile(r"\bfor\s+(\d+)\s+(day|days|month|months|week|weeks|year|years|instal(?:l)?ments?|nights?)\b",
                        re.I)
_PERCENT = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%")
_NONE_VALUE = re.compile(r"\b(?:no\s+refund|nil|not\s+refundable|non[-\s]?refundable|free(?:\s+of\s+(?:cost|charge))?)\b",
                         re.I)
_AMOUNT = re.compile(r"(?<![\w.,/-])(\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d+\.\d{1,2}|\d{2,}(?:\.\d{1,2})?)(?![\w/-])")
_BASE_LABEL = re.compile(r"\b(?:fare|fee|fees|price|cost|premium|rent|amount|total|charges?|bill|mrp|value|"
                         r"principal|emi|instal(?:l)?ment|tuition|deposit)\b", re.I)
_UNIT_ALIAS = {"day": "days", "month": "months", "week": "weeks", "year": "years", "unit": "units", "kwh": "units",
               "night": "nights", "hour": "hours", "hrs": "hours", "hr": "hours", "person": "persons",
               "member": "persons", "head": "persons", "kgs": "kg", "kms": "km"}


def _unit(word: str) -> str:
    word = (word or "").lower().rstrip(".")
    return _UNIT_ALIAS.get(word, word if word.endswith("s") or word in ("km", "kg", "%") else word + "s")


@dataclass
class Bound:
    kind: str                       # "date" | "number"
    op: str                         # "<=" | "<" | ">=" | ">" | "range"
    low: object = None              # date or Decimal
    high: object = None
    unit: str = ""                  # number bounds: "units", "hours", "days"...
    text: str = ""                  # the condition as written

    def holds(self, value) -> bool:
        if self.op == "range":
            return self.low <= value <= self.high
        target = self.high if self.op in ("<=", "<") else self.low
        return {"<=": value <= target, "<": value < target, ">=": value >= target, ">": value > target}[self.op]

    def tightness(self):
        """Smaller is tighter: a narrower range, an earlier deadline, a later start."""
        if self.op == "range":
            return (0, _span(self.low, self.high))
        if self.op in ("<=", "<"):
            return (1, _ordinal(self.high))
        return (1, -_ordinal(self.low))


def _ordinal(value) -> float:
    return value.toordinal() if isinstance(value, date) else float(value)


def _span(low, high) -> float:
    return _ordinal(high) - _ordinal(low)


@dataclass
class Fact:
    label: str                      # what the value is ("If Paid by this Date", "Monthly rent", "101-300 units")
    value_text: str                 # as the document writes it ("1725.00", "Rs. 7.43", "50%", "No refund")
    value: Decimal | None           # its number (None: "no refund" -> 0 handled by kind)
    kind: str = "amount"            # "amount" | "percent" | "none"
    bound: Bound | None = None
    per: str = ""                   # "days", "months", "units"... — a rate
    count: int = 0                  # "for 24 months"
    deadline: bool = False          # "Due Date: D amount": the normal amount, payable by D
    borrowed: str = ""              # a window's amount came from this plain amount ("Tuition fee: Rs. 25,000")
    chunk: dict = field(default_factory=dict, repr=False)
    line: str = ""


# --------------------------------------------------------------------------- #
# reading a document
# --------------------------------------------------------------------------- #

def _clauses(line: str) -> list[str]:
    """A line split where it holds several statements ("Due Date: | D | X" stays whole,
    "A: x; B: y" splits)."""
    parts = re.split(r"\s*;\s*|\s+—\s+(?=[A-Z])", line)
    return [p.strip() for p in parts if p.strip()]


def _date_bound(text: str, base_dates: dict) -> tuple[Bound | None, tuple[int, int]]:
    """A date condition in `text`, and where it is (to keep its numbers out of the value)."""
    dates = date_parser.find_dates(text)
    # a range: "from D1 to D2", "D1 to D2", "between D1 and D2"
    for a, b in zip(dates, dates[1:]):
        between = text[a.end:b.start]
        if re.fullmatch(r"\s*(?:to|till|until|and|through|thru|-|–|—)\s*", between, re.I):
            return Bound("date", "range", a.date, b.date, text=text[max(0, a.start - 5):b.end].strip()), (a.start, b.end)
    for match in dates:
        before = text[:match.start]
        for words, op in _DATE_OPS:
            found = re.search(rf"\b(?:{words})\b[\s:|,-]*(?:(?:this|the|that)\s+date[\s:|,-]*)?$", before, re.I)
            if found or re.search(rf"\b(?:{words})\b(?:\s+\w+){{0,3}}[\s:|,-]*$", before, re.I):
                bound = Bound("date", op, text=text[max(0, match.start - 30):match.end].strip())
                if op in ("<=", "<"):
                    bound.high = match.date
                else:
                    bound.low = match.date
                return bound, (match.start, match.end)
    # "within 30 days of / from the due date" — counted from another date the document states
    relative = re.search(rf"\bwithin\s+(\d+)\s+days?\s+(?:of|from|after)\s+({_DATE_WORDS}|(?:\d|[A-Za-z]).*)", text, re.I)
    if relative:
        start = None
        named = re.match(_DATE_WORDS, relative.group(2), re.I)
        if named:
            start = base_dates.get(re.sub(r"^the\s+", "", named.group(0).lower()))
        else:
            inside = date_parser.find_dates(relative.group(2))
            start = inside[0].date if inside else None
        if start:
            return (Bound("date", "<=", high=start + timedelta(days=int(relative.group(1))), text=relative.group(0)),
                    relative.span())
    return None, (0, 0)


def _number_bound(text: str) -> tuple[Bound | None, tuple[int, int]]:
    """A number condition with a unit: "0-100 units", "above 300 units", "24 to 48 hours"."""
    lowered = text.lower()
    rng = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*(?P<unit>%|[a-z]{2,12}\b)", lowered)
    if rng and not date_parser.find_dates(text[rng.start():rng.end()]):
        return (Bound("number", "range", Decimal(rng.group(1)), Decimal(rng.group(2)), _unit(rng.group("unit")),
                      text[rng.start():rng.end()]), rng.span())
    between = re.search(r"\bbetween\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)\s*(?P<unit>[a-z]{2,12}\b)", lowered)
    if between:
        return (Bound("number", "range", Decimal(between.group(1)), Decimal(between.group(2)),
                      _unit(between.group("unit")), text[between.start():between.end()]), between.span())
    for words, op in _NUM_OPS:
        found = re.search(rf"\b(?:{words})\s+{_NUMBER_UNIT}", lowered)
        if found and found.group("unit") not in ("rs", "inr", "rupees", "rupee"):
            n, unit = Decimal(found.group("n")), _unit(found.group("unit"))
            if op == "<=" and _STRICT_NUM.match(found.group(0)):
                op = "<"
            bound = Bound("number", op, unit=unit, text=text[found.start():found.end()])
            if op in ("<=", "<"):
                bound.high = n
            else:
                bound.low = n
            return bound, found.span()
    above = re.search(rf"{_NUMBER_UNIT}\s+(?:and|&|or)\s+(?:above|more|over)\b", lowered)
    if above:
        return (Bound("number", ">=", low=Decimal(above.group("n")), unit=_unit(above.group("unit")),
                      text=text[above.start():above.end()]), above.span())
    return None, (0, 0)


def _value(text: str, keep_out: tuple[int, int]) -> tuple[str, Decimal | None, str] | None:
    """(as written, number, kind) — the value a clause states, outside its condition."""
    rest = text[:keep_out[0]] + " " * (keep_out[1] - keep_out[0]) + text[keep_out[1]:]
    for match in date_parser.find_dates(rest):
        rest = rest.replace(match.text, " " * len(match.text))
    if _NONE_VALUE.search(rest):
        return _NONE_VALUE.search(rest).group(0), Decimal(0), "none"
    money = _money(rest)
    if money:
        amount, shown, _currency = money[-1]
        return shown, amount, "amount"
    percent = _PERCENT.search(rest)
    if percent:
        return percent.group(0), Decimal(percent.group(1)), "percent"
    numbers = [n for n in _AMOUNT.findall(rest) if not re.fullmatch(r"(?:19|20)\d\d", n)]
    if numbers:
        return numbers[-1], Decimal(numbers[-1].replace(",", "")), "amount"
    return None


_CONDITION_WORDS = re.compile(r"\b(?:from|to|till|until|by|after|before|on|or|upto|up|within|between|and|than|"
                              r"more|less|above|below|over|under|if|paid|pay|payable)\b", re.I)


def _label(text: str, keep_out: tuple[int, int]) -> str:
    """What the value is: the nearest named field before the condition — "Due Date" in
    "Address: | A - 0001 | Due Date: | 10-JAN-2017 | 1735.00", "Monthly rent" in
    "Monthly rent: Rs. 15,000 from 01-Apr-2026 to ..." (an amount or a bare condition
    word is no name)."""
    head = text[:keep_out[0]] if keep_out[0] > 0 else text
    segments = [seg.strip(" ,-") for seg in re.split(r"[:|]", head) if seg.strip(" ,-")]
    for segment in reversed(segments):
        bare = _CONDITION_WORDS.sub(" ", _AMOUNT.sub(" ", re.sub(r"(?:₹|\bRs\b\.?|\bINR\b)", " ", segment)))
        if re.search(r"[A-Za-z]{2,}", bare):
            return " ".join(segment.split())
    return " ".join(text.split())[:40]


def read_facts(chunks: list[dict]) -> list[Fact]:
    """Every value a document ties to a condition — plus its plain amounts (a fare, a total),
    which a percentage or a rate is applied to."""
    lines, seen = [], set()
    for chunk in sorted(chunks, key=lambda c: (c.get("page_number", 0), str(c.get("chunk_id", "")))):
        for raw in chunk["text"].splitlines():
            line = " ".join(raw.split())
            if line and line.casefold() not in seen:
                seen.add(line.casefold())
                lines.append((line, chunk))
    base_dates = {}
    for line, _ in lines:
        named = re.search(rf"\b({_DATE_WORDS})\b", line, re.I)
        found = date_parser.find_dates(line)
        if named and found:
            base_dates.setdefault(re.sub(r"^the\s+", "", named.group(1).lower()), found[0].date)
    document_per = _PER.search(" ".join(line for line, _ in lines))
    facts: list[Fact] = []
    for line, chunk in lines:
        for clause in _clauses(line):
            bound, span = _date_bound(clause, base_dates)
            if bound is None:
                bound, span = _number_bound(clause)
            value = _value(clause, span) if bound else _value(clause, (0, 0))
            if value is None and not (bound and bound.kind == "date"):
                continue
            # a date condition with no amount of its own ("Last date for payment: 30-Jun-2026",
            # "within 30 days of the due date"): a window the main amount applies in
            shown, number, kind = value if value else ("", None, "window")
            per = _PER.search(clause)
            count = _FOR_COUNT.search(clause)
            fact = Fact(_label(clause, span), shown, number, kind, bound,
                        per=_unit(per.group(1) or per.group(2)) if per else "",
                        count=int(count.group(1)) if count else 0, chunk=chunk, line=clause)
            if bound and bound.kind == "date" and bound.op == "<=" and _DEADLINE.search(clause[:span[0] + 1]) \
                    and not re.search(r"\b(?:paid|pay|payable)\s+(?:by|before|after)\b", clause, re.I):
                fact.deadline = True
            # a slab row under a "Rate per unit" heading is a per-unit rate
            if bound and bound.kind == "number" and not fact.per and document_per and \
                    _unit(document_per.group(1) or document_per.group(2)) == bound.unit:
                fact.per = bound.unit
            if bound is None and (not _BASE_LABEL.search(clause) or kind != "amount"):
                continue            # a plain amount matters only as a base (fare, fee, total...)
            facts.append(fact)
    _borrow_amounts(facts)
    return facts


_DEADLINE = re.compile(r"\b(?:due|last\s+date|pay\s+by|payable\s+by|not\s+later\s+than|deadline)\b", re.I)


def _borrow_amounts(facts: list[Fact]) -> None:
    """A window takes the plain amount it is about: the one sharing its words ("Premium
    due date" -> "Annual Premium: Rs. 18,450"), else the document's first one. With no
    plain amount at all, a window says nothing and is dropped."""
    plain = [f for f in facts if not f.bound and f.kind == "amount" and not f.per]
    for fact in list(facts):
        if fact.kind != "window":
            continue
        words = {w for w in grounding._terms(fact.label) if w.isalpha() and len(w) > 3} - {"date", "period", "last"}
        named = [b for b in plain if words & {w for w in grounding._terms(b.label) if w.isalpha()}]
        base = (named or plain or [None])[0]
        if base is None:
            facts.remove(fact)
            continue
        fact.value_text, fact.value, fact.borrowed = base.value_text, base.value, f"{base.label}: {base.value_text}"


# --------------------------------------------------------------------------- #
# the question
# --------------------------------------------------------------------------- #

_SHORT_YEAR = re.compile(rf"(?<![\w/.-])(\d{{1,2}})(?:st|nd|rd|th)?[\s\-/.]*({_MONTHS})\.?,?[\s\-/.]*'?(\d{{2}})(?![\d/-])",
                         re.I)
_SHORT_YEAR_US = re.compile(rf"(?<![\w/.-])({_MONTHS})\.?[\s\-/.]*(\d{{1,2}})(?:st|nd|rd|th)?,?[\s\-/.]*'?(\d{{2}})(?![\d/-])",
                            re.I)
_MONTH_YEAR = re.compile(rf"\b({_MONTHS})\.?,?\s+(\d{{4}})\b", re.I)
_LATE_BY = re.compile(r"\b(\d+)\s+(day|days|month|months|week|weeks)\s+(?:late|after\s+(?:the\s+)?due(?:\s+date)?|"
                      r"overdue|delay(?:ed)?)\b", re.I)
_EARLY_BY = re.compile(r"\b(\d+)\s+(day|days|week|weeks)\s+(?:early|before\s+(?:the\s+)?due(?:\s+date)?)\b", re.I)
_Q_NUMBER = re.compile(r"(?<![\d.,-])(\d+(?:\.\d+)?)\s*(units?|kwh|hours?|hrs?|days?|months?|years?|km|kms|kg|kgs|"
                       r"nights?|persons?|people|members?|weeks?)\b", re.I)
_SAVE = re.compile(r"\b(?:save|saving|savings|difference|how\s+much\s+(?:more|less|extra)|extra|cheaper|costlier)\b", re.I)
_ASKS = re.compile(r"\b(?:how\s+much|what\s+(?:is|will|would)|which|amount|pay|payable|cost|charge|price|rate|refund|"
                   r"rent|fee|fine|total|get|bill)\b", re.I)
_CASE_WORDS = re.compile(r"\b(?:late|early|on\s+time|overdue|delay(?:ed)?|after\s+(?:the\s+)?due|before\s+(?:the\s+)?due|"
                         r"cancel(?:led|ling)?|in\s+total|altogether)\b", re.I)


@dataclass
class Case:
    kind: str = ""                  # "date" | "number" | "" (said in words: "late", "early")
    value: object = None            # date / Decimal
    span: tuple | None = None       # a month: (first day, last day)
    unit: str = ""
    written: str = ""
    words: str = ""                 # "late" | "early"


def _question_case(question: str, today: date, facts: list[Fact]) -> Case:
    found = date_parser.find_dates(question)
    if found:
        return Case("date", found[0].date, written=found[0].text)
    month = _MONTH_YEAR.search(question)
    if month:
        first = date(int(month.group(2)), date_parser._MONTHS[month.group(1).lower()], 1)
        last = (first.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        return Case("date", first, span=(first, last), written=month.group(0))
    for pattern, day_group, month_group in ((_SHORT_YEAR, 1, 2), (_SHORT_YEAR_US, 2, 1)):
        match = pattern.search(question)
        if match:
            try:
                return Case("date", date(2000 + int(match.group(3)), date_parser._MONTHS[match.group(month_group).lower()],
                                         int(match.group(day_group))), written=match.group(0).strip())
            except ValueError:
                pass
    lowered = question.lower()
    deadline = next((f.bound.high for f in facts if f.deadline), None)
    for pattern, sign in ((_LATE_BY, 1), (_EARLY_BY, -1)):
        match = pattern.search(question)
        if match and deadline:
            n, unit = int(match.group(1)), match.group(2).lower()
            days = n * (7 if unit.startswith("week") else 30 if unit.startswith("month") else 1)
            when = deadline + timedelta(days=sign * days)
            return Case("date", when, written=f"{match.group(0)} ({when.strftime('%d-%b-%Y')})")
    for word, shift in (("today", 0), ("tomorrow", 1), ("yesterday", -1)):
        if re.search(rf"\b{word}\b", lowered):
            return Case("date", today + timedelta(days=shift), written=word)
    number = _Q_NUMBER.search(question)
    if number:
        return Case("number", Decimal(number.group(1)), unit=_unit(number.group(2).replace("people", "persons")),
                    written=number.group(0))
    if re.search(r"\b(?:late|overdue|after\s+(?:the\s+)?due|delay)", lowered):
        return Case(words="late")
    if re.search(r"\b(?:early|on\s+time|before\s+(?:the\s+)?due)\b", lowered):
        return Case(words="early")
    return Case()


def asks(question: str) -> bool:
    """A question that names a case to resolve against the document's conditions: a date,
    a number with a unit, "late"/"early", "in total"... and asks for a value."""
    question = question or ""
    if not _ASKS.search(question):
        return False
    if _CASE_WORDS.search(question) or _Q_NUMBER.search(question) or _MONTH_YEAR.search(question):
        return True
    if _SHORT_YEAR.search(question) or _SHORT_YEAR_US.search(question):
        return True
    if date_parser.find_dates(question):
        return True
    return bool(re.search(r"\b(?:today|tomorrow)\b", question, re.I))


# --------------------------------------------------------------------------- #
# working it out
# --------------------------------------------------------------------------- #

def _fmt(number: Decimal, like: str) -> str:
    """A worked-out number, written like the document's own ("Rs. 25,250", "1735.00")."""
    decimals = 2 if re.search(r"\.\d{2}\b", like) or number != number.to_integral_value() else 0
    value = number.quantize(Decimal("0.01") if decimals else Decimal("1"), rounding=ROUND_HALF_UP)
    if "," in like or "₹" in like or re.search(r"\bRs\b", like):
        text = money_text(value, "INR").lstrip("₹")
        if decimals and "." not in text:
            text += ".00"
    else:
        text = f"{value:.{decimals}f}"
    for mark in ("₹", "Rs. ", "Rs.", "Rs ", "INR "):
        if like.startswith(mark):
            return mark + text
    return text


def _months_between(start: date, end: date) -> int:
    months = (end.year - start.year) * 12 + end.month - start.month
    return months + (1 if end.day > start.day else 0)


def _matches(case: Case, bound: Bound) -> bool:
    if case.span and bound.kind == "date":
        first, last = case.span
        if bound.op == "range":
            return bound.low <= first and last <= bound.high
        return bound.holds(first) and bound.holds(last)
    return bound.holds(case.value)


def _describe(fact: Fact) -> str:
    several_fields = "|" in fact.line
    line = (fact.line[fact.line.find(fact.label):] if several_fields and fact.label and fact.label in fact.line
            else fact.line)
    line = re.sub(r"\s*\|\s*", " ", line).strip()
    if fact.kind == "window" and fact.borrowed:
        line += f" — {fact.borrowed}"
    return line


# words of a question that say what to work out, not what it is about
_OPERATION_WORDS = {qp.stem(w) for w in """
save saving savings saved difference extra more less cheaper costlier rate rates cost costs costing charge charged
cancel cancels cancelled canceling cancelling get got receive refund? late early time unit units hour hours day days
week weeks month months year years night nights total altogether overall whole instead
""".replace("?", "").split()}


def _topic_words(question: str) -> set[str]:
    """What the question is about ("electric", "rent", "fee"): no dates or numbers, no
    words of the operation ("save", "rate", "late")."""
    return {t for t in _topic(question) if not any(c.isdigit() for c in t) and t not in _OPERATION_WORDS}


def _group(facts: list[Fact], question: str) -> list[Fact]:
    """The facts the question is about: those sharing its topic words (fee, rent,
    refund, electricity...), or all of them when it names none."""
    topic = _topic_words(question)
    if not topic:
        return facts
    about = [f for f in facts if any(_close(t, w) for t in topic
                                     for w in grounding._terms(f"{f.label} {f.line} {f.borrowed} "
                                                               f"{f.chunk.get('filename', '')}")
                                     if w.isalpha())]
    if about:
        return about
    # the question's topic is in the document, just not on a condition's line ("my
    # electricity bill" — the bill says "Electricity Duty" elsewhere): all its conditions
    text = " ".join(f.chunk.get("text", "") for f in facts[:1]) + " " + " ".join(f.line for f in facts)
    if any(_close(t, w) for t in topic for w in grounding._terms(text) if w.isalpha()):
        return facts
    return []          # about something this document doesn't mention: not answered from it


def answer(question: str, chunks: list[dict], today: date | None = None) -> Calculation | None:
    today = today or date.today()
    by_document: dict[str, list[dict]] = {}
    for chunk in chunks:
        by_document.setdefault(chunk["document_id"], []).append(chunk)
    results = []
    for group in by_document.values():
        facts = read_facts(group)
        if not any(f.bound or (f.per and f.count) for f in facts):
            continue
        case = _question_case(question, today, facts)
        worked = _work_out(question, case, facts)
        if worked:
            results.append((group[0], worked, facts, case))
    if not results:
        return None
    topic = _topic_words(question)
    if topic and len(results) > 1:          # several documents: the one the question is about
        about = [r for r in results if any(_close(t, w) for t in topic for w in grounding._terms(
            f"{r[0]['filename']} {r[0].get('category', '')} " + " ".join(f.line for f in r[2])) if w.isalpha())]
        results = about or results
    lines = []
    for chunk, (head, used, steps), facts, case in results[:3]:
        name = chunk["filename"]
        lines += [head if len(results) == 1 else f"{name}: {head}"]
        if steps:
            lines += ["", "Worked out: " + steps]
        listed = [f for f in facts if f.bound and (f in used or _related(f, used))]
        if listed:
            lines += ["", f"What {name} says:"]
            for fact in listed[:10]:
                mark = "  ← applies" if fact in used else ""
                lines.append(f"- {_describe(fact)}{mark}")
        lines.append("")
    return Calculation("\n".join(lines).strip(), [r[0] for r in results[:3]], True)


def _related(fact: Fact, used: list[Fact]) -> bool:
    """Conditions of the same kind as the one used (its other tiers), for the listing."""
    return any(u.bound and fact.bound and u.bound.kind == fact.bound.kind and u.bound.unit == fact.bound.unit
               for u in used)


def _base_amount(facts: list[Fact], question: str) -> Fact | None:
    """The plain amount a percentage or a rate applies to: a fare, a fee, the deadline's
    amount — the one sharing the question's words first."""
    plain = [f for f in facts if not f.bound and f.kind == "amount"]
    deadline = [f for f in facts if f.deadline and f.kind == "amount"]
    topic = _topic_words(question)
    for pool in (plain, deadline):
        if pool:
            named = [f for f in pool if topic and any(_close(t, w) for t in topic
                                                      for w in grounding._terms(f.line) if w.isalpha())]
            return (named or pool)[0]
    return None


def _work_out(question: str, case: Case, facts: list[Fact]):
    """(the answer's first line, the facts used, the arithmetic shown) — or None."""
    pool = _group(facts, question)
    if not pool:
        return None
    conditional = [f for f in pool if f.bound]
    deadline = next((f for f in pool if f.deadline), None) or next((f for f in facts if f.deadline), None)

    # "how much in total": a rate for a count ("Rs. 12,500 per month for 24 months")
    if re.search(r"\b(?:in\s+total|total|altogether|overall|whole)\b", question, re.I):
        counted = [f for f in pool if f.per and f.count and f.value]
        if counted and case.kind != "date":
            fact = counted[0]
            total = fact.value * fact.count
            return (f"The total is {_fmt(total, fact.value_text)}.", [fact],
                    f"{fact.value_text} × {fact.count} {fact.per} = {_fmt(total, fact.value_text)}")

    if case.kind == "number":
        rows = [f for f in conditional if f.bound.kind == "number" and f.bound.unit == case.unit]
        if not rows:
            return None
        # a per-unit rate over slabs, and the question asks for the cost (not the rate)
        if all(f.per == case.unit for f in rows) and not re.search(r"\brate\b", question, re.I):
            return _slabs(case, rows)
        fitting = sorted((f for f in rows if f.bound.holds(case.value)), key=lambda f: f.bound.tightness())
        if not fitting:
            return (f"None of the conditions in the document covers {case.written}.", rows, "")
        fact = fitting[0]
        return _with_percent_or_rate(fact, case, facts, question)

    if case.kind == "date":
        rows = [f for f in conditional if f.bound.kind == "date"]
        if not rows:
            return None
        tiers = [f for f in rows if not f.deadline]
        fitting = sorted((f for f in tiers if _matches(case, f.bound)), key=lambda f: f.bound.tightness())
        when = (f"For {case.written}" if case.span else
                f"If it's {case.written}" if re.search(r"\b(?:late|early|before|after)\b", case.written) else
                f"If it's on {case.written}")
        if _SAVE.search(question):
            return _difference(case, rows, deadline, question)
        # an amount stated for that case first; a window that only says "the main amount
        # applies until ..." after it
        stated = [f for f in fitting if f.kind != "window"] or fitting
        if stated:
            fact = stated[0]
            if fact.per and fact.bound.op in (">", ">=") and fact.bound.low is not None:
                return _rate_since(case, fact, deadline or _base_amount(facts, question), when)
            if fact.kind == "window":
                return (f"{when}, the amount is {fact.value_text} ({fact.borrowed.split(':')[0]}) — it is within "
                        f"\"{_describe(fact).split(' — ')[0]}\".", [fact], "")
            return (f"{when}, the amount is {fact.value_text}.", [fact], "")
        if deadline and case.value <= deadline.bound.high:
            return (f"{when}, the amount is {deadline.value_text} (on or before {_written_date(deadline)}, "
                    f"\"{deadline.label}\").", [deadline], "")
        covered = [f.bound.high for f in rows if f.bound.op in ("<=", "<", "range") and f.bound.high]
        if covered and case.value > max(covered):
            last = max(covered)
            return (f"{when}, the document states no amount — the last date it covers is "
                    f"{last.strftime('%d-%b-%Y')}" + (f" (the amount until then: {deadline.value_text})" if deadline else "")
                    + ". It doesn't say what applies after that.", [f for f in rows if f.bound.high == last], "")
        return (f"None of the conditions in the document covers {case.written}.", rows, "")

    if case.words:                          # "late" / "early", with no date
        rows = [f for f in conditional if f.bound.kind == "date"]
        if not rows:
            return None
        wanted = [f for f in rows if not f.deadline and
                  (f.bound.op in (">", ">=") if case.words == "late" else f.bound.op in ("<", "<="))]
        if wanted:
            fact = sorted(wanted, key=lambda f: f.bound.tightness())[0]
            return (f"The amount is {fact.value_text} ({_describe(fact)}).", [fact], "")
        if deadline:
            note = ("the document states no late amount" if case.words == "late" else "no early-payment amount is stated")
            return (f"The amount is {deadline.value_text}; {note}.", [deadline], "")
    return None


def _name(fact: Fact) -> str:
    return fact.borrowed.split(":")[0] if fact.borrowed else fact.label


def _written_date(fact: Fact) -> str:
    found = date_parser.find_dates(fact.line)
    return found[0].text if found else fact.bound.high.strftime("%d-%b-%Y")


def _with_percent_or_rate(fact: Fact, case: Case, facts: list[Fact], question: str):
    if fact.kind == "none":
        return (f"For {case.written}: {fact.value_text}.", [fact], "")
    if fact.kind == "percent":
        base = _base_amount(facts, question)
        if base and base.value:
            worked = base.value * fact.value / Decimal(100)
            return (f"For {case.written}: {fact.value_text} — {_fmt(worked, base.value_text)}.", [fact, base],
                    f"{fact.value_text} of {base.value_text} ({base.label}) = {_fmt(worked, base.value_text)}")
        return (f"For {case.written}: {fact.value_text}.", [fact], "")
    if fact.per and fact.per == case.unit and not re.search(r"\brate\b", question, re.I):
        worked = fact.value * case.value
        return (f"For {case.written}: {_fmt(worked, fact.value_text)}.", [fact],
                f"{case.value.normalize():f} {case.unit} × {fact.value_text} = {_fmt(worked, fact.value_text)}")
    return (f"For {case.written}: {fact.value_text}.", [fact], "")


def _slabs(case: Case, rows: list[Fact]):
    """The cost of `case.value` units charged slab by slab, each slab at its own rate."""
    ordered = sorted(rows, key=lambda f: _ordinal(f.bound.low if f.bound.low is not None else Decimal(0)))
    remaining, previous_top, total, steps, used = case.value, Decimal(0), Decimal(0), [], []
    for fact in ordered:
        bound = fact.bound
        top = bound.high if bound.op in ("range", "<=", "<") else None
        if top is None:                       # "above 300 units": everything left
            units = remaining
        else:
            width = top - previous_top
            units = min(remaining, width)
            previous_top = top
        if units <= 0:
            continue
        total += units * fact.value
        steps.append(f"{units.normalize():f} × {fact.value_text}")
        used.append(fact)
        remaining -= units
        if remaining <= 0:
            break
    if remaining > 0 or not used:
        return (f"The document's slabs don't cover {case.written}.", rows, "")
    like = used[0].value_text
    return (f"For {case.written}: {_fmt(total, like)} (charged slab by slab, as the document's slabs read).", used,
            " + ".join(steps) + f" = {_fmt(total, like)}")


def _rate_since(case: Case, fact: Fact, base: Fact | None, when: str):
    """A per-day / per-month charge after a date, on top of the base amount."""
    start = fact.bound.low + (timedelta(days=0) if fact.bound.op == ">=" else timedelta(days=0))
    if fact.per == "days":
        count = (case.value - start).days + (1 if fact.bound.op == ">=" else 0)
    elif fact.per == "weeks":
        count = -(-(case.value - start).days // 7)
    elif fact.per == "months":
        count = _months_between(start, case.value)
    else:
        return (f"{when}, the charge is {fact.value_text} {fact.per and 'per ' + fact.per.rstrip('s')}.", [fact], "")
    extra = fact.value * count
    if base and base.value is not None:
        total = base.value + extra
        return (f"{when}, the amount is {_fmt(total, base.value_text)}.", [fact, base],
                f"{base.value_text} ({_name(base)}) + {count} {fact.per} × {fact.value_text} = "
                f"{_fmt(total, base.value_text)}")
    return (f"{when}, the charge is {_fmt(extra, fact.value_text)}.", [fact],
            f"{count} {fact.per} × {fact.value_text} = {_fmt(extra, fact.value_text)}")


def _difference(case: Case, rows: list[Fact], deadline: Fact | None, question: str):
    """ "How much would I save / pay extra" — between the case and the normal amount."""
    tiers = [f for f in rows if not f.deadline]
    fitting = sorted((f for f in tiers if _matches(case, f.bound)), key=lambda f: f.bound.tightness())
    chosen = fitting[0] if fitting else deadline
    if not chosen or not deadline or chosen.value is None or deadline.value is None:
        return None
    difference = deadline.value - chosen.value
    word = "save" if difference > 0 else "pay extra"
    return (f"If it's on {case.written}, you {word} {_fmt(abs(difference), deadline.value_text)} "
            f"({chosen.value_text} instead of {deadline.value_text}).", [chosen, deadline],
            f"{deadline.value_text} − {chosen.value_text} = {_fmt(difference, deadline.value_text)}")
