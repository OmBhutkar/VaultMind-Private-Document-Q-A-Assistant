"""
Document calculations asked in plain chat — "How much total money is due?", "Add all
pending bills", "How much do I need to pay?", "What is the total outstanding amount?"
(query_processing.wants_calculation). Worked out in code, never by the LLM:

    calculate(question, chunks, today=None) -> Calculation

1. Every money line of the documents is read, once (chunks overlap, so a line can
   repeat): a table row ("Electricity — Amount: ₹1,200; Status: Pending; Due Date:
   15-Oct-2026", as text_processing stores it), a field ("Total Amount Payable: Rs.
   1,200.00") or a plain line ("Grocery ₹2,500 pending"). Amounts need a currency
   (₹, Rs., INR, /-, $, €, £) or an amount-like label ("Amount: 1200"). What isn't
   money owed or spent is skipped: sum insured, cover, IDV, limits, deposits,
   discounts, refunds, MRP, per-unit rates.
2. Each document is read the way it is laid out:
     * a list of amounts with statuses (a bills table): its items are the records,
       and its own "Total ..." line is used only to check the sum;
     * one bill (charges, taxes, then "Total Amount Payable"): the payable total is
       the record — its parts are not counted again;
     * anything else: each amount line is a record.
3. Status per record: paid / pending / overdue, from its own Status column or words
   ("Paid", "Unpaid", "Balance due", "due on or before ..."); a pending one whose due
   date has passed is overdue; one that says nothing has NO status and is never
   assumed pending.
4. The question picks the records: due / pending / outstanding / owe / need to pay ->
   pending + overdue; overdue -> overdue; paid -> paid; spent / expenses -> paid and
   unstated; otherwise all. Words naming what it's about ("electricity", "insurance")
   or a month ("for October") narrow it down.
5. The same bill found twice (a bills list and the bill itself: same amount and due
   date, or same amount and name) is counted once, and the answer says so.
6. Added with Decimal, per currency (rupees and dollars are never added together),
   then checked: the shown amounts are added again from their own text, and compared
   with the document's own total when it has one.

The answer is a short breakdown and the total; nothing is counted that isn't written
in the documents, and what was left out is said ("Not counted: Internet ₹800 — paid").

Besides a total, the same records answer (operation()):
    split        "how much have I paid, and how much is still pending?"
    max / min    "what is the highest bill?", "lowest expense"
    average      "average bill", "average monthly expense" (per month that has dated amounts)
    percent      "what percentage of the premium has been paid?"
    difference   "difference between the billed and the paid amount", "remaining balance
                 after partial payments", "compare the electricity and grocery bills"
    group        "total by month / category / document / status"
and every one is checked the same way: Decimal, per currency, the shown amounts added
again from their own text, group totals against the overall total. When the question
doesn't say which two amounts to compare, it is asked back instead of guessed.

An amount that can't be read for sure is never counted silently (_doubt): digits OCR
may have misread ("₹1,2O0"), a grouping no currency uses ("12,50"), a minus sign
("-₹200"). Neither is a cancelled / void record. A single bill that records partial
payments but no balance is billed − paid; one that states its balance uses it as
written (never subtracted twice) and the sum is checked against it.
"""

from __future__ import annotations

import calendar
import logging
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from alerts import date_parser
from modules import grounding
from modules import query_processing as qp

logger = logging.getLogger("calculate")

# Bump when what a calculation counts or how it is answered changes (answer_cache key).
VERSION = "3"   # 3: zero-amount lines and dates' years no longer misread a bill; months say what they left out

_NUMBER = r"\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?"
_MONEY = re.compile(
    rf"(?P<cur>₹|(?<![A-Za-z])rs\.?(?![A-Za-z])|(?<![A-Za-z])inr(?![A-Za-z])|rupees?|us\$|\$|usd|€|eur|£|gbp)"
    rf"\s*(?P<num>{_NUMBER})(?:\s*/-)?"
    # never the year of a date: in "<label> by <dd-Mon-yyyy> Rs. <amount>" the yyyy is not "yyyy Rs."
    rf"|(?<![\d.,\-/])(?P<num2>{_NUMBER})\s*(?P<cur2>/-|rupees|(?<![A-Za-z])rs\.?(?![A-Za-z])|inr|usd|eur|gbp)",
    re.I)
_PLAIN_NUMBER = re.compile(rf"^\s*(?P<num>{_NUMBER})\s*(?:/-)?\s*$")
_CURRENCY = {"₹": "INR", "rs": "INR", "rs.": "INR", "inr": "INR", "rupee": "INR", "rupees": "INR", "/-": "INR",
             "$": "USD", "us$": "USD", "usd": "USD", "€": "EUR", "eur": "EUR", "£": "GBP", "gbp": "GBP"}
_SYMBOL = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£", "": ""}

_AMOUNT_LABEL = re.compile(r"\b(?:amount|amt|price|cost|total|fee|fees|charges?|premium|emi|rent|bill|payable|due|"
                           r"balance|paid|outstanding|fare|dues)\b", re.I)
_NOT_MONEY_OWED = re.compile(r"\b(?:sum\s+insured|insured\s+(?:value|amount|sum)|cover(?:age)?|idv|limit|deposit|"
                             r"discount|rebate|savings?|refund|cashback|mrp|rate|per\s+unit|units?|reading|"
                             r"consumption|interest)\b", re.I)
_TOTAL = re.compile(r"\b(?:sub[\s-]?total|grand\s+total|total|net\s+(?:amount|payable|total|due)|amount\s+(?:payable|due)|"
                    r"balance\s+(?:due|payable|amount)|payable\s+amount|bill\s+amount|outstanding\s+amount)\b", re.I)
# which "total" line is a bill's own payable amount, best first
_TOTAL_RANK = [re.compile(p, re.I) for p in (
    r"\b(?:payable|balance\s+due|net\s+due|outstanding|amount\s+due|total\s+due)\b",
    r"\bgrand\s+total\b|\bnet\s+(?:amount|total)\b",
    r"\b(?:total\s+amount|bill\s+amount|amount)\b",
    r"\btotal\b",
    r"\bsub[\s-]?total\b",
)]

_STATUS_HEADER = re.compile(r"\b(?:status|paid|payment)\b", re.I)
_DUE_DATE = re.compile(r"\bdue\s+(?:date|by)\b|\blast\s+date\b|\bpay\s+by\b", re.I)
_PENDING_FIRST = re.compile(r"\b(?:un\s?paid|not\s+(?:yet\s+)?paid|to\s+be\s+paid|yet\s+to\s+(?:be\s+)?pa(?:y|id))\b", re.I)
_OVERDUE = re.compile(r"\b(?:overdue|past\s+due)\b", re.I)
_PAID = re.compile(r"\b(?:paid|received|settled|cleared|completed|successful|done)\b", re.I)
_PENDING = re.compile(r"\b(?:pending|outstanding|due|dues|payable|balance|remaining|awaiting)\b", re.I)
# a document that says it has been paid (not "last payment" / "previous bill paid")
_DOCUMENT_PAID = re.compile(r"\b(?:payment\s+(?:status\s*[:\-]?\s*)?(?:received|successful|completed|done|confirmed)|"
                            r"(?:payment\s+)?status\s*[:\-]\s*paid|paid\s+(?:on|via|by|through|in\s+full)|"
                            r"thank\s+you\s+for\s+(?:your\s+)?payment|payment\s+receipt)\b", re.I)
_EARLIER = re.compile(r"\b(?:last|previous|prior|earlier|old)\b", re.I)
_CANCELLED = re.compile(r"\b(?:cancell?ed|void(?:ed)?|reversed|written\s+off)\b", re.I)
_DOCUMENT_CANCELLED = re.compile(r"\bstatus\s*[:\-]\s*(?:cancell?ed|void)\b|"
                                 r"\b(?:invoice|bill|order)\s+(?:is\s+|has\s+been\s+|was\s+)?cancell?ed\b", re.I)
# a payment made against the bill it is on ("Amount Paid: ₹4,000", "Payment received: ₹2,000")
_PAYMENT = re.compile(r"\b(?:amount\s+paid|paid\s+amount|payments?\s+(?:made|received|done)|"
                      r"(?:advance|partial|part|instal?ment)\s+(?:payment|paid)|amount\s+received|"
                      r"payment\s+(?:no\.?\s*)?\d+)\b", re.I)
# a total that is what is LEFT to pay, not what was billed
_BALANCE = re.compile(r"\b(?:balance|outstanding|remaining|amount\s+due|net\s+due|total\s+due|due\s+amount)\b", re.I)
_SUBTOTAL = re.compile(r"\bsub[\s-]?total\b|\btaxable\s+(?:value|amount)\b", re.I)
_TAX = re.compile(r"\b(?:[csiu]gst|gst|tax|vat|cess)\b", re.I)
_DISCOUNT = re.compile(r"\b(?:discount|rebate)\b", re.I)
_QUANTITY_HEADER = re.compile(r"\b(?:qty|quantity|nos?)\b", re.I)
_UNIT_PRICE_HEADER = re.compile(r"\b(?:rate|unit\s+price|price)\b", re.I)
_QUANTITY_BEFORE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:x|×|\*|@)\s*$", re.I)
_ATTACHED_MINUS = re.compile(r"(?:^|[\s:(=])[-−]$")

# Words of a question that say WHAT to add up, not what it is about.
_CALC_WORDS = {qp.stem(w) for w in """
how much many total totals sum add adding added up all every each pending due dues paid pay paying payment payments
need needs have has had must should got owe owed owing unpaid overdue outstanding remaining left balance calculate
compute tally money amount amounts bill bills spent spend spending expense expenses expenditure cost costs value
rupees rupee rs inr now today currently still yet far overall altogether together entire whole net grand so till
until please tell show give find what which is are was were do does did will would can could my me i the a an of
in for to on at by this that these those it them there their our we you your from with and or not much more
document documents file files pdf records record list listed item items charges fees price
if according accordingly as per will would at on before after late early due date dates time
invoice invoices billed highest lowest largest smallest biggest maximum minimum max min cheapest costliest
average avg mean percentage percent share portion difference compare comparison versus vs minus between
monthly month months category categories group grouped wise status split since range excluding exclude
except without cancelled canceled duplicate duplicates ones one recalculate next last previous week year
expensive least most partial partly part still two both
explain explained explanation elaborate clarify breakdown break down detail details detailed working workings
steps step calculation calculated reason why
""".split()}


@dataclass
class Record:
    label: str
    amount: Decimal
    shown: str                  # the amount as the document writes it
    currency: str               # "INR", "USD", "EUR", "GBP" or "" (not stated)
    status: str | None          # "paid" | "pending" | "overdue" | None (the document doesn't say)
    due: object | None          # date_parser.DateMatch
    total: bool                 # a "Total ..." line, not an item
    chunk: dict = field(repr=False, default_factory=dict)
    line: str = ""
    whole_document: bool = False    # a bill's own payable total, named after the document
    title: str = ""                 # the document's heading, when the record stands for the document
    doubt: str = ""                 # why the amount can't be trusted as read ("" = it can)
    worked: str = ""                # how the amount was worked out, when it isn't written as one
    billed: Decimal | None = None   # one bill: what it billed (None = not stated)
    paid_part: Decimal = Decimal(0)  # one bill: what its own payment lines say was paid
    balance_only: bool = False      # one bill that states only what is left to pay, not what it billed


@dataclass
class Calculation:
    answer: str
    chunks: list[dict]          # where the counted amounts are (for sources)
    found: bool                 # any money at all was found


# --------------------------------------------------------------------------- #
# reading the documents
# --------------------------------------------------------------------------- #

def _currency(word: str | None) -> str:
    return _CURRENCY.get((word or "").strip().lower(), "")


def _money(text: str) -> list[tuple[Decimal, str, str]]:
    """(amount, as written, currency) for each money amount in `text`."""
    found = []
    for match in _MONEY.finditer(text):
        number = match.group("num") or match.group("num2")
        found.append((Decimal(number.replace(",", "")), match.group(0).strip(), _currency(match.group("cur")
                                                                                          or match.group("cur2"))))
    return found


def _status(text: str) -> str | None:
    text = _DUE_DATE.sub(" ", text)
    if _CANCELLED.search(text):         # never owed, never spent: left out of every sum
        return "cancelled"
    if _PENDING_FIRST.search(text):
        return "pending"
    if _OVERDUE.search(text):
        return "overdue"
    if _PAID.search(text):
        return "paid"
    if _PENDING.search(text):
        return "pending"
    return None


def _status_value(header: str, value: str) -> str | None:
    """A Status / Paid column: "Pending", "Paid", or Yes / No under "Paid"."""
    plain = value.strip().lower().rstrip(".")
    if re.search(r"\bpaid\b", header, re.I) and plain in {"yes", "y", "✓", "✔"}:
        return "paid"
    if re.search(r"\bpaid\b", header, re.I) and plain in {"no", "n", "✗", "✘"}:
        return "pending"
    return _status(value)


def _clean_label(label: str) -> str:
    label = re.sub(r"^\s*(?:\d{1,3}[.)]\s*|[-*•]\s*)", "", label)
    label = _MONEY.sub(" ", label)
    label = re.sub(r"\b(?:pending|unpaid|paid|overdue|outstanding)\b", " ", label, flags=re.I)
    return " ".join(label.split()).strip(" :;,.-–—|") or "Amount"


def _document_label(filename: str) -> str:
    """ "electricity_bill_oct.pdf" -> "Electricity bill oct" """
    stem = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", filename)
    words = " ".join(re.split(r"[_\-\s]+", stem)).strip()
    return (words[:1].upper() + words[1:]) if words else filename


_GENERIC_LABEL = {qp.stem(w) for w in "amount amounts total paid payable bill net grand due balance fee fees sum "
                  "value price cost charges payment".split()}


def _named(record: "Record") -> "Record":
    """ "Amount Paid: ₹800" says nothing about WHAT was paid: the document's name does."""
    words = {qp.stem(t) for t in qp.tokenize(record.label) if t.isalpha()}
    if not words or words <= _GENERIC_LABEL:
        record.label = _document_label(record.chunk.get("filename", "")) or record.label
        record.whole_document = True
    return record


def _first_date(text: str):
    found = date_parser.find_dates(text)
    return found[0] if found else None


def _grouping_ok(number: str) -> bool:
    """ "1,200", "12,500", "1,50,000" are how amounts are grouped; "12,50" is not (a
    decimal comma? a lost digit?)."""
    groups = number.split(".")[0].split(",")
    if len(groups) == 1:
        return True
    middle = groups[1:-1]
    return len(groups[-1]) == 3 and (all(len(g) == 2 for g in middle) or all(len(g) == 3 for g in middle))


def _doubt(record: Record) -> str:
    """Why `record`'s amount can't be taken as read: what OCR may have got wrong
    around it on its own line, or a minus sign. "" when it reads cleanly."""
    line = " ".join(record.line.split())
    whole = re.search(rf"(?<![\d,.]){re.escape(record.shown)}(?!\d)", line)   # not inside a longer number
    at = whole.start() if whole else line.find(record.shown)
    if at < 0:
        return ""
    before, after = line[:at], line[at + len(record.shown):]
    number = re.search(r"\d[\d,]*(?:\.\d+)?", record.shown)
    if re.match(r"[,.]\d|[OoIl|]*\d|[OoIl|]+(?![A-Za-z])", after) or \
            (record.shown[:1].isdigit() and re.search(r"[\dOoIl|][,.]?$", before)):
        return "some of its digits are unclear"
    if number and not _grouping_ok(number.group(0)):
        return "its digits are grouped unusually"
    if _ATTACHED_MINUS.search(before):
        return "it is written as a negative amount"
    return ""


def _plain_amount(label: str, value: str) -> list[tuple[Decimal, str, str]]:
    """ "Amount: 1200" — a bare number counts only under an amount-like label, and
    never when it is a year ("Monthly bill: 2026")."""
    match = _PLAIN_NUMBER.match(value)
    if not match or not _AMOUNT_LABEL.search(label):
        return []
    number = match.group("num")
    if re.fullmatch(r"(?:19|20)\d\d", number):
        return []
    return [(Decimal(number.replace(",", "")), value.strip(), "")]


def _records_in_line(line: str, chunk: dict) -> list[Record]:
    """The money records one stored line holds."""
    out: list[Record] = []
    flat = " ".join(line.split())
    if " — " in flat:                                   # a table row: "Row — Header: value; ..."
        row, _, rest = flat.partition(" — ")
        pairs = [p.partition(":") for p in rest.split("; ")]
        pairs = [(h.strip(), v.strip()) for h, sep, v in pairs if sep]
        status = next((_status_value(h, v) for h, v in pairs if _STATUS_HEADER.search(h) and not _money(v)), None)
        due = next((_first_date(v) for h, v in pairs if re.search(r"date|due", h, re.I) and _first_date(v)), None)
        money_pairs = []
        for header, value in pairs:
            if _NOT_MONEY_OWED.search(header):
                continue
            amounts = _money(value) or _plain_amount(header, value)
            if amounts:
                money_pairs.append((header, amounts[0]))
        quantity = next((Decimal(v.replace(",", "")) for h, v in pairs
                         if _QUANTITY_HEADER.search(h) and re.fullmatch(r"\d[\d,]*(?:\.\d+)?", v)), None)
        unit = next(((h, m) for h, m in money_pairs if _UNIT_PRICE_HEADER.search(h)), None)
        line_total = next(((h, m) for h, m in money_pairs if not _UNIT_PRICE_HEADER.search(h)), None)
        doubt = ""
        if quantity is not None and unit and line_total:   # "Qty: 2; Price: ₹10; Amount: ₹20": the amount, once
            money_pairs = [p for p in money_pairs if p != unit]
            if quantity * unit[1][0] != line_total[1][0]:
                doubt = f"{quantity.normalize():f} × {unit[1][1]} doesn't come to {line_total[1][1]}"
        for header, (amount, shown, currency) in money_pairs:
            own = _status(header) if len(money_pairs) > 1 else None   # "Paid: ₹500; Balance due: ₹700"
            label = _clean_label(row) + (f" ({header})" if len(money_pairs) > 1 else "")
            out.append(Record(label, amount, shown, currency, own or status, due, False, chunk, flat, doubt=doubt))
        return out

    label, colon, value = flat.partition(": ")
    if colon and len(label.split()) <= 7 and not _money(label):   # a field: "Label: value"
        if _NOT_MONEY_OWED.search(label):
            return []
        amounts = _money(value) or _plain_amount(label, value)
        if not amounts:
            return []
        amount, shown, currency = amounts[0]
        total = bool(_TOTAL.search(label))
        worked = doubt = ""
        times = None if total or shown not in value else _QUANTITY_BEFORE.search(value[:value.find(shown)])
        if times:                               # "Pen: 2 x ₹10 = ₹20"
            amount, shown, worked, doubt = _quantity(times, amounts)
        # a total keeps its own words ("Total pending"): they say what it is the total of
        return [Record(" ".join(label.split()) if total else _clean_label(label), amount, shown, currency,
                       _status(f"{label} {value}"), _first_date(value), total, chunk, flat,
                       doubt=doubt, worked=worked)]

    amounts = _money(flat)                                          # a plain line: "Grocery ₹2,500 pending"
    if not amounts or _NOT_MONEY_OWED.search(flat):
        return []
    amount, shown, currency = amounts[0]
    before = flat[:flat.find(shown)] if shown in flat else flat
    total = bool(_TOTAL.search(before))
    label = " ".join(before.split()).strip(" :;,.-–—|") if total and before.strip() else _clean_label(before or flat)
    worked = doubt = ""
    times = None if total else _QUANTITY_BEFORE.search(before)
    if times:
        label = _clean_label(before[:times.start()] or flat)
        amount, shown, worked, doubt = _quantity(times, amounts)
    return [Record(label, amount, shown, currency, _status(flat), _first_date(flat), total, chunk, flat,
                   doubt=doubt, worked=worked)]


def _quantity(times: re.Match, amounts: list[tuple[Decimal, str, str]]) -> tuple[Decimal, str, str, str]:
    """ "2 x ₹10 = ₹20" / "2 x ₹10": (amount, as shown, how it was worked out, doubt) — the
    line's own amount when it writes one (checked against quantity × price), else
    quantity × price."""
    quantity = Decimal(times.group(1))
    amount, shown, currency = amounts[0]
    if len(amounts) > 1 and amounts[-1][2] == currency:
        doubt = "" if quantity * amount == amounts[-1][0] else f"{times.group(1)} × {shown} doesn't come to {amounts[-1][1]}"
        return amounts[-1][0], amounts[-1][1], "", doubt
    worked_out = quantity * amount
    return worked_out, money_text(worked_out, currency), f"{times.group(1)} × {shown}", ""


def _lines(chunks: list[dict]) -> list[tuple[str, dict]]:
    """Each distinct line of one document, in reading order, with its chunk."""
    seen, out = set(), []
    for chunk in sorted(chunks, key=lambda c: (c.get("page_number", 0), str(c.get("chunk_id", "")))):
        for raw in chunk["text"].splitlines():
            key = " ".join(raw.split()).casefold()
            if len(key) < 3 or key in seen:
                continue
            seen.add(key)
            out.append((raw.strip(), chunk))
    keys = [" ".join(line.split()).casefold() for line, _ in out]
    return [item for i, (item, key) in enumerate(zip(out, keys))
            if not any(key != other and key in other for other in keys[max(0, i - 12):i + 13])]


@dataclass
class _Document:
    name: str
    records: list[Record]       # what this document contributes
    totals: list[Record]        # its own "Total ..." lines (to check a list's sum)
    layout: str                 # "list" | "bill" | "lines"
    parts: list = field(default_factory=list)   # a bill's own items / charges
    checks: list = field(default_factory=list)  # what the bill's own figures confirm ("✓ ...")


def _total_rank(record: Record) -> int:
    """How surely a "total" line is the bill's payable amount: 0 is surest."""
    return next((i for i, pattern in enumerate(_TOTAL_RANK) if pattern.search(record.label)), len(_TOTAL_RANK))


def _is_payment(record: Record) -> bool:
    return record.status == "paid" and bool(_PAYMENT.search(record.line)) and not _EARLIER.search(record.line)


def _labelled(lines: list[tuple[str, dict]], pattern: re.Pattern) -> list[tuple[str, Decimal, str, str]]:
    """(label, amount, as written, currency) of each "Label: amount" line whose label
    matches — read directly, so figures the bill sum skips (a discount) are there too."""
    found = []
    for line, _ in lines:
        flat = " ".join(line.split())
        amounts = _money(flat)
        if not amounts:
            continue
        label = flat[:flat.find(amounts[0][1])].strip(" :;,.-–—|")
        if label and pattern.search(label) and len(label.split()) <= 6:
            found.append((label, *amounts[0]))
    return found


def _bill_checks(lines, billed: Record | None, payments: list[Record], balance: Record | None) -> list[str]:
    """What a single bill's own figures confirm: sub-total + taxes − discount = total,
    and total − payments = the balance it states. Said only when they agree; a bill
    with other charges in between is not second-guessed."""
    checks = []
    if billed is not None:
        subtotal = [f for f in _labelled(lines, _SUBTOTAL) if f[3] == billed.currency]
        taxes = [f for f in _labelled(lines, _TAX) if f[3] == billed.currency and not _TOTAL.search(f[0])]
        discounts = [f for f in _labelled(lines, _DISCOUNT) if f[3] == billed.currency]
        if len(subtotal) == 1 and (taxes or discounts):
            worked = subtotal[0][1] + sum((t[1] for t in taxes), Decimal(0)) - sum((d[1] for d in discounts), Decimal(0))
            if worked == billed.amount:
                checks.append("✓ " + " + ".join([f"{subtotal[0][0]} {subtotal[0][2]}"] + [f"{t[0]} {t[2]}" for t in taxes])
                              + "".join(f" − {d[0]} {d[2]}" for d in discounts)
                              + f" = {billed.label} {billed.shown}, as the bill says.")
    if billed is not None and balance is not None and payments:
        paid = sum((p.amount for p in payments), Decimal(0))
        if billed.amount - paid == balance.amount:
            checks.append(f"✓ {billed.label} {billed.shown} − paid "
                          + " − ".join(p.shown for p in payments) + f" = {balance.label} {balance.shown}, as the bill says.")
        else:
            checks.append(f"Note: {billed.label} {billed.shown} − paid " + " − ".join(p.shown for p in payments)
                          + f" = {money_text(billed.amount - paid, billed.currency)}, but the bill says "
                          f"{balance.label} {balance.shown} — worth checking.")
    return checks


def _read_document(chunks: list[dict], today: date) -> _Document:
    parts: list[Record] = []
    checks: list[str] = []
    lines = _lines(chunks)
    records = [r for line, chunk in lines for r in _records_in_line(line, chunk)]
    records = [r if r.total else _named(r) for r in records]
    for record in records:
        record.doubt = record.doubt or ("" if record.worked else _doubt(record))
    items = [r for r in records if not r.total]
    totals = [r for r in records if r.total]
    name = chunks[0]["filename"]
    # a line whose amount is 0.00 says there is nothing there: it never makes one bill look
    # like a list of bills
    with_status = [r for r in items if r.status and r.amount != 0]
    # a bill's own payment lines ("Payment received: ₹2,000" twice) don't make it a list of bills
    payments_only = bool(with_status) and all(_is_payment(r) for r in with_status) \
        and any(_status(t.label) != "paid" for t in totals)
    if len(with_status) >= 2 and not payments_only:
        layout, counted = "list", items
    elif totals:
        layout = "bill"
        best = min(reversed(totals), key=_total_rank)      # the best kind of total; of those, the last
        payments = [r for r in items if _is_payment(r) and r.currency == best.currency]
        # "Payment received: ₹2,000" is one payment against the bill, not the bill paid in full
        payment_lines = {" ".join(p.line.split()).casefold() for p in payments}
        paid = any(_DOCUMENT_PAID.search(line) and not _EARLIER.search(line)
                   and " ".join(line.split()).casefold() not in payment_lines for line, _ in lines)
        cancelled = any(_DOCUMENT_CANCELLED.search(line) for line, _ in lines)
        due = best.due or next((_first_date(line) for line, _ in lines if _DUE_DATE.search(line)
                                and _first_date(line)), None)
        balance = best if _BALANCE.search(best.label) else None
        billed = best if balance is None else next(
            (t for t in sorted(reversed(totals), key=_total_rank)
             if not _BALANCE.search(t.label) and not _SUBTOTAL.search(t.label) and t.currency == best.currency), None)
        checks = _bill_checks(lines, billed, payments, balance)
        status = "cancelled" if cancelled else "paid" if paid else (best.status or "pending")
        record = Record(_document_label(name), best.amount, best.shown, best.currency,
                        status, due, False, best.chunk, best.line, doubt=best.doubt)
        paid_sum = sum((p.amount for p in payments), Decimal(0))
        record.billed, record.paid_part = (billed.amount if billed else None), paid_sum
        record.balance_only = balance is not None and billed is None
        if balance is None and payments and status not in ("paid", "cancelled"):
            # partial payments and no balance written: what is left is billed − paid
            if paid_sum >= best.amount:
                record.status = "paid"
            else:
                record.amount = best.amount - paid_sum
                record.shown = money_text(record.amount, best.currency)
                record.worked = f"{best.label} {best.shown} − paid " + " − ".join(p.shown for p in payments)
            record.doubt = record.doubt or next((p.doubt for p in payments if p.doubt), "")
        elif balance is None and not payments:
            record.paid_part = best.amount if status == "paid" else Decimal(0)
        elif billed is not None and not payments:      # "Total ₹10,000 ... Balance due ₹6,000"
            record.paid_part = billed.amount - best.amount
        record.whole_document = True
        counted, totals = [record], []
        parts = [r for r in items if r.status is None]
    else:
        layout, counted = "lines", items
    # the same row twice in one document (a repeated table) is one record — not two rows
    # that only share a name and an amount (August's rent and September's)
    unique, keys = [], set()
    for record in counted:
        dated = _date_of(record)
        key = (record.label.casefold(), record.amount, record.status, dated.date if dated else None)
        if key not in keys:
            keys.add(key)
            unique.append(record)
    heading = next((" ".join(line.split()) for line, _ in lines), "")
    for record in unique:
        if record.status == "pending" and record.due and record.due.date < today:
            record.status = "overdue"
        if layout != "list":            # one bill / one premium: what the document is about is its heading
            record.title = heading
    return _Document(name, unique, totals, layout, parts, checks)


# --------------------------------------------------------------------------- #
# the question
# --------------------------------------------------------------------------- #

def _wanted(question: str) -> tuple[set, str]:
    """(the statuses asked about, how the total is called)."""
    q = question.lower()
    if re.search(r"\b(?:overdue|past\s+due)\b", q):
        return {"overdue"}, "Total overdue"
    if re.search(r"\b(?:due|dues|pending|outstanding|owe|owed|owing|unpaid|not\s+(?:yet\s+)?paid|payable|remaining|"
                 r"left\s+to\s+pay|yet\s+to\s+pay|(?:need|needs|have|has|must|should|got)\s+to\s+pay|to\s+be\s+paid)\b", q) \
            or re.search("बकाया|देना|देने|बाकी|थकबाकी|भरायचे|द्यायचे", question):
        return {"pending", "overdue"}, "Total due"
    if re.search(r"\b(?:spent|spend|spending|expenses?|expenditure)\b", q) or re.search("खर्च", question):
        return {"paid", None}, "Total spent"
    if re.search(r"\b(?:paid|did\s+i\s+pay|have\s+i\s+paid|payments?\s+made)\b", q) \
            or re.search("चुकाया|भुगतान किया|भरले|दिले", question):
        return {"paid"}, "Total paid"
    return {"paid", "pending", "overdue", None}, "Total"


_OP_PERCENT = re.compile(r"\bpercent(?:age)?\b|%|\bwhat\s+(?:share|portion|fraction|proportion)\b", re.I)
_OP_AVERAGE = re.compile(r"\b(?:average|avg|mean)\b", re.I)
_OP_DIFFERENCE = re.compile(r"\bdifference\b|\bcompare\b|\bcomparison\b|\bversus\b|\bvs\b\.?|\bminus\b|"
                            r"\bremaining\s+balance\b|\bbalance\s+(?:after|left)\b|\bafter\s+(?:the\s+|my\s+)?"
                            r"(?:partial\s+|part\s+)?payments?\b", re.I)
_OP_MAX = re.compile(r"\b(?:highest|largest|biggest|maximum|max|costliest|most\s+expensive)\b", re.I)
_OP_MIN = re.compile(r"\b(?:lowest|smallest|minimum|min|cheapest|least\s+expensive)\b", re.I)
_OP_GROUP = re.compile(r"\b(?:by|per|each|for\s+each|grouped\s+by|group\s+by)\s+(?P<by>month|category|document|file|status)\b|"
                       r"\b(?P<wise>month|category|document|file|status)[-\s]?wise\b", re.I)
_ASKS_PAID = re.compile(r"\bpaid\b|\bdid\s+i\s+pay\b|\bpayments?\s+made\b", re.I)
_ASKS_DUE = re.compile(r"\b(?:pending|due|dues|outstanding|unpaid|remaining|left|owe|owed|still\s+to\s+pay|"
                       r"to\s+be\s+paid|yet\s+to\s+pay)\b", re.I)
_MONTHLY = re.compile(r"\b(?:monthly|per\s+month|a\s+month|each\s+month|every\s+month|month[-\s]?wise|by\s+month)\b", re.I)
_EXCLUDING = re.compile(r"\b(?:excluding|exclude|except(?:\s+for)?|without|other\s+than|apart\s+from|leaving\s+out)\s+"
                        r"(?:the\s+|my\s+)?(?P<what>[^,.?;]+)", re.I)
# exclusions every sum makes anyway (cancelled, duplicates, already paid when asking what is due)
_ALWAYS_EXCLUDED = {qp.stem(w) for w in "cancelled canceled cancel duplicate duplicates void already paid ones one "
                                       "records record bills bill entries".split()}


def operation(question: str) -> str:
    """What the question asks done with the amounts: "sum" (a total, the default),
    "split" (paid and still to pay), "max", "min", "average", "percent",
    "difference" or "group"."""
    if _OP_PERCENT.search(question):
        return "percent"
    if _OP_AVERAGE.search(question):
        return "average"
    if _OP_DIFFERENCE.search(question):
        return "difference"
    if _OP_MAX.search(question):
        return "max"
    if _OP_MIN.search(question):
        return "min"
    if _OP_GROUP.search(question):
        return "group"
    if _ASKS_PAID.search(question) and _ASKS_DUE.search(question):
        return "split"
    return "sum"


def _excluded_topic(question: str) -> set[str]:
    """What "excluding / except / without ..." names to leave out ("excluding electricity")."""
    found = set()
    for match in _EXCLUDING.finditer(question):
        found |= {t for t in qp.content_terms(match.group("what"))
                  if t not in _ALWAYS_EXCLUDED and not t.isdigit()}
    return found


def _topic(question: str) -> set[str]:
    months = {qp.stem(m) for m in date_parser._MONTHS}
    excluded = _excluded_topic(question)
    return {t for t in qp.content_terms(question)
            if t not in _CALC_WORDS and t not in months and not t.isdigit() and t not in excluded
            and not date_parser.find_dates(t)}      # "10-oct-2026" limits the dates, it isn't a topic


def _close(a: str, b: str) -> bool:
    """The same word, give or take an ending ("grocerie" ~ "grocery", "electric" ~ "electricity")."""
    if a == b:
        return True
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n >= 5 and n >= min(len(a), len(b)) - 2


def _about(record: Record, topic: set[str]) -> bool:
    words = grounding._terms(f"{record.label} {record.chunk.get('filename', '')} "
                             f"{record.chunk.get('category', '')} {record.line} {record.title}")
    return any(_close(t, w) for t in topic for w in words if w.isalpha())


# --------------------------------------------------------------------------- #
# adding up
# --------------------------------------------------------------------------- #

def _indian(number: Decimal) -> str:
    whole, _, fraction = f"{number:.2f}".partition(".")
    sign = "-" if whole.startswith("-") else ""
    whole = whole.lstrip("-")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        head = ",".join(re.findall(r"\d{1,2}", head[::-1]))[::-1] if head else ""
        whole = f"{head},{tail}"
    return sign + whole + ("" if fraction == "00" else f".{fraction}")


def _western(number: Decimal) -> str:
    text = f"{number:,.2f}"
    return text[:-3] if text.endswith(".00") else text


def money_text(amount: Decimal, currency: str) -> str:
    if currency in ("INR", ""):
        return f"{_SYMBOL[currency]}{_indian(amount)}"
    return f"{_SYMBOL[currency]}{_western(amount)}"


def _same_bill(a: Record, b: Record) -> bool:
    """One bill seen twice: in a bills list and as the bill itself."""
    if a.amount != b.amount or a.currency != b.currency or a.chunk.get("document_id") == b.chunk.get("document_id"):
        return False
    if a.due and b.due:
        return a.due.date == b.due.date
    generic = {qp.stem(w) for w in ("total", "amount", "payable", "bill", "due", "net", "grand", "balance")}
    words = lambda r: {t for t in qp.content_terms(f"{r.label} {r.chunk.get('filename', '')}")} - generic
    return bool(words(a) & words(b))


def _once(records: list[Record]) -> list[Record]:
    unique: list[Record] = []
    for record in records:
        if not any(_same_bill(u, record) for u in unique):
            unique.append(record)
    return unique


def _status_text(record: Record, show_status: bool) -> str:
    bits = []
    if record.status == "overdue":
        bits.append(f"overdue since {record.due.text}" if record.due else "overdue")
    else:
        if show_status and record.status:
            bits.append(record.status)
        if record.due and record.status == "pending":
            bits.append(f"due {record.due.text}")
    return f" ({', '.join(bits)})" if bits else ""


def _value_of(shown: str) -> Decimal:
    """An amount read back from how it is shown ("Rs. 1,200.00" -> 1200.00)."""
    found = _money(shown)
    if found:
        return found[0][0]
    return Decimal(_PLAIN_NUMBER.match(shown).group("num").replace(",", ""))


def _describe(record: Record) -> str:
    return f"{record.label} {record.shown}"


def calculate(question: str, chunks: list[dict], today: date | None = None) -> Calculation:
    today = today or date.today()
    by_document: dict[str, list[dict]] = {}
    for chunk in chunks:
        by_document.setdefault(chunk["document_id"], []).append(chunk)
    documents = [_read_document(group, today) for group in by_document.values()]
    records = [r for d in documents for r in d.records]
    if not records:
        return Calculation("", [], False)

    op = operation(question)
    wanted, title = _wanted(question)
    pair = _operands(question) if op == "difference" else None
    # an untranslated word in another script matches no English document: not a topic
    topic = set() if pair else {t for t in _topic(question) if t.isascii() or any(_about(r, {t}) for r in records)}
    if topic:
        about = [r for r in records if _about(r, topic)]
        if not about:
            return Calculation(f"I couldn't find any amounts for “{' '.join(sorted(topic))}” in your documents.",
                               [], True)
        records = about
    records, filters = _filtered(question, records, today)

    if op != "sum":
        done = _arithmetic(op, question, documents, records, wanted, title, filters, pair)
        logger.info("calculation op=%s documents=%d records=%d sources=%d", op, len(documents), len(records),
                    len(done.chunks))
        return done

    counted = [r for r in records if r.status in wanted]
    left_out = _once([r for r in records if r.status not in wanted and r.status is not None])
    unknown = _once([r for r in records if r.status is None and None not in wanted])
    doubtful = _once([r for r in counted if r.doubt])     # never added on a guess
    counted, once = _dedupe([r for r in counted if not r.doubt])
    logger.info("calculation op=sum documents=%d records=%d counted=%d left_out=%d unknown=%d doubtful=%d",
                len(documents), len(records), len(counted), len(left_out), len(unknown), len(doubtful))

    if not counted:
        answer = _nothing(title, documents, records, left_out, unknown)
        cancelled = [r for r in left_out if r.status == "cancelled"]
        if cancelled:
            answer += "\n\nNot counted: " + "; ".join(f"{_describe(r)} — cancelled" for r in cancelled) + "."
        if doubtful:
            answer = _unreadable(doubtful, "I can't give a total") + "\n\n" + answer
        if filters:
            answer += "\n\n" + "\n".join(filters)
        return Calculation(answer, [r.chunk for r in doubtful + left_out + unknown], True)

    counted = _itemized(counted, documents)

    # added in code, per currency, then added again from the amounts as shown
    totals = _verified_sums(counted)
    if totals is None:
        return Calculation("I couldn't add these amounts up reliably, so I won't give a total. "
                           + "; ".join(_describe(r) for r in counted), [r.chunk for r in counted], True)
    total_text = _amounts_text(totals)

    several = len({r.chunk.get("document_id") for r in counted}) > 1
    show_status = len(wanted) > 2
    lines = [f"From {_where(documents, counted)}:"]
    for record in counted:
        source = f" — {record.chunk.get('filename')}" if several and not record.whole_document else ""
        lines.append(f"- {record.label}: {record.shown}{_status_text(record, show_status)}{source}")
    lines.append(f"{title}: {total_text}")

    # the document's own total covers all its items: not what is left after "excluding X" / a date range
    notes = ([] if filters else _checked(documents, counted, totals, wanted)) + _bill_notes(documents, counted)
    if left_out:
        notes.append("Not counted: " + "; ".join(f"{_describe(r)} — {r.status}" for r in left_out) + ".")
    if unknown:
        notes.append("Not counted, because the document doesn't say whether they're paid: "
                     + "; ".join(_describe(r) for r in unknown) + ".")
    if doubtful:
        notes.append(_unreadable(doubtful, "Not counted"))
    notes += _once_notes(once) + filters
    if notes:
        lines += [""] + notes
    return Calculation("\n".join(lines), [r.chunk for r in counted], True)


# --------------------------------------------------------------------------- #
# shared by every operation
# --------------------------------------------------------------------------- #

def _filtered(question: str, records: list[Record], today: date) -> tuple[list[Record], list[str]]:
    """The records the question's own limits keep — months, a date range, "excluding
    X" — and what to say about what they left out."""
    notes: list[str] = []
    excluded = _excluded_topic(question)
    if excluded:
        dropped = [r for r in records if _about(r, excluded)]
        if dropped:
            records = [r for r in records if r not in dropped]
            notes.append("Left out, as asked: " + "; ".join(_describe(r) for r in _once(dropped)) + ".")
    span = _date_range(question)
    # a month written inside a date ("01-Sep-2026") is part of the range, not a month asked for
    months = _months(_without_dates(question) if span else question, today)
    if months:
        outside = _once([r for r in records if not (_date_of(r) and _date_of(r).date.month in months)])
        records = [r for r in records if _date_of(r) and _date_of(r).date.month in months]
        if outside:     # "nothing is due next month" says why: what is due, and when
            named = " / ".join(calendar.month_name[m] for m in sorted(months))
            notes.append(f"Only amounts dated in {named} are counted. Not in {named}: " + "; ".join(
                f"{_describe(r)} ({_date_of(r).text if _date_of(r) else 'no date'})" for r in outside) + ".")
    if span:
        start, end = span
        undated = _once([r for r in records if not _date_of(r)])
        records = [r for r in records if _date_of(r) and (start is None or _date_of(r).date >= start)
                   and (end is None or _date_of(r).date <= end)]
        within = (f"from {start:%d-%b-%Y} to {end:%d-%b-%Y}" if start and end else
                  f"on or after {start:%d-%b-%Y}" if start else f"on or before {end:%d-%b-%Y}")
        notes.append(f"Dates used: each amount's due date, or else the date on its own line — {within}.")
        if undated:
            notes.append("Not counted, because they have no date to check: "
                         + "; ".join(_describe(r) for r in undated) + ".")
    return records, notes


def _dedupe(records: list[Record]) -> tuple[list[Record], list[tuple[Record, Record]]]:
    """The records with each bill once (a bills list and the bill itself), and the
    pairs that were the same bill."""
    once: list[tuple[Record, Record]] = []
    unique: list[Record] = []
    for record in records:
        twin = next((u for u in unique if _same_bill(u, record)), None)
        if twin:
            once.append((twin, record))
        else:
            unique.append(record)
    return unique, once


def _once_notes(once: list[tuple[Record, Record]]) -> list[str]:
    return [f"Counted once: {kept.shown} is in both {kept.chunk.get('filename')} and "
            f"{twin.chunk.get('filename')} — the same bill." for kept, twin in once]


def _sums(records: list[Record], value=lambda r: r.amount) -> dict[str, Decimal]:
    totals: dict[str, Decimal] = {}
    for record in records:
        totals[record.currency] = totals.get(record.currency, Decimal(0)) + value(record)
    return totals


def _verified_sums(records: list[Record]) -> dict[str, Decimal] | None:
    """Per-currency sums, added a second time from the amounts as shown; None when
    the two disagree."""
    totals = _sums(records)
    return totals if _sums(records, lambda r: _value_of(r.shown)) == totals else None


def _currencies(totals: dict) -> list[str]:
    return sorted(totals, key=lambda c: (c != "INR", c))


def _amounts_text(totals: dict[str, Decimal]) -> str:
    return " and ".join(money_text(totals[c], c) for c in _currencies(totals))


def _unreadable(records: list[Record], lead: str) -> str:
    """The records whose amounts can't be read for sure, each with where it is."""
    items = "; ".join(f"{r.label} “{' '.join(r.line.split())[:90]}” ({_page(r)}) — {r.doubt}" for r in records)
    return f"{lead}, because the amount can't be read reliably — please check it in the document: {items}."


def _page(record: Record) -> str:
    page = record.chunk.get("page_number")
    return f"{record.chunk.get('filename')}, page {page}" if page else str(record.chunk.get("filename"))


def _bill_notes(documents: list["_Document"], counted: list[Record]) -> list[str]:
    """How a counted bill's amount was worked out, and what its own figures confirm."""
    notes = [f"Worked out: {r.worked} = {r.shown}" + (" still to pay (the bill doesn't state its balance)."
                                                      if r.whole_document else ".")
             for r in counted if r.worked]
    for document in documents:
        if any(r in document.records for r in counted):
            notes += document.checks
    return notes


def _nothing(title: str, documents, records, left_out, unknown) -> str:
    where = _where(documents, records)
    pending = [r for r in left_out if r.status in ("pending", "overdue")]
    if title == "Total overdue":
        answer = f"Nothing is overdue in {where}."
        if pending:
            answer += "\nStill to pay, not overdue yet:\n" + "\n".join(
                f"- {r.label}: {r.shown}{_status_text(r, False)}" for r in pending[:8])
    elif title == "Total due":
        answer = f"Nothing is due in {where}" + (" — everything there is paid." if left_out and all(
            r.status == "paid" for r in left_out) else ".")
    elif title in ("Total paid", "Total spent"):
        answer = f"Nothing has been paid in {where} yet."
        if pending:
            answer += "\nStill to pay:\n" + "\n".join(f"- {r.label}: {r.shown}{_status_text(r, False)}"
                                                    for r in pending[:8])
    else:
        answer = f"I found no amounts to add up in {where}."
    if unknown:
        answer += ("\n\nThese amounts don't say whether they're paid, so they weren't counted: "
                   + "; ".join(_describe(r) for r in unknown[:8]) + ".")
    return answer


def _itemized(counted: list[Record], documents: list["_Document"]) -> list[Record]:
    """One bill on its own: its items, when they add up to exactly its payable total
    (an invoice's products, a bill's charges) — the total then checks the sum."""
    if len(counted) != 1 or not counted[0].whole_document:
        return counted
    bill = counted[0]
    document = next((d for d in documents if bill in d.records), None)
    parts = [r for r in (document.parts if document else []) if r.currency == bill.currency]
    if len(parts) < 2 or sum((r.amount for r in parts), Decimal(0)) != bill.amount:
        return counted
    for part in parts:
        part.status, part.due, part.whole_document = bill.status, bill.due, False
    stated = Record(" ".join(bill.line.partition(":")[0].split()) or bill.label, bill.amount, bill.shown,
                    bill.currency, bill.status, bill.due, True, bill.chunk, bill.line)
    document.records, document.totals, document.layout = parts, [stated], "list"
    return parts


def _months(question: str, today: date | None = None) -> set[int]:
    from modules import plan   # here: plan imports a lot
    months = plan._asked_months(question)
    today = today or date.today()
    if re.search(r"\bnext\s+month\b", question, re.I):
        months.add(today.month % 12 + 1)
    if re.search(r"\b(?:this|current)\s+month\b", question, re.I):
        months.add(today.month)
    if re.search(r"\b(?:last|previous)\s+month\b", question, re.I):
        months.add((today.month - 2) % 12 + 1)
    return months


def _without_dates(text: str) -> str:
    for found in reversed(date_parser.find_dates(text)):
        text = text[:found.start] + " " + text[found.end:]
    return text


def _date_of(record: Record):
    """The date a record is placed by: its due date, else the first date on its line."""
    return record.due or _first_date(record.line)


def _date_range(question: str) -> tuple[date | None, date | None] | None:
    """(from, to) — either may be open — when the question limits the dates:
    "between 1 Sep 2026 and 30 Sep 2026", "from ... to ...", "since ...", "before ..."."""
    found = date_parser.find_dates(question)
    if len(found) >= 2 and re.search(r"\b(?:between|from)\b", question[:found[0].start], re.I):
        first, second = sorted((found[0].date, found[1].date))
        return first, second
    if len(found) == 1:                     # "since" / "until" include the day; "after" / "before" don't
        before, day = question[:found[0].start], found[0].date
        if re.search(r"\b(?:since|from)\s*$", before, re.I):
            return day, None
        if re.search(r"\bafter\s*$", before, re.I):
            return day + timedelta(days=1), None
        if re.search(r"\b(?:until|till|up\s+to|upto)\s*$", before, re.I):
            return None, day
        if re.search(r"\bbefore\s*$", before, re.I):
            return None, day - timedelta(days=1)
    return None


def _where(documents: list[_Document], records: list[Record]) -> str:
    names = sorted({r.chunk.get("filename") for r in records} or {d.name for d in documents})
    if len(names) > 3:
        return f"{len(names)} documents"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _checked(documents: list[_Document], counted: list[Record], totals: dict, wanted: set) -> list[str]:
    """The document's own total for what was added, when it has one, set against the sum."""
    notes = []
    for document in documents:
        mine = [r for r in counted if r in document.records]
        if document.layout != "list" or not mine or not document.totals:
            continue
        own = sum((r.amount for r in mine), Decimal(0))
        stated = None
        for total in document.totals:
            says = _status(total.label)
            if (says in wanted or (says == "pending" and "overdue" in wanted)
                    or (says is None and len(wanted) > 2)):
                stated = total
        if stated is None:
            continue
        if stated.amount == own:
            notes.append(f"✓ Same as the document's own total ({stated.label}: {stated.shown}).")
        else:
            notes.append(f"Note: the document's own total ({stated.label}: {stated.shown}) differs from what "
                         f"its items add up to ({money_text(own, mine[0].currency)}) — worth checking.")
    return notes


# --------------------------------------------------------------------------- #
# other operations: split, highest / lowest, average, percentage, difference, groups
# --------------------------------------------------------------------------- #

_KIND_WORDS = {
    "billed": {qp.stem(w) for w in "billed bill bills billing invoice invoiced invoices charged total premium".split()},
    "paid": {qp.stem(w) for w in "paid payment payments".split()},
    "due": {qp.stem(w) for w in "pending due dues outstanding unpaid balance remaining left owed".split()},
}
_KIND_NAME = {"billed": "Billed", "paid": "Paid", "due": "Still to pay"}
_REMAINING = re.compile(r"\b(?:remaining|balance|left|still|after\s+(?:the\s+|my\s+)?(?:partial\s+|part\s+)?payments?)\b", re.I)
_OPERANDS = [re.compile(p, re.I) for p in (
    r"\bbetween\s+(?P<a>.+?)\s+(?:and|vs\.?|versus|&)\s+(?P<b>.+?)\s*[?.!]*$",
    r"\bcompare\s+(?P<a>.+?)\s+(?:and|with|to|vs\.?|versus|against)\s+(?P<b>.+?)\s*[?.!]*$",
    r"(?:^|\b(?:is|of|me)\s+)(?P<a>[^?]+?)\s+(?:vs\.?|versus|minus)\s+(?P<b>.+?)\s*[?.!]*$",
)]
_HUNDRED = Decimal(100)
_CENT = Decimal("0.01")


def _operands(question: str) -> tuple[str, str] | None:
    """The two things "difference between A and B" / "compare A with B" / "A vs B" name."""
    for pattern in _OPERANDS:
        match = pattern.search(question)
        if match:
            return match.group("a").strip(), match.group("b").strip()
    return None


def _side(text: str) -> tuple[str | None, set[str]]:
    """(kind: "billed" | "paid" | "due" | None, topic words) of one side of a comparison."""
    terms = set(qp.content_terms(text))
    kind = next((k for k, words in _KIND_WORDS.items() if terms & words), None)
    topic = {t for t in terms if t not in _CALC_WORDS and not t.isdigit()
             and not any(t in words for words in _KIND_WORDS.values())}
    return kind, topic


def _billed_paid(record: Record) -> tuple[Decimal, Decimal] | None:
    """(billed, paid) of one record; None when the document doesn't say."""
    if record.billed is not None:
        return record.billed, record.paid_part
    if record.balance_only:
        return None                                  # a balance only: what was billed isn't written
    if record.status == "paid":
        return record.amount, record.amount
    if record.status in ("pending", "overdue"):
        return record.amount, Decimal(0)
    return None


def _round(value: Decimal) -> tuple[Decimal, bool]:
    """Rounded to paise / cents (half up), and whether that changed it."""
    rounded = value.quantize(_CENT, rounding=ROUND_HALF_UP)
    return rounded, rounded != value


def _percent_text(value: Decimal) -> str:
    rounded, _ = _round(value)
    text = f"{rounded:f}".rstrip("0").rstrip(".")
    return f"{text}%"


def _line(record: Record, several: bool, show_status: bool = True) -> str:
    source = f" — {record.chunk.get('filename')}" if several and not record.whole_document else ""
    return f"- {record.label}: {record.shown}{_status_text(record, show_status)}{source}"


def _several(records: list[Record]) -> bool:
    return len({r.chunk.get("document_id") for r in records}) > 1


def _arithmetic(op: str, question: str, documents: list[_Document], records: list[Record], wanted: set,
                title: str, filters: list[str], pair: tuple[str, str] | None) -> Calculation:
    """Every operation other than a plain total, on the same records, with the same
    exclusions said: cancelled, unreadable, the same bill twice."""
    cancelled = _once([r for r in records if r.status == "cancelled"])
    usable = [r for r in records if r.status != "cancelled"]
    doubtful = _once([r for r in usable if r.doubt])
    usable, once = _dedupe([r for r in usable if not r.doubt])
    if op in ("max", "min", "average", "group"):
        pool = [r for r in usable if r.status in wanted]
    else:
        pool = usable
    worker = {"split": _split, "max": _extreme, "min": _extreme, "average": _average, "percent": _percent,
              "difference": _difference, "group": _group}[op]
    lines, used, notes = worker(op, question, documents, pool, title, pair)
    if cancelled:
        notes.append("Not counted: " + "; ".join(f"{_describe(r)} — cancelled" for r in cancelled) + ".")
    if doubtful:
        notes.append(_unreadable(doubtful, "Not counted"))
    notes += _once_notes([(a, b) for a, b in once if a in used or b in used]) + filters
    if notes:
        lines += [""] + notes
    return Calculation("\n".join(lines), [r.chunk for r in used or doubtful], True)


def _no_amounts(documents, records) -> tuple[list[str], list, list]:
    return [f"I found no amounts to work this out from in {_where(documents, records)}."], [], []


def _split(op, question, documents, pool, title, pair):
    """Paid, and still to pay, each listed and added — and together."""
    paid = [r for r in pool if r.status == "paid"]
    due = [r for r in pool if r.status in ("pending", "overdue")]
    partly = [r for r in due if r.paid_part]          # a bill partly paid: its payments count as paid
    unknown = _once([r for r in pool if r.status is None])
    if not paid and not due and not partly:
        lines, used, notes = _no_amounts(documents, pool)
        if unknown:
            notes.append("These amounts don't say whether they're paid: " + "; ".join(_describe(r) for r in unknown) + ".")
        return lines, unknown, notes
    paid_sums = _verified_sums(paid)
    due_sums = _verified_sums(due)
    if paid_sums is None or due_sums is None:
        return ["I couldn't add these amounts up reliably, so I won't give a total."], paid + due, []
    for record in partly:
        paid_sums[record.currency] = paid_sums.get(record.currency, Decimal(0)) + record.paid_part
    several = _several(paid + due)
    lines = [f"From {_where(documents, paid + due)}:",
             f"Paid: {_amounts_text(paid_sums) if paid_sums else money_text(Decimal(0), (due or paid)[0].currency)}"]
    lines += [_line(r, several, False) for r in paid]
    lines += [f"- {r.label}: {money_text(r.paid_part, r.currency)} paid so far" for r in partly]
    lines.append(f"Still to pay: {_amounts_text(due_sums) if due_sums else money_text(Decimal(0), paid[0].currency)}")
    lines += [_line(r, several, False) for r in due]
    both = {c: paid_sums.get(c, Decimal(0)) + due_sums.get(c, Decimal(0)) for c in set(paid_sums) | set(due_sums)}
    lines.append("Altogether: " + " and ".join(
        f"{money_text(both[c], c)} = {money_text(paid_sums.get(c, Decimal(0)), c)} paid + "
        f"{money_text(due_sums.get(c, Decimal(0)), c)} still to pay" for c in _currencies(both)))
    notes = _bill_notes(documents, due)
    if unknown:
        notes.append("Not counted, because the document doesn't say whether they're paid: "
                     + "; ".join(_describe(r) for r in unknown) + ".")
    return lines, paid + due, notes


def _extreme(op, question, documents, pool, title, pair):
    """The highest / lowest amount, per currency (amounts in different currencies
    are not compared), with what it was compared against."""
    if not pool:
        return _no_amounts(documents, pool)
    word = "Highest" if op == "max" else "Lowest"
    pick = max if op == "max" else min
    lines, notes = [], []
    by_currency: dict[str, list[Record]] = {}
    for record in pool:
        by_currency.setdefault(record.currency, []).append(record)
    several = _several(pool)
    for currency in _currencies(by_currency):
        group = by_currency[currency]
        best = pick(r.amount for r in group)
        winners = [r for r in group if r.amount == best]
        where = "" if not several else f" — {winners[0].chunk.get('filename')}"
        if len(group) == 1:
            lines.append(f"Only one amount was found: {winners[0].label} {winners[0].shown}"
                         f"{_status_text(winners[0], True)}{where}")
            continue
        named = "; ".join(f"{r.label} {r.shown}" for r in winners)
        lines.append(f"{word}: {named}{_status_text(winners[0], True) if len(winners) == 1 else ''}"
                     + (f" ({len(winners)} the same)" if len(winners) > 1 else "") + where)
    lines.append(f"Compared {len(pool)} amounts from {_where(documents, pool)}:")
    lines += [_line(r, several) for r in sorted(pool, key=lambda r: r.amount, reverse=op == "max")[:12]]
    if len(pool) > 12:
        lines.append(f"... and {len(pool) - 12} more")
    if len(by_currency) > 1:
        notes.append("Amounts in different currencies are compared separately.")
    return lines, pool, notes


def _month_key(record: Record) -> tuple[int, int] | None:
    found = _date_of(record)
    return (found.date.year, found.date.month) if found else None


def _average(op, question, documents, pool, title, pair):
    """Sum ÷ count — of the amounts, or per month (only months that have dated
    amounts are counted, and they are named)."""
    if not pool:
        return _no_amounts(documents, pool)
    monthly = bool(_MONTHLY.search(question))
    name = {"Total due": "Average amount due", "Total paid": "Average paid", "Total spent": "Average spent",
            "Total overdue": "Average overdue"}.get(title, "Average")
    notes: list[str] = []
    used = pool
    if monthly:
        undated = [r for r in pool if _month_key(r) is None]
        used = [r for r in pool if _month_key(r) is not None]
        if undated:
            notes.append("Not counted, because they have no date to place them in a month: "
                         + "; ".join(_describe(r) for r in undated) + ".")
        if not used:
            return [f"I can't work out a monthly average: none of the amounts in {_where(documents, pool)} "
                    "has a date."], pool, []
    totals = _verified_sums(used)
    if totals is None:
        return ["I couldn't add these amounts up reliably, so I won't give an average."], used, []
    lines = []
    for currency in _currencies(totals):
        mine = [r for r in used if r.currency == currency]
        if monthly:
            months = sorted({_month_key(r) for r in mine})
            count, unit = len(months), "month" if len(months) == 1 else "months"
        else:
            count, unit = len(mine), "amount" if len(mine) == 1 else "amounts"
        average, rounded = _round(totals[currency] / count)
        lines.append(f"{name}{' per month' if monthly else ''}: {money_text(average, currency)}"
                     + (" (rounded)" if rounded else ""))
        if monthly:
            for year, month in months:
                part = sum((r.amount for r in mine if _month_key(r) == (year, month)), Decimal(0))
                lines.append(f"- {date(year, month, 1):%b %Y}: {money_text(part, currency)}")
        else:
            lines += [_line(r, _several(used)) for r in mine]
        lines.append(f"Calculation: {money_text(totals[currency], currency)} ÷ {count} {unit} = "
                     f"{money_text(average, currency)}")
    return [f"From {_where(documents, used)}:"] + lines, used, notes


def _percent(op, question, documents, pool, title, pair):
    """Paid (or still to pay) as a share of what was billed, per currency; only
    records that say both what was billed and what was paid count."""
    rows = [(r, _billed_paid(r)) for r in pool]
    known = [(r, bp) for r, bp in rows if bp is not None]
    unknown = _once([r for r, bp in rows if bp is None])
    share_of_due = bool(_ASKS_DUE.search(question)) and not _ASKS_PAID.search(question)
    if not known:
        lines = [f"I can't work out a percentage: {_where(documents, pool)} doesn't say both what was billed "
                 "and what was paid."]
        return lines, unknown, []
    lines, used = [], [r for r, _ in known]
    by_currency: dict[str, list] = {}
    for r, bp in known:
        by_currency.setdefault(r.currency, []).append((r, bp))
    what = "still to pay" if share_of_due else "paid"
    for currency in _currencies(by_currency):
        group = by_currency[currency]
        billed = sum((bp[0] for _, bp in group), Decimal(0))
        paid = sum((bp[1] for _, bp in group), Decimal(0))
        part = billed - paid if share_of_due else paid
        if billed == 0:
            lines.append(f"I can't work out a percentage: nothing billed in {_SYMBOL[currency] or 'this currency'} "
                         "was found.")
            continue
        share = part / billed * _HUNDRED
        lines.append(f"{what.capitalize()}: {_percent_text(share)} of the amount billed")
        lines.append(f"Calculation: {money_text(part, currency)} {what} ÷ {money_text(billed, currency)} billed "
                     f"× 100 = {_percent_text(share)}")
        for r, (b, p) in group:
            lines.append(f"- {r.label}: {money_text(b, currency)} billed, {money_text(p, currency)} paid")
    notes = []
    if unknown:
        notes.append("Not counted, because the document doesn't say both what was billed and what was paid: "
                     + "; ".join(_describe(r) for r in unknown) + ".")
    return lines, used, notes


def _kind_value(kind: str, rows: list) -> Decimal:
    if kind == "billed":
        return sum((bp[0] for _, bp in rows), Decimal(0))
    if kind == "paid":
        return sum((bp[1] for _, bp in rows), Decimal(0))
    return sum((r.amount for r, _ in rows if r.status in ("pending", "overdue")), Decimal(0))


def _difference(op, question, documents, pool, title, pair):
    """A − B: two named amounts ("electricity and grocery"), billed against paid, the
    balance left after payments, or two documents' amounts. Asked back when it
    isn't clear which two amounts are meant."""
    sides = [_side(text) for text in pair] if pair else []
    if sides and all(topic for _, topic in sides):
        return _named_difference(documents, pool, pair, sides)
    kinds = [kind for kind, topic in sides if not topic]
    asks_balance = bool(_REMAINING.search(question)) or (_ASKS_PAID.search(question) and not pair)
    if (sides and all(kinds) and len(kinds) == 2) or (not sides and asks_balance):
        return _billed_against_paid(question, documents, pool, kinds if len(kinds) == 2 else None)
    return _document_difference(documents, pool)


def _named_difference(documents, pool, pair, sides):
    picked = []
    for text, (kind, topic) in zip(pair, sides):
        matches = [r for r in pool if _about(r, topic)]
        if kind == "paid":
            matches = [r for r in matches if r.status == "paid"] or matches
        elif kind == "due":
            matches = [r for r in matches if r.status in ("pending", "overdue")] or matches
        if not matches:
            return [f"I couldn't find an amount for “{text}” in {_where(documents, pool)}."], [], []
        if len(matches) > 1:
            return ([f"Which amount do you mean by “{text}”? I found:"]
                    + [_line(r, _several(matches)) for r in matches[:8]]
                    + ["Please name the one to compare."]), matches, []
        picked.append(matches[0])
    a, b = picked
    if a.currency != b.currency:
        return [f"I can't subtract these: {a.label} is {a.shown} and {b.label} is {b.shown} — different currencies, "
                "and no documented conversion rate."], picked, []
    more, less = (a, b) if a.amount >= b.amount else (b, a)
    difference = more.amount - less.amount
    if difference == 0:
        result = f"No difference: {a.label} and {b.label} are both {a.shown}"
    else:
        result = (f"Difference: {money_text(difference, a.currency)} ({more.label} {more.shown} is more than "
                  f"{less.label} {less.shown})")
    several = _several(picked)
    return [result, f"Calculation: {money_text(more.amount, a.currency)} − {money_text(less.amount, a.currency)} = "
                    f"{money_text(difference, a.currency)}", _line(a, several), _line(b, several)], picked, []


def _billed_against_paid(question, documents, pool, kinds):
    """Billed − paid, set against what the documents say is still to pay."""
    rows = [(r, _billed_paid(r)) for r in pool if r.status in ("paid", "pending", "overdue")]
    known = [(r, bp) for r, bp in rows if bp is not None]
    unknown = _once([r for r, bp in rows if bp is None] + [r for r in pool if r.status is None])
    if not known:
        return [f"I can't work this out: {_where(documents, pool)} doesn't say both what was billed "
                "and what was paid."], unknown, []
    lines, notes = [], []
    first, second = kinds or ("billed", "paid")
    remaining = kinds is None or {first, second} == {"billed", "paid"} and bool(_REMAINING.search(question))
    by_currency: dict[str, list] = {}
    for r, bp in known:
        by_currency.setdefault(r.currency, []).append((r, bp))
    for currency in _currencies(by_currency):
        group = by_currency[currency]
        a, b = _kind_value(first, group), _kind_value(second, group)
        result = a - b
        lines.append(f"{'Still to pay' if remaining else 'Difference'}: {money_text(result, currency)}")
        lines.append(f"Calculation: {money_text(a, currency)} {_KIND_NAME[first].lower()} − "
                     f"{money_text(b, currency)} {_KIND_NAME[second].lower()} = {money_text(result, currency)}")
        for r, (billed, paid) in group:
            lines.append(f"- {r.label}: {money_text(billed, currency)} billed, {money_text(paid, currency)} paid")
        if (first, second) == ("billed", "paid"):
            stated = _kind_value("due", group)
            if stated == result:
                notes.append(f"✓ Same as what the documents say is still to pay ({money_text(stated, currency)}).")
            else:
                notes.append(f"Note: the documents say {money_text(stated, currency)} is still to pay, but billed − paid "
                             f"is {money_text(result, currency)} — worth checking.")
    notes += _bill_notes(documents, [r for r, _ in known])
    if unknown:
        notes.append("Not counted, because the document doesn't say both what was billed and what was paid: "
                     + "; ".join(_describe(r) for r in unknown) + ".")
    return lines, [r for r, _ in known], notes


def _document_difference(documents, pool):
    """Two documents' amounts compared; anything else is asked back, never guessed."""
    by_document: dict[str, list[Record]] = {}
    for record in pool:
        by_document.setdefault(record.chunk.get("document_id"), []).append(record)
    if len(by_document) != 2:
        # the example is made of the user's own records, never a fixed one
        named = list(dict.fromkeys(r.label for r in pool))
        example = (f", for example “the difference between {named[0]} and {named[1]}”" if len(named) >= 2 else "")
        return (["Which two amounts should I compare? I found:"]
                + [_line(r, _several(pool)) for r in pool[:8]]
                + [f"Please name both{example}."]), pool[:8], []
    (a_records, b_records) = by_document.values()
    if _verified_sums(a_records) is None or _verified_sums(b_records) is None:
        return ["I couldn't add these amounts up reliably, so I won't compare them."], pool, []
    # like with like: what each document billed (a part-paid bill's balance is not its amount)
    billed = lambda r: (_billed_paid(r) or (r.amount,))[0]
    a_sums, b_sums = _sums(a_records, billed), _sums(b_records, billed)
    if set(a_sums) != set(b_sums) or len(a_sums) != 1:
        return ["I can't compare these two documents' amounts: they are in different currencies, and no "
                "documented conversion rate."], pool, []
    currency = next(iter(a_sums))
    (more_name, more), (less_name, less) = sorted(
        [(a_records[0].chunk.get("filename"), a_sums[currency]), (b_records[0].chunk.get("filename"), b_sums[currency])],
        key=lambda pair: pair[1], reverse=True)
    difference = more - less
    lines = [f"Difference: {money_text(difference, currency)} ({more_name} is more)" if difference else
             f"No difference: both come to {money_text(more, currency)}",
             f"Calculation: {money_text(more, currency)} ({more_name}) − "
             f"{money_text(less, currency)} ({less_name}) = {money_text(difference, currency)}"]
    lines += [f"- {r.label}: {money_text(billed(r), r.currency)} billed — {r.chunk.get('filename')}"
              for r in a_records + b_records]
    return lines, pool, []


def _group(op, question, documents, pool, title, pair):
    """Subtotals by month / category / document / status, and the overall total they
    must add up to."""
    if not pool:
        return _no_amounts(documents, pool)
    match = _OP_GROUP.search(question)
    by = (match.group("by") or match.group("wise")).lower()
    notes: list[str] = []

    def key(r: Record):
        if by == "month":
            found = _month_key(r)
            return f"{date(*found, 1):%b %Y}" if found else None
        if by == "category":
            return r.chunk.get("category") or "Other"
        if by == "status":
            return r.status or "status not stated"
        return r.chunk.get("filename")

    placed = [r for r in pool if key(r) is not None]
    unplaced = [r for r in pool if key(r) is None]
    if unplaced:
        notes.append("Not counted, because they have no date to place them in a month: "
                     + "; ".join(_describe(r) for r in unplaced) + ".")
    totals = _verified_sums(placed)
    if not placed or totals is None:
        return [f"I couldn't add these amounts up reliably by {by}."], placed, notes
    groups: dict[str, list[Record]] = {}
    for record in sorted(placed, key=lambda r: (_month_key(r) or (0, 0)) if by == "month" else 0):
        groups.setdefault(key(record), []).append(record)
    lines = [f"{title} by {by}: {_amounts_text(totals)}"]
    for name, members in groups.items():
        lines.append(f"- {name}: {_amounts_text(_sums(members))} — "
                     + ", ".join(f"{r.label} {r.shown}" for r in members))
    regrouped: dict[str, Decimal] = {}
    for members in groups.values():
        for currency, value in _sums(members).items():
            regrouped[currency] = regrouped.get(currency, Decimal(0)) + value
    notes.insert(0, "✓ The groups add up to the overall total." if regrouped == totals else
                 "Note: the groups don't add up to the overall total — worth checking.")
    return lines, placed, notes
