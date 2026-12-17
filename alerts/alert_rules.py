"""
Every rule of the alerts feature in one place. To support a new kind of
document or action, edit this file — the engine reads from it and has no
document types or label words of its own.

  ACTIONS             what each action type is called and how its message reads
  LABEL_RULES         which field labels mean which action (first match wins)
  EVENT_ROW_HEADERS   table columns that mark a row-per-date table as a schedule
  DOC_TYPE_ACTIONS    a document type that refines an action (Warranty + expiry)
  severity bands      how close a date has to be to be critical / warning / ...
  display windows     how far back and ahead alerts are shown

Matching is on lower-cased label text. Nothing here ever produces a date: a
rule only decides what an ALREADY-WRITTEN date means.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #

# "01/10/2026" is read day-first (1 October), the convention of the documents
# this app is used with. "MDY" flips it. A numeric date that isn't valid in
# this order (month 25) is rejected, never re-read the other way.
DATE_ORDER = "DMY"

# --------------------------------------------------------------------------- #
# Severity and display windows
# --------------------------------------------------------------------------- #

SEVERITY_ORDER = {"critical": 0, "warning": 1, "upcoming": 2, "normal": 3}

# Upper bound (days remaining) of each band; the past is always critical.
CRITICAL_MAX_DAYS = 1      # today, tomorrow, and anything already past
WARNING_MAX_DAYS = 7       # 2-7 days
UPCOMING_MAX_DAYS = 30     # 8-30 days; beyond that: normal

PAST_DISPLAY_DAYS = 90     # an expired / overdue item stays visible this long
MAX_FUTURE_DAYS = 365      # dates further away than this are not shown
EVENT_HORIZON_DAYS = 30    # events (a match, a ceremony) only show when this close


def severity_for(days: int) -> str:
    if days <= CRITICAL_MAX_DAYS:
        return "critical"
    if days <= WARNING_MAX_DAYS:
        return "warning"
    if days <= UPCOMING_MAX_DAYS:
        return "upcoming"
    return "normal"


# --------------------------------------------------------------------------- #
# Actions and their messages
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ActionSpec:
    label: str                  # "Expiry": names the date next to it
    today: str
    tomorrow: str
    future: str                 # {days} -> "5 days" / "1 day"
    past: str                   # {days} -> "3 days"
    show_past: bool = True      # False: a date that has passed is no longer worth showing
    horizon_days: int = MAX_FUTURE_DAYS


ACTIONS: dict[str, ActionSpec] = {
    "expiry": ActionSpec("Expiry", "Expires today", "Expires tomorrow",
                         "Expires in {days}", "Expired {days} ago"),
    "warranty_expiry": ActionSpec("Warranty expiry", "Expires today", "Expires tomorrow",
                                  "Expires in {days}", "Expired {days} ago"),
    "payment_due": ActionSpec("Due date", "Payment due today", "Payment due tomorrow",
                              "Payment due in {days}", "Payment overdue by {days}"),
    "renewal": ActionSpec("Renewal", "Renews today", "Renews tomorrow",
                          "Renews in {days}", "Renewal was {days} ago"),
    "deadline": ActionSpec("Deadline", "Deadline is today", "Deadline is tomorrow",
                           "Deadline in {days}", "Deadline passed {days} ago"),
    "appointment": ActionSpec("Appointment", "Appointment today", "Appointment tomorrow",
                              "Appointment in {days}", "Appointment was {days} ago",
                              show_past=False),
    "service_due": ActionSpec("Service due", "Service due today", "Service due tomorrow",
                              "Service due in {days}", "Service overdue by {days}"),
    "due": ActionSpec("Due date", "Due today", "Due tomorrow",
                      "Due in {days}", "Overdue by {days}"),
    "event": ActionSpec("Event", "Event today", "Event tomorrow",
                        "Event in {days}", "Event was {days} ago",
                        show_past=False, horizon_days=EVENT_HORIZON_DAYS),
    # The user's own reminders (alerts/custom_reminders.py): they chose the date, so it
    # shows however far away it is.
    "reminder": ActionSpec("Reminder", "Reminder today", "Reminder tomorrow",
                           "Reminder in {days}", "Reminder was {days} ago",
                           horizon_days=366 * 10),
}


# --------------------------------------------------------------------------- #
# What a field label means
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LabelRule:
    action: str
    pattern: re.Pattern
    # "Valid: 10-Feb-2026 to 09-Feb-2027" — the label names the END of a range
    # (expiry-like actions), the START of one (an event), or the date only
    # counts when a range is written ("Policy Period" with one date is a start).
    range_end: bool = False
    needs_range: bool = False


def _rule(action: str, pattern: str, **kw) -> LabelRule:
    return LabelRule(action, re.compile(pattern, re.IGNORECASE), **kw)


# Applied to the label before anything else: a label that is about when
# something was made or who was born never starts an alert.
IGNORE_LABELS = re.compile(
    r"\b(dob|date of birth|birth|issue date|date of issue|issued|created|creation|"
    r"generated|printed|uploaded)\b", re.IGNORECASE)

_NOT_PAYMENT = (r"dose|vaccin\w*|return|assignment|homework|submission|refill|review|"
                r"check[- ]?up|test|book|library|medicine")

# Order matters: the first rule that matches a label decides its action.
LABEL_RULES: list[LabelRule] = [
    _rule("service_due", r"\b(next|due)\s+(service|maintenance)\b|\b(service|maintenance)\s+(due|date)\b"),
    _rule("warranty_expiry", r"warrant\w*.*\b(expir\w*|end|ends|valid\w*|till|until|upto|up to)\b|"
                             r"\b(expir\w*|valid\w*)\b.*warrant"),
    _rule("warranty_expiry", r"\bwarrant\w*\s*(period|term|duration)\b", range_end=True, needs_range=True),
    _rule("renewal", r"\brenew\w*"),
    # Hindi / Marathi labels. No \b here: Python's word boundary misplaces itself
    # around the vowel signs of Indian scripts (see modules/query_processing.py).
    _rule("renewal", r"नवीनीकरण|नूतनीकरण|नवीकरण"),
    _rule("due", rf"\b({_NOT_PAYMENT})\b.*\bdue\b|\bdue\b.*\b({_NOT_PAYMENT})\b"),
    _rule("payment_due", r"\bdue\b|\bpay\s+(by|before)\b|\bpayable\s+(by|on)\b|"
                         r"\bpayment\s+(deadline|by)\b|\blast\s+date\s+(of|for)\s+(the\s+)?payment\b"),
    # "देयक" (a bill) must not count, only "देय" (due) followed by a date word.
    _rule("payment_due", r"देय\s*(तिथि|तिथी|तारीख|तारिख|दिनांक|दिनाँक)|भरण्याची\s*(अंतिम\s*)?(तारीख|दिनांक)"),
    _rule("expiry", r"\bexpir\w*|\bvalid\s*(till|until|upto|up\s*to|thru|through|to|before)\b|"
                    r"\bvalidity\s*(till|until|upto|date|end)?\b|\buse\s*by\b|\bbest\s*before\b|"
                    r"\b(contract|agreement|lease|policy|cover|coverage|licen[cs]e|subscription|"
                    r"membership|permit|visa|passport|term|plan)\s*(end|ends|ending)(\s*date)?\b|"
                    r"\bend\s*of\s*(cover|coverage|validity|policy|term|contract|agreement|lease)\b",
          range_end=True),
    _rule("expiry", r"समाप्ति|समाप्ती|मुदत\s*संपण|संपण्याची", range_end=True),
    _rule("expiry", r"\b(policy|coverage|cover|insurance|contract|agreement|lease|licen[cs]e|"
                    r"membership|subscription|validity)\s*(period|term|duration)\b|"
                    r"\bperiod\s*of\s*(insurance|cover|coverage|validity|contract)\b",
          range_end=True, needs_range=True),
    _rule("deadline", r"\bdeadline\b|\blast\s+(date|day)\b|\bclosing\s+date\b|\bcloses?\s+on\b|"
                      r"\bsubmit(ted|ssion)?\s+(by|before|date)\b|\bfiling\s+(date|deadline)\b|"
                      r"\bapply\s+(by|before)\b|\bcut[- ]?off\b|\bregistration\s+(closes|ends)\b"),
    _rule("deadline", r"अंतिम\s*(तिथि|तिथी|तारीख|तारिख|दिनांक|दिनाँक)|शेवटची\s*तारीख|शेवटचा\s*दिनांक"),
    _rule("appointment", r"\bappointment\b|\bappt\b|\bconsultation\s+date\b|\bvisit\s+date\b|"
                         r"\bnext\s+(visit|review|check[- ]?up)\b|\bfollow[- ]?up\b|"
                         r"\bcheck[- ]?up\s+date\b"),
    _rule("appointment", r"अपॉइंटमेंट|अपॉईंटमेंट|भेटीची\s*(तारीख|वेळ)"),
    _rule("event", r"\b(event|meeting|ceremony|exam|examination|interview|hearing|match|fixture|"
                   r"session|conference|seminar|workshop|webinar|trip|journey|departure|"
                   r"check[- ]?in|check[- ]?out|delivery|pick[- ]?up|reporting|joining|wedding|"
                   r"festival|auction|lecture|concert|flight)\b", range_end=False),
]

# Actions that may also be read out of a sentence ("... valid until 31-Dec-2026").
# Events are left out: a sentence mentioning a match is not an announcement of one.
PROSE_ACTIONS = {"expiry", "warranty_expiry", "payment_due", "renewal", "deadline",
                 "appointment", "service_due"}

# Words allowed between a keyword and its date in a sentence ("due on 5 Oct").
PROSE_FILLER = re.compile(r"(?:\s*(?:on|by|is|was|will be|be|date|before|of|the|at|from|:|-|–|—|,))*\s*$",
                          re.IGNORECASE)

# A document type can refine what a generic label means.
DOC_TYPE_ACTIONS: dict[tuple[str, str], str] = {
    ("Warranty", "expiry"): "warranty_expiry",
}

# --------------------------------------------------------------------------- #
# Schedules: tables with one row per date
# --------------------------------------------------------------------------- #

# A table whose rows start with a date is a schedule only if one of its columns
# says what happens on that date. A bank statement ("Description / Debit /
# Credit") has none, so its transactions are never alerts.
EVENT_ROW_HEADERS = re.compile(
    r"\b(match|event|milestone|activity|session|meeting|ceremony|exam|fixture|programme|"
    r"program|appointment|agenda|lecture|flight|train|delivery|task|subject)\b", re.IGNORECASE)
TIME_HEADERS = re.compile(r"\b(time|timing|slot)\b", re.IGNORECASE)

# --------------------------------------------------------------------------- #
# Subjects: the part of a label that is not the action ("PUC Expiry Date" -> "PUC")
# --------------------------------------------------------------------------- #

LABEL_FILLER_WORDS = {
    "date", "of", "on", "the", "a", "an", "by", "to", "is", "next", "last", "day", "due",
    "expiry", "expiration", "expires", "expire", "expiring", "expired", "valid", "validity",
    "till", "until", "upto", "up", "thru", "through", "before", "renewal", "renew", "renews",
    "deadline", "payment", "end", "ends", "period", "term", "policy", "bill", "service",
    "maintenance", "appointment", "event", "for", "and",
}


# --------------------------------------------------------------------------- #
# Helpers the other modules use
# --------------------------------------------------------------------------- #

def classify_label(label: str) -> LabelRule | None:
    """The rule a field label falls under, or None when it is not an actionable date."""
    # NFC: OCR and keyboards can encode the same Devanagari letter two ways.
    text = unicodedata.normalize("NFC", re.sub(r"[_]+", " ", label or "")).strip()
    if not text or IGNORE_LABELS.search(text):
        return None
    for rule in LABEL_RULES:
        if rule.pattern.search(text):
            return rule
    return None


def days_phrase(n: int) -> str:
    n = abs(n)
    return f"{n} day" if n == 1 else f"{n} days"


def message_for(action: str, days: int) -> str:
    spec = ACTIONS[action]
    if days == 0:
        return spec.today
    if days == 1:
        return spec.tomorrow
    if days > 1:
        return spec.future.format(days=days_phrase(days))
    return spec.past.format(days=days_phrase(days))


def is_shown(action: str, days: int) -> bool:
    """Whether an action `days` from now belongs on the dashboard at all."""
    spec = ACTIONS[action]
    if days < 0:
        return spec.show_past and -days <= PAST_DISPLAY_DAYS
    return days <= spec.horizon_days
