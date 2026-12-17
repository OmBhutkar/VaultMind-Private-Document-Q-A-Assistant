"""
Follow-up questions in a chat, understood the way a person would — "it", "that amount",
"what about next month?", "and grocery?", "explain more" — and new topics kept apart.

    for_chat(user_id, question, document_id=None, regenerate=False) -> Resolution
    resolve(question, previous=None, asked_back=False)              -> Resolution

Before a question is answered it is read against the same chat's earlier questions
(chat_history: the main chat, or one document's own chat — only this user's own):

    a reference      "when is it due?", "what percentage of that amount is paid?"
                     -> "it" / "that amount" become what the last question was about
    a slot           "what about grocery?", "and next month?", "only the paid ones?",
                     "October?" -> the last question with that one part changed
    more             "explain more", "tell me more", "why?" -> the last question, in detail
    a reply          after the assistant asked back ("Which amount do you mean?"), a short
                     answer ("the August one") -> the question it was asked about, with it
    a new topic      anything that names its own subject ("what is my policy number?"),
                     "new question: ...", or a chat whose scope was just switched
                     -> answered on its own; nothing earlier is mixed in

The result is a standalone question that goes through the whole pipeline as if the
user had typed it: retrieval, calculation and grounding run again on the documents
the user may read NOW. Only the user's own earlier QUESTIONS are used — never an
earlier answer, so nothing the assistant said is ever taken as a fact, and an answer
from a document locked since then cannot leak into a new one. Deterministic, no model
call: what it understood is shown under "How this was answered".
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from alerts import date_parser
from modules import query_processing as qp

logger = logging.getLogger("conversation_context")

WINDOW = 8          # earlier questions read, at most (a chain of follow-ups resolves through them)
_MAX_LENGTH = 400   # a resolved question never grows beyond this


@dataclass(frozen=True)
class Resolution:
    text: str                   # the question to answer: standalone
    follow_up: bool = False     # read together with `previous`
    kind: str = "new"           # "new" | "reference" | "slot" | "more" | "reply"
    previous: str = ""          # the earlier (resolved) question it continues


# --------------------------------------------------------------------------- #
# words
# --------------------------------------------------------------------------- #

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’\-/]*")
_MONTH_NAMES = r"(?:january|february|march|april|may|june|july|august|september|october|november|december|" \
               r"jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)"
_MONTH = re.compile(rf"\b{_MONTH_NAMES}\b\.?", re.I)
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")
_RELATIVE_TIME = re.compile(r"\b(?:next|last|this|previous|current|coming)\s+(?:month|year|week|quarter)\b|"
                            r"\b(?:today|tomorrow|yesterday)\b", re.I)
_TIME_PREPOSITION = r"(?:in|for|of|during|on|by|from|since|until|till|before|after)"
_STATUS = re.compile(r"\b(?:pending|paid|unpaid|overdue|outstanding|cancelled|canceled)\b", re.I)
_DOCUMENT_NOUN = re.compile(r"^(?:bills?|invoices?|polic(?:y|ies)|receipts?|statements?|loans?|cards?|accounts?|"
                            r"premiums?|fees?|charges?|payments?|expenses?)$", re.I)

# words that say how a question is asked, not what it is about
_GENERIC = {qp.stem(w) for w in """
what whats which who whom whose when where why how is are was were be been being am do does did done can could would
should will shall may might must have has had having i me my mine we our us you your it its this that these those
they them their there here the a an of for to in on at by with from as and or but if then so also too just only
about please tell show give find get let know explain explained elaborate detail details detailed more further
again same above previous former latter one ones thing things value values please ok okay yes no not
much many total totals sum add up all every each pending due dues paid pay paying payment payments need needs owe
owed owing unpaid overdue outstanding remaining left balance calculate compute money amount amounts bill bills spent
spend spending expense expenses cost costs price charge charges fee fees record records list item items document
documents file files date dates time month months year years week today tomorrow next last current coming
highest lowest largest smallest average percentage percent difference compare between else other again exactly
""".split()}

_PRONOUN = re.compile(r"\b(?:it|its|it's|they|them|their|those|these)\b", re.I)
_DEMONSTRATIVE_NOUN = re.compile(
    r"\b(?:that|this|the\s+same|the\s+above|the\s+previous|those|these)\s+"
    r"(?P<noun>amount|amounts|total|totals|bill|bills|value|figure|sum|payment|payments|invoice|policy|"
    r"document|one|ones|record|records|date|number|balance|premium|figure)\b", re.I)
_DEMONSTRATIVE_END = re.compile(r"\b(?:of|for|about|in|from|on|with|explain|is|was)\s+(?:that|this)\b(?=\s*[?.!]*\s*$)|"
                                r"^\s*(?:and\s+)?(?:that|this)\b(?=\s+(?:is|was|one)\b)", re.I)

_CONNECTOR = re.compile(r"^\s*(?:and|also|so|ok(?:ay)?|then|but|alright|right|hmm+|well)\b[\s,]*", re.I)
_NEW_TOPIC = re.compile(
    r"^\s*(?:(?:a\s+|one\s+)?new\s+(?:question|topic)|another\s+(?:question|topic|thing)|(?:a\s+)?different\s+question|"
    r"unrelated(?:\s+question)?|separate\s+question|change\s+of\s+topic|moving\s+on|forget\s+(?:that|it|this|"
    r"the\s+(?:previous|last)(?:\s+(?:one|question))?))\b\s*[:,.\-–—!?]*\s*", re.I)
_MORE_WORDS = (r"(?:\s+(?:more|further|it|that|this|on\s+(?:it|that|this)|about\s+(?:it|that|this)|"
               r"in\s+(?:more\s+)?detail|details?|info(?:rmation)?|please|briefly|simply|clearly|again|a\s+bit|a\s+little))")
_MORE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?"
    rf"(?:(?:explain|elaborate|expand|clarify|go\s+on|continue|more|details?|in\s+detail|say\s+more|breakdown|"
    rf"break\s+(?:it|that|this)\s+down|walk\s+me\s+through\s+(?:it|that|this)|what\s+do\s+you\s+mean|"
    rf"how\s+(?:did|do)\s+you\s+(?:get|calculate|work\s+out|arrive\s+at|find)\s+(?:it|that|this)|"
    rf"how\s+is\s+(?:it|that|this)\s+calculated|how|"
    rf"show\s+(?:me\s+)?(?:the\s+)?(?:calculation|working|workings|steps|breakdown|details?)){_MORE_WORDS}*"
    rf"|(?:tell|give|show)\s+me{_MORE_WORDS}+)\s*[?.!]*\s*$", re.I)   # "tell me" alone asks nothing yet
_WHY = re.compile(r"^\s*(?:but\s+)?(?:why|how\s+come|how\s+so)(?:\s+(?:is|was)\s+(?:it|that)(?:\s+so)?|\s+not)?"
                  r"\s*[?.!]*\s*$", re.I)
_SLOT = re.compile(
    r"^\s*(?:(?:what|how)\s+about|what\s+of|and\s+(?:what|how)\s+about|same\s+(?:for|with)|also\s+for|"
    r"and\s+for|and\s+in|and\s+the|and\s+my|and|for|in|only|just)\s+(?P<rest>.+?)\s*[?.!]*\s*$", re.I)
_QUESTION_START = re.compile(r"^\s*(?:what|whats|which|who|whom|whose|when|where|why|how|is|are|was|were|do|does|did|"
                             r"can|could|will|would|should|shall|has|have|had|tell|show|give|list|find|calculate|"
                             r"compute|add|sum|explain|compare)\b", re.I)
# "give me the difference in proper tabular format", "as bullet points", "in short": the
# previous question again, laid out the way asked
_FORMAT = re.compile(
    r"\b(?:(?:in|as|into)\s+(?:a\s+|the\s+)?(?:proper\s+|nice\s+|neat\s+|clear\s+|simple\s+)?"
    r"(?P<table>tabular(?:\s+(?:format|form|way))?|tables?|grid|columns?)"
    r"|(?P<table2>tabular\s+(?:format|form))|(?:make|draw|create|show|give)\s+(?:me\s+)?(?:a\s+)?(?P<table3>table)"
    r"|(?:in|as|into)\s+(?P<points>(?:bullet\s+)?points|bullets|a\s+list|list\s+form|steps)"
    r"|(?P<short>in\s+short|briefly|shorter|in\s+brief|in\s+one\s+line|summari[sz]e\s+(?:it|that|this)))\b", re.I)
_FORMAT_FILLER = {qp.stem(w) for w in """
give show make draw create put present display write convert format form formatted proper properly nice neat clear
simple table tables tabular grid column columns bullet bullets point points list short shorter brief briefly line
summarise summarize difference differences comparison compare answer answers response same above previous
please again way kindly just also both them
""".split()}
_FILLER_LIKE = ("difference", "comparison", "tabular", "format", "properly", "answer")

# "the second one", "the first point", "the last item": one item of the last answer's list
_ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4,
             "fifth": 5, "5th": 5, "sixth": 6, "6th": 6, "seventh": 7, "7th": 7, "eighth": 8, "8th": 8,
             "ninth": 9, "9th": 9, "tenth": 10, "10th": 10, "last": -1}
_ORDINAL_REFERENCE = re.compile(
    rf"\b(?:the\s+)?(?P<n>{'|'.join(_ORDINALS)}|(?:no\.?|number)\s*\d{{1,2}}|#\d{{1,2}})\s+"
    r"(?P<noun>one|point|item|area|option|step|priority|thing|part|bullet|row|focus\s+area|reason)\b"
    r"|\b(?:point|item|step|option|area|priority)\s+(?:no\.?\s*|number\s+|#)?(?P<m>\d{1,2})\b", re.I)
_ANSWER_ITEM = re.compile(r"^\s*(?:\d{1,2}[.)]|[-•*–])\s+(?P<text>.+?)\s*$")

# the assistant asked the user something (a clarification), so a short reply answers it
_ASKED_BACK = re.compile(r"\b(?:which|do\s+you\s+mean|did\s+you\s+mean|please\s+name|could\s+you|can\s+you\s+tell|"
                         r"should\s+i)\b[^\n]*\?|please\s+name\b", re.I)


def _is_topic_word(word: str) -> bool:
    plain = word.lower().strip("'’-/")
    if not plain or plain.isdigit() or _MONTH.fullmatch(plain) or _YEAR.fullmatch(plain):
        return False
    if date_parser.find_dates(plain) or any(c.isdigit() for c in plain) and "/" in plain:
        return False
    return plain not in qp.STOPWORDS and qp.stem(plain) not in _GENERIC


def topic(text: str) -> set[str]:
    """The words saying what `text` is about ("electricity", "star", "health") — not how
    it asks ("how much", "due", "it")."""
    return {qp.stem(m.group(0).lower().strip("'’-/")) for m in _WORD.finditer(text or "") if _is_topic_word(m.group(0))}


def _subject(text: str) -> str:
    """What `text` is about, as it writes it: its topic words from first to last, with
    a document noun right after them ("electricity" + "bill"). "" when it names none."""
    words = list(_WORD.finditer(text))
    marks = [i for i, m in enumerate(words) if _is_topic_word(m.group(0))]
    if not marks:
        return ""
    first, last = marks[0], marks[-1]
    if last + 1 < len(words) and _DOCUMENT_NOUN.match(words[last + 1].group(0)):
        last += 1
    if last - first > 7:            # topic words far apart: not one phrase, keep the first run
        last = first
        while last + 1 < len(words) and last + 1 in marks:
            last += 1
    return text[words[first].start():words[last].end()]


# what is asked ABOUT a thing, not the thing: "it" after "what is my policy number?" is
# the policy ("when does it expire?"), not its number
_ATTRIBUTES = ("number", "name", "date", "amount", "value", "address", "phone", "premium", "expiry", "status",
               "code", "type", "limit", "id", "no", "purpose", "aim", "aims", "objective", "objectives", "goal",
               "goals", "role", "meaning", "definition", "summary", "overview", "importance", "benefit",
               "benefits", "theme", "location", "venue", "deadline", "cost", "price", "fee", "fees", "duration",
               "period", "scope", "outcome", "outcomes", "result", "results", "details")


def _is_attribute(word: str) -> bool:
    plain = word.lower().strip(".")
    return any(plain == a or (len(plain) >= 4 and len(a) >= 4 and SequenceMatcher(None, plain, a).ratio() >= 0.8)
               for a in _ATTRIBUTES)


def _thing(subject: str) -> str:
    """ "premium of my Star Health policy" -> "Star Health policy"; "policy numbr" ->
    "policy" — what "it" stands for. The subject itself when nothing is left."""
    words = subject.split()
    while len(words) > 1 and (_is_attribute(words[0]) or words[0].lower() in ("of", "my", "the", "our", "your")):
        words = words[1:]
    while len(words) > 1 and _is_attribute(words[-1]):
        words = words[:-1]
    return " ".join(words) if words and not _is_attribute(words[0]) else subject


def _strip_end(text: str) -> str:
    return text.strip().rstrip("?.! ").strip()


def _finish(text: str) -> str:
    text = _strip_end(" ".join(text.split()))
    return (text[:_MAX_LENGTH].rstrip() + "?") if text else text


# a subject the question names itself: "... for the car loan", "... about dental treatment"
_OWN_SUBJECT = re.compile(r"\b(?:for|of|about|on|regarding|in)\s+(?:the\s+|my\s+|our\s+|a\s+|an\s+)?"
                          r"(?P<what>[A-Za-z][\w\-]*(?:\s+[A-Za-z][\w\-]*){0,3})", re.I)


def _names_new_subject(question: str, before: set[str]) -> bool:
    """Whether a question with "it" in it still names a subject of its own that the
    previous question didn't ("is it possible to claim for dental treatment?") — then
    "it" is just grammar, and the question is a new one."""
    return any(topic(m.group("what")) - before for m in _OWN_SUBJECT.finditer(question))


def _has_reference(question: str) -> bool:
    return bool(_PRONOUN.search(question) or _DEMONSTRATIVE_NOUN.search(question)
                or _DEMONSTRATIVE_END.search(question))


def _time_parts(text: str) -> list[str]:
    spans = [(m.start, m.end) for m in date_parser.find_dates(text)]
    spans += [m.span() for m in _RELATIVE_TIME.finditer(text)]
    spans += [m.span() for m in _MONTH.finditer(text) if not any(a <= m.start() < b for a, b in spans)]
    spans += [m.span() for m in _YEAR.finditer(text) if not any(a <= m.start() < b for a, b in spans)]
    return [text[a:b] for a, b in sorted(spans)]


def _without_time(text: str) -> str:
    """`text` without its dates, months, years and "next month" (and the word that
    introduces them: "in October", "between ... and ...")."""
    text = re.sub(rf"\bbetween\s+.+?\s+and\s+.+?(?=[?.!,]|$)", " ", text, flags=re.I) \
        if len(date_parser.find_dates(text)) >= 2 else text
    for found in reversed(date_parser.find_dates(text)):
        text = text[:found.start] + " " + text[found.end:]
    text = _RELATIVE_TIME.sub(" ", text)
    text = re.sub(rf"\b{_MONTH_NAMES}\b\.?(?:\s+(?:19|20)\d\d)?", " ", text, flags=re.I)
    text = _YEAR.sub(" ", text)
    text = re.sub(rf"\b{_TIME_PREPOSITION}\s+(?=[?.!,]|\s*$|\s+{_TIME_PREPOSITION}\b)", " ", text, flags=re.I)
    return " ".join(text.split())


# --------------------------------------------------------------------------- #
# reading one question against the previous one
# --------------------------------------------------------------------------- #

def _with_reference(question: str, previous: str) -> str | None:
    """ "when is it due?" -> "when is the electricity bill due?" """
    subject = _subject(previous)
    if not subject:
        return None
    the = f"the {subject}"
    named = _DOCUMENT_NOUN.match(subject.split()[-1]) is not None

    def demonstrative(match: re.Match) -> str:
        noun = match.group("noun").lower()
        # "that amount" of "the electricity bill" is the electricity bill; "that date" is its date
        if noun in ("one", "ones", "amount", "amounts", "total", "totals", "value", "figure", "sum") or \
                (named and noun.rstrip("s") in subject.lower()):
            return the
        return f"{the} {match.group('noun')}"

    text = _DEMONSTRATIVE_NOUN.sub(demonstrative, question)
    thing = f"the {_thing(subject)}"        # "it" is the thing; "that amount" is the amount
    # "it's" (it is) needs its apostrophe: "its" is the possessive, read just below
    text = re.sub(r"\bit['’]s\b(?=\s+(?:due|paid|pending|overdue|valid|expired|cancell?ed|covered|the|a|an|for|"
                  r"about|from|on|in|my|your)\b)", f"{thing} is", text, flags=re.I)
    text = re.sub(r"\bits\b", f"{thing}'s", text, flags=re.I)     # possessive: "its theme" -> "the X's theme"
    text = re.sub(r"\b(?:it|them|they|those|these)\b", thing, text, flags=re.I)
    text = re.sub(r"\btheir\b", thing, text, flags=re.I)
    text = re.sub(r"\b(of|for|about|in|from|on|with|explain|is|was)\s+(?:that|this)\b(?=\s*[?.!]*\s*$)",
                  lambda m: f"{m.group(1)} {the}", text, flags=re.I)
    text = re.sub(r"^\s*(and\s+)?(?:that|this)\b(?=\s+(?:is|was)\b)", lambda m: f"{m.group(1) or ''}{the}", text,
                  flags=re.I)
    text = re.sub(r"\bthe\s+the\b", "the", text, flags=re.I)
    return _finish(text) if text != question else None


def _with_slot(fragment: str, previous: str) -> str | None:
    """ "what about grocery?" / "and next month?" / "only paid?" — the previous question
    with that part changed: a time for its time, a status for its status, a subject
    for its subject."""
    fragment = _strip_end(fragment)
    text = _strip_end(previous)
    times = _time_parts(fragment)
    statuses = [m.group(0).lower() for m in _STATUS.finditer(fragment)]
    rest = _without_time(_STATUS.sub(" ", fragment))
    rest = re.sub(r"^(?:the|my|our|a|an|only|just)\s+", "", rest, flags=re.I)
    rest = re.sub(r"\s+(?:ones?|bills?|amounts?|only)$", "", rest, flags=re.I).strip()
    rest = re.sub(rf"^{_TIME_PREPOSITION}\s+|\s+{_TIME_PREPOSITION}$", "", rest, flags=re.I).strip()
    if not (times or statuses or topic(rest)):
        return None
    if statuses:
        status = statuses[0]
        if _STATUS.search(text):
            text = _STATUS.sub(status, text)
        elif re.search(r"\b(?:due|owe|owed|need\s+to\s+pay|to\s+pay)\b", text, re.I) and status == "paid":
            text = re.sub(r"\b(?:is|are)\s+due\b|\bdo\s+i\s+(?:owe|need\s+to\s+pay)\b|\bdue\b", "is paid", text,
                          count=1, flags=re.I)
        else:
            text = f"{text} — only {status}"
    if topic(rest):
        subject = _subject(text)
        if subject:
            text = text.replace(subject, rest, 1)
        else:
            text = f"{text} for {rest}"
    if times:
        when = " ".join(times)
        stripped = _without_time(text)
        lead = re.search(rf"\b({_TIME_PREPOSITION})\s+(?:{re.escape(times[0])})", fragment, re.I)
        preposition = lead.group(1) if lead else ("for" if _RELATIVE_TIME.match(times[0]) else "in")
        text = f"{stripped} {preposition} {when}"
    return _finish(text)


def _is_format_filler(word: str) -> bool:
    plain = word.lower()
    if plain in qp.STOPWORDS or qp.stem(plain) in _FORMAT_FILLER:
        return True
    return len(plain) >= 5 and any(SequenceMatcher(None, plain, w).ratio() >= 0.8 for w in _FILLER_LIKE)


def _format_request(question: str) -> str | None:
    """ "in tabular format" / "as bullet points" / "in short" when the question asks only
    for a layout — nothing else in it names what to answer ("give me the diffrence in a
    proper table"). None otherwise ("what is the fee table?" asks about something)."""
    match = _FORMAT.search(question)
    if not match:
        return None
    if any(not _is_format_filler(m.group(0)) for m in _WORD.finditer(question)):
        return None
    if match.group("table") or match.group("table2") or match.group("table3"):
        return "in tabular format"
    if match.group("points"):
        return "as bullet points"
    return "in short"


def _list_items(answer: str) -> list[str]:
    """The items of an answer's list, each as its heading ("**Education & Training** -
    Aligning ..." -> "Education & Training")."""
    items = []
    for line in (answer or "").splitlines():
        match = _ANSWER_ITEM.match(line)
        if not match:
            continue
        text = match.group("text")
        bold = re.match(r"\*\*(.+?)\*\*", text)
        head = bold.group(1) if bold else re.split(r"\s+[-–—]\s+|:\s", text, maxsplit=1)[0]
        head = re.sub(r"^(?:key\s+focus\s+area|area|step|item|point)\s*\d{1,2}\s*[:.\-–]?\s*", "", head.strip(), flags=re.I)
        if head.strip(" *"):
            items.append(head.strip(" *:"))
    return items


def _with_ordinal(question: str, previous: str, answer: str) -> str | None:
    """ "Explain the second one in more detail" -> "Explain Education & Training (NGAP
    programme ...) in more detail" — the item of the last answer's list it points at,
    with what the previous question was about. The item's name is only what to look
    for: the answer to it is retrieved and checked against the documents again."""
    match = _ORDINAL_REFERENCE.search(question)
    items = _list_items(answer)
    if not match or not items:
        return None
    raw = (match.group("n") or match.group("m") or "").lower()
    number = _ORDINALS.get(raw) or int(re.sub(r"\D", "", raw) or 0)
    if number == 0 or abs(number) > len(items):
        return None
    item = items[number - 1] if number > 0 else items[-1]
    about = _subject(previous)
    named = f"“{item}”" + (f" ({about})" if about and not topic(about) <= topic(item) else "")
    return _finish(question[:match.start()] + named + question[match.end():])


def resolve(question: str, previous: str | None = None, asked_back: bool = False,
            last_answer: str = "") -> Resolution:
    """`question` as a standalone question, read against the `previous` (already
    standalone) question of the same chat. asked_back: the assistant's last reply asked
    the user something, so a short reply answers it. last_answer: that reply's text,
    used ONLY to find which item "the second one" points at — never as a fact."""
    asked = (question or "").strip()
    if not asked:
        return Resolution(asked)
    marked = _NEW_TOPIC.match(asked)
    if marked:                              # "new question: ..." — whatever came before stays out
        rest = asked[marked.end():].strip()
        return Resolution(rest or asked)
    if not previous or not asked.isascii() or qp.small_talk_reply(asked):
        return Resolution(asked)
    previous = previous.strip()
    plain = _CONNECTOR.sub("", asked, count=1) or asked
    own, before = topic(plain), topic(previous)

    # "explain more": the same question, asked for in detail. Only words every part of the
    # app ignores as a subject ("in detail", "why") are added — "explain" would be looked
    # for in the documents like "electricity" is ("no amounts for “explain”").
    if _MORE.match(plain):
        return Resolution(_finish(f"{_strip_end(previous)} — in detail"), True, "more", previous)
    if _WHY.match(plain):
        return Resolution(_finish(f"{_strip_end(previous)} — and why, in detail"), True, "more", previous)
    layout = _format_request(plain)
    if layout:                              # "give me diffrence in proper tabular format"
        return Resolution(_finish(f"{_strip_end(previous)} — {layout}"), True, "more", previous)
    if last_answer:
        pointed = _with_ordinal(plain, previous, last_answer)
        if pointed:                         # "explain the second one in more detail"
            return Resolution(pointed, True, "item", previous)

    question_like = bool(_QUESTION_START.match(plain))
    # a reply to what was asked back: it picks among what was asked ("the August one"),
    # it doesn't bring a new subject — "car insurance" is a question of its own
    if asked_back and not question_like and len(plain.split()) <= 6 and not (own - before):
        return Resolution(_finish(f"{_strip_end(previous)} — {_strip_end(plain)}"), True, "reply", previous)

    # "what about grocery?" starts like a question but only names the part that changes
    slot = _SLOT.match(asked)
    if slot and (_QUESTION_START.match(slot.group("rest")) or _has_reference(slot.group("rest"))):
        slot = None                         # "and when is it due?": a question of its own, read below
    bare = not question_like and len(plain.split()) <= 3 and not own and \
        bool(_time_parts(plain) or _STATUS.search(plain))
    if slot or bare:
        resolved = _with_slot(slot.group("rest") if slot else plain, previous)
        if resolved:
            return Resolution(resolved, True, "slot", previous)

    if _has_reference(plain) and not _names_new_subject(plain, before):
        resolved = _with_reference(plain, previous)
        if resolved:
            return Resolution(resolved, True, "reference", previous)
    return Resolution(asked)


# --------------------------------------------------------------------------- #
# the chat it is asked in
# --------------------------------------------------------------------------- #

def _turns(user_id: str, document_id: str | None, regenerate: bool, asked: str) -> tuple[list[str], bool, str]:
    """(the user's earlier questions in this chat since its last scope switch, oldest
    first; whether the last reply asked the user something; that reply's text — "" when
    it came from a password-protected document, whose content never goes into a question)."""
    from chat_history import store as chat_history   # here: chat_history imports modules lazily too

    try:
        rows = chat_history.load(user_id, document_id)
    except Exception:                       # a history that can't be read never stops an answer
        logger.exception("Could not read the chat history for follow-up questions")
        return [], False, ""
    if regenerate and len(rows) >= 2 and rows[-2].get("role") == "user" \
            and rows[-2].get("text", "").strip() == asked:
        rows = rows[:-2]                    # a "not helpful" retry: that turn is being answered again
    questions: list[str] = []
    asked_back, last_answer = False, ""
    for row in rows:
        if row.get("role") == "assistant":
            if row.get("kind") == "switch":         # a new scope is a new topic
                questions = []
            protected = bool(row.get("locked_by")) or bool(row.get("locked"))
            asked_back = bool(_ASKED_BACK.search(row.get("text") or "")) and not protected
            last_answer = "" if protected else (row.get("text") or "")
        elif row.get("role") == "user":
            questions.append(row.get("text") or "")
    return questions[-WINDOW:], asked_back, last_answer


def for_chat(user_id: str, question: str, document_id: str | None = None, regenerate: bool = False) -> Resolution:
    """`question` read against this user's own chat (the main chat, or `document_id`'s
    own chat): earlier questions are resolved in order, so a chain of follow-ups
    ("electricity?" -> "what about grocery?" -> "and next month?") keeps its context."""
    asked = (question or "").strip()
    questions, asked_back, last_answer = _turns(user_id, document_id, regenerate, asked)
    previous = None
    for earlier in questions:
        if qp.small_talk_reply(earlier):
            continue
        resolved = resolve(earlier, previous)
        # "explain more" asks the same question again: the next follow-up continues that
        # question, not "... in detail" ("what about next month?" after "explain more")
        previous = resolved.previous if resolved.kind == "more" else resolved.text
    resolution = resolve(asked, previous, asked_back=asked_back, last_answer=last_answer)
    if resolution.follow_up:
        logger.info("follow-up (%s) resolved against the previous question", resolution.kind)
    return resolution
