"""
What a chat message asks the app to DO — or None for an ordinary question.

    parse(text) -> Intent | None

Kinds and some of the ways people say them (typos in the verb are forgiven —
"renmae", "delte", "remnd me" — and polite forms are stripped: "can you please ...",
"I want to ...", "kindly ..."):

    remind           remind me 30 days before my passport expires / set a reminder for
                     the car insurance on 5 Nov / alert me tomorrow to pay the bill
    rename           rename this to Car Policy 2026 / change the name of x.pdf to y / call it y
    move             move it to Insurance / put the bill in Bank / change its category to Medical
    private          make it private / lock my passport / password protect this
    public           make it public / remove the password from my passport
    delete           delete the old bill / move it to the recycle bin / trash it
    restore          restore my rent agreement / bring back the deleted bill
    view             view my passport / show me the car insurance document
    download         download it / download the original of my passport
    export           export the text as pdf / export my passport as txt
    unlock           unlock my passport (for this session)
    create_category  create a category called Vehicles
    delete_reminder  delete my passport reminder / cancel the reminder for the bill
    list_reminders   show my reminders / what reminders do I have

`ref` is how the document was named ("it", "my passport", "car_insurance.pdf"; "" when
not named), resolved by targets.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from modules import query_processing as qp

_VERBS = ["remind", "rename", "move", "put", "shift", "transfer", "file", "make", "set", "mark", "turn",
          "lock", "protect", "secure", "hide", "unprotect", "unhide", "delete", "remove", "trash", "discard",
          "erase", "restore", "recover", "undelete", "view", "display", "download", "save", "export",
          "unlock", "create", "add", "cancel", "clear", "change", "categorize", "categorise", "name",
          "call", "list", "show", "open", "alert", "notify", "schedule"]

_POLITE = re.compile(
    r"^(?:(?:please|pls|plz|kindly|just|now|ok(?:ay)?|hey|so|also|and|then|can\s+i)\b[\s,]*"
    r"|(?:can|could|would|will)\s+(?:you|u)\s+(?:please\s+|pls\s+|kindly\s+)?"
    r"|i\s+(?:want|need|would\s+like|'d\s+like|wanna)\s+(?:you\s+)?(?:to\s+)?"
    r"|let'?s\s+|go\s+ahead\s+and\s+|help\s+me\s+(?:to\s+)?|i\s+want\s+)+", re.IGNORECASE)
_TRAILING = re.compile(r"(?:[\s,]+(?:please|pls|plz|for\s+me|thanks|thank\s+you|right\s+now|now))+[\s.!?]*$"
                       r"|[\s.!?]+$", re.IGNORECASE)
_QUESTION = re.compile(r"^(how|what|why|when|where|which|who|whom|whose|is|are|was|were|do|does|did|"
                       r"should|shall|has|have|had)\b", re.IGNORECASE)

_PRIVATE_WORDS = r"(private|password[\s-]*protected|protected|locked|secret|secure|hidden)"
_PUBLIC_WORDS = r"(public|unprotected|not\s+private|unlocked\s+permanently|open\s+to\s+all|shared)"
_BIN = r"(?:the\s+)?(?:recycle\s*bin|trash|bin|dustbin)"
_CATEGORY_TAIL = r"(?:\s+(?:category|folder|section|documents?|files?))?"
_ABOUT = r"(?:for|about|on|of|regarding|related\s+to)"


@dataclass
class Intent:
    kind: str
    ref: str = ""
    value: str = ""          # new name / category / export format
    text: str = ""           # the cleaned command, for the reminder's date and title


def _fix_verb(text: str) -> str:
    """One typo in the first word ("renmae", "delte", "remnd") is forgiven."""
    match = re.match(r"[A-Za-z]+", text)
    if not match:
        return text
    word = match.group().lower()
    if word in _VERBS or len(word) < 4:
        return text
    from modules import fuzzy_query
    if word in fuzzy_query._common():   # a real word ("same", "fine"), not a misspelt verb
        return text
    close = [v for v in _VERBS if len(v) >= 4 and abs(len(v) - len(word)) <= 1 and qp.edit_distance(word, v) <= 1]
    return close[0] + text[match.end():] if len(close) == 1 else text


def clean(text: str) -> str:
    text = " ".join((text or "").split())
    previous = None
    while previous != text:
        previous = text
        text = _POLITE.sub("", text).strip(" ,")
    text = _TRAILING.sub("", text).strip(" ,")
    return _fix_verb(text)


def _strip_name(value: str) -> str:
    return value.strip().strip("\"'“”‘’`").strip().rstrip(".!?").strip("\"'“”‘’`").strip()


def _match(pattern: str, text: str):
    return re.fullmatch(pattern, text, re.IGNORECASE)


def parse(text: str) -> Intent | None:
    t = clean(text)
    if not t:
        return None

    # -- reminders ------------------------------------------------------------
    if _match(r"(?:show|list|see|view|display|what\s+are|what's|whats|tell\s+me)\s+(?:all\s+)?(?:of\s+)?(?:my\s+|the\s+)?"
              r"(?:custom\s+)?reminders?(?:\s+(?:do\s+)?i\s+have)?(?:\s+set)?", t) or \
            _match(r"(?:what|which)\s+reminders?\s+(?:do\s+i\s+have|are\s+set|have\s+i\s+set)", t):
        return Intent("list_reminders", text=t)
    found = _match(rf"(?:delete|remove|cancel|clear|stop|drop)\s+(?:the\s+|my\s+|this\s+|that\s+)?(?P<pre>.*?)\s*"
                   rf"reminders?(?:\s+{_ABOUT}\s+(?P<ref>.+))?", t)
    if found:
        return Intent("delete_reminder", ref=(found.group("ref") or found.group("pre") or "").strip(), text=t)
    if _QUESTION.match(t):
        return None
    if re.match(r"(?:remind|alert|notify|ping)\s+(?:me|us)\b|(?:set|create|add|make|schedule)\s+(?:up\s+)?(?:a\s+|an\s+|one\s+)?"
                r"(?:new\s+)?(?:reminder|alert)\b|reminder\b", t, re.IGNORECASE):
        return Intent("remind", text=t)

    # -- recycle bin ---------------------------------------------------------
    found = _match(rf"(?:move|put|send|throw|shift)\s+(?P<ref>.+?)\s+(?:to|in|into)\s+{_BIN}", t)
    if found:
        return Intent("delete", ref=found.group("ref"), text=t)
    found = _match(r"(?:restore|recover|undelete|bring\s+back|get\s+back|put\s+back|un-?delete)\s+(?P<ref>.+?)"
                   rf"(?:\s+(?:from|out\s+of)\s+{_BIN})?", t)
    if found:
        return Intent("restore", ref=found.group("ref"), text=t)

    # -- privacy (before delete/remove: "remove the password from ...") -------
    found = _match(rf"(?:remove|take\s+off|turn\s+off|disable|clear)\s+(?:the\s+)?(?:password|pin|lock|protection|privacy)"
                   rf"(?:\s+(?:from|on|of|for)\s+(?P<ref>.+))?", t)
    if found:
        return Intent("public", ref=found.group("ref") or "", text=t)
    found = _match(rf"(?:make|set|mark|turn|keep|change)\s+(?P<ref>.+?)\s+(?:to\s+|as\s+|into\s+)?{_PUBLIC_WORDS}", t) or \
        _match(r"(?:unprotect|unhide|unlock\s+permanently|publish)\s+(?P<ref>.+)", t)
    if found:
        return Intent("public", ref=found.group("ref"), text=t)
    found = _match(rf"(?:make|set|mark|turn|keep|change)\s+(?P<ref>.+?)\s+(?:to\s+|as\s+|into\s+)?{_PRIVATE_WORDS}", t) or \
        _match(r"(?:lock|protect|password[\s-]*protect|secure|hide|lock\s+up)\s+(?P<ref>.+?)"
               r"(?:\s+with\s+(?:a\s+|my\s+)?(?:password|pin))?", t)
    if found:
        return Intent("private", ref=found.group("ref"), text=t)

    # -- rename ----------------------------------------------------------------
    found = _match(r"(?:rename|re-name|retitle)\s+(?P<ref>.+?)\s+(?:to|as|into)\s+(?P<new>.+)", t) or \
        _match(r"(?:change|update|edit|set)\s+(?:the\s+)?(?:file\s*)?name\s+(?:of\s+(?P<ref>.+?)\s+)?(?:to|as)\s+(?P<new>.+)", t) or \
        _match(r"(?:change|update|edit)\s+(?P<ref>.+?)(?:'s|s)?\s+(?:file\s*)?name\s+(?:to|as)\s+(?P<new>.+)", t) or \
        _match(r"(?:name|call|title)\s+(?P<ref>it|this|that|this\s+(?:one|document|file))\s+(?:as\s+)?(?P<new>.+)", t)
    if found:
        return Intent("rename", ref=found.group("ref") or "", value=_strip_name(found.group("new")), text=t)
    found = _match(r"(?:rename|re-name)\s*(?P<ref>.*)", t)
    if found:
        return Intent("rename", ref=found.group("ref"), text=t)

    # -- category ----------------------------------------------------------------
    found = _match(rf"(?:create|add|make|new)\s+(?:a\s+)?(?:new\s+)?(?:category|folder)\s+(?:called\s+|named\s+)?(?P<cat>.+)", t)
    if found:
        return Intent("create_category", value=_strip_name(found.group("cat")), text=t)
    found = _match(rf"(?:move|put|shift|transfer|file|place|keep|categori[sz]e|recategori[sz]e|classify)\s+(?P<ref>.+?)\s+"
                   rf"(?:to|into|under|in|as|inside)\s+(?:the\s+|my\s+)?(?P<cat>.+?){_CATEGORY_TAIL}", t) or \
        _match(rf"(?:change|set|update|switch)\s+(?:the\s+)?(?:category|folder)\s+(?:of\s+(?P<ref>.+?)\s+)?"
               rf"(?:to|as|into)\s+(?:the\s+)?(?P<cat>.+?){_CATEGORY_TAIL}", t) or \
        _match(rf"(?:change|set|update|switch)\s+(?P<ref>.+?)(?:'s|s)?\s+(?:category|folder)\s+(?:to|as|into)\s+"
               rf"(?:the\s+)?(?P<cat>.+?){_CATEGORY_TAIL}", t)
    if found:
        return Intent("move", ref=found.group("ref") or "", value=_strip_name(found.group("cat")), text=t)
    found = _match(r"(?:move|categori[sz]e|recategori[sz]e)\s*(?P<ref>.*)", t)
    if found:
        return Intent("move", ref=found.group("ref"), text=t)

    # -- delete ------------------------------------------------------------------
    found = _match(r"(?:delete|remove|trash|discard|erase|get\s+rid\s+of|throw\s+away|bin)\s+(?P<ref>.+?)"
                   r"(?:\s+(?:permanently|forever|completely))?", t)
    if found:
        return Intent("delete", ref=found.group("ref"), text=t)

    # -- reading it --------------------------------------------------------------
    found = _match(r"(?:export|extract|save|download)\s+(?:the\s+)?(?:extracted\s+|ocr\s+|full\s+)?text\s+(?:of|from|in)\s+"
                   r"(?P<ref>.+?)(?:\s+(?:as|in|to)\s+(?:a\s+)?(?P<fmt>pdf|txt|text|text\s+file))?", t) or \
        _match(r"(?:export|extract|save|download)\s+(?:the\s+|its\s+)?(?:extracted\s+|ocr\s+|full\s+)?text"
               r"(?:\s+(?:as|in|to)\s+(?:a\s+)?(?P<fmt>pdf|txt|text|text\s+file))?(?P<ref>)", t) or \
        _match(r"(?:export|extract)\s+(?P<ref>.+?)(?:\s+(?:as|in|to)\s+(?:a\s+)?(?P<fmt>pdf|txt|text|text\s+file))?", t)
    if found:
        fmt = (found.group("fmt") or "pdf").lower()
        return Intent("export", ref=found.group("ref") or "", value="txt" if fmt.startswith(("txt", "text")) else "pdf",
                      text=t)
    found = _match(r"(?:download|save)\s+(?:a\s+copy\s+of\s+|the\s+original\s+(?:of\s+)?|the\s+original\s+file\s+of\s+)?"
                   r"(?P<ref>.+?)(?:\s+(?:file|original|copy))?", t)
    if found:
        return Intent("download", ref=found.group("ref"), text=t)
    found = _match(r"unlock\s+(?P<ref>.+?)(?:\s+for\s+(?:now|this\s+session))?", t)
    if found:
        return Intent("unlock", ref=found.group("ref"), text=t)
    # "show me the match schedule from this document": a plan made from it (modules/plan),
    # not the document opened
    if qp.wants_plan(t) and re.search(r"\b(?:from|of|for|in|using|based\s+on)\s+(?:this|that|the|my|it)\b", t, re.I):
        return None
    found = _match(r"(?:view|display|open\s+up)\s+(?P<ref>.+)", t) or \
        _match(r"(?:show|open)\s+(?:me\s+)?(?P<ref>(?:the\s+|my\s+)?.+?\s+(?:document|file|pdf|page)|it|this|that)", t)
    if found:
        return Intent("view", ref=found.group("ref"), text=t)
    return None


def looks_like_action(text: str) -> bool:
    """Cheap check (no lookups): would parse() treat this as a command?"""
    try:
        return parse(text) is not None
    except Exception:
        return False
