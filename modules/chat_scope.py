"""
Chat scope — which of a user's documents "Chat with My Documents" answers from.

    all        every document the user can open right now (locked ones are skipped)
    category   every such document in one category (built-in or their own)
    document   exactly one document

A scope travels as a small dict, the same shape in requests and responses:
    {"type": "all"}
    {"type": "category", "label": "Insurance"}
    {"type": "document", "document_id": "<id>"}

A scope only ever NARROWS what a question searches — it never widens it.
Every scope that arrives from the browser is re-validated here against the
session user's own documents (parse_scope), and a locked document is never
searched whatever the scope says (modules/retrieval filters it again).

This module holds the scope data layer (everything above) plus the three
text-understanding functions at the bottom — parse_switch_command(),
resolve_target(), detect_mentions() — which turn "switch to car_insurance.pdf"
or "what is the policy number in car_insurance.pdf" into scopes.
"""

from __future__ import annotations

from collections import Counter

from modules import access_control, document_categories, document_manager

ALL = {"type": "all"}


# --------------------------------------------------------------------------- #
# Scope data layer
# --------------------------------------------------------------------------- #

def is_locked(user_id: str, record: dict) -> bool:
    """Private + password-protected and not unlocked in this session — the
    same rule as modules/access_control.can_view for the owner."""
    return (record.get("visibility") == "private" and bool(record.get("auth_enabled"))
            and not access_control.is_unlocked(user_id, record["document_id"]))


def parse_scope(user_id: str, raw) -> tuple[dict, str | None]:
    """
    Validates a scope that came from the browser. Returns (scope, problem):
    a clean scope dict, and None — or ALL plus a short reason
    ("category_missing", "document_missing", "invalid") when the requested
    scope isn't one of THIS user's own documents/categories (deleted since,
    another user's id, garbage). Never raises.
    """
    if raw is None:
        return dict(ALL), None
    if not isinstance(raw, dict):
        return dict(ALL), "invalid"
    kind = raw.get("type")
    if kind in (None, "all"):
        return dict(ALL), None
    if kind == "category":
        label = raw.get("label")
        if isinstance(label, str):
            for known in document_categories.list_categories(user_id):
                if known == label or known.casefold() == label.strip().casefold():
                    return {"type": "category", "label": known}, None
        return dict(ALL), "category_missing"
    if kind == "document":
        document_id = raw.get("document_id")
        if isinstance(document_id, str) and document_manager.get_document(user_id, document_id) is not None:
            return {"type": "document", "document_id": document_id}, None
        return dict(ALL), "document_missing"
    return dict(ALL), "invalid"


def scope_records(user_id: str, scope: dict) -> list[dict]:
    """Every document record in the scope, locked ones included (newest first)."""
    records = document_manager.list_documents(user_id)
    if scope["type"] == "category":
        return [r for r in records if r["category"] == scope["label"]]
    if scope["type"] == "document":
        return [r for r in records if r["document_id"] == scope["document_id"]]
    return records


def scope_document_ids(user_id: str, scope: dict) -> set[str]:
    """The ids a search in this scope may actually read: the scope's
    documents minus any that are locked right now."""
    return {r["document_id"] for r in scope_records(user_id, scope) if not is_locked(user_id, r)}


def describe_scope(user_id: str, scope: dict) -> dict:
    """The JSON shape the browser gets back for a scope: {type, name, count
    (searchable documents), total, locked_count} plus label (category) or
    document_id/category/locked (document)."""
    records = scope_records(user_id, scope)
    searchable = [r for r in records if not is_locked(user_id, r)]
    info = {"type": scope["type"], "count": len(searchable), "total": len(records),
            "locked_count": len(records) - len(searchable)}
    if scope["type"] == "document":
        record = records[0] if records else None
        return {**info, "document_id": scope["document_id"],
                "name": record["filename"] if record else "Unknown document",
                "category": record["category"] if record else None,
                "locked": bool(record) and is_locked(user_id, record)}
    if scope["type"] == "category":
        return {**info, "label": scope["label"], "name": scope["label"]}
    return {**info, "name": "All documents"}


def scope_catalog(user_id: str) -> dict:
    """Everything the scope picker needs, in one JSON-able dict:
        {"total": n, "accessible": n,
         "categories": [{"label", "count", "builtin"}, ...],      built-ins first
         "documents":  [{"id", "name", "category", "locked", "private"}, ...]}   by name
    """
    records = document_manager.list_documents(user_id)
    counts = Counter(r["category"] for r in records)
    documents = [{"id": r["document_id"], "name": r["filename"], "category": r["category"],
                  "locked": is_locked(user_id, r), "private": r.get("visibility") == "private"}
                 for r in sorted(records, key=lambda r: r["filename"].casefold())]
    return {
        "total": len(records),
        "accessible": sum(1 for d in documents if not d["locked"]),
        "categories": [{"label": label, "count": counts.get(label, 0),
                        "builtin": document_categories.is_builtin(label)}
                       for label in document_categories.list_categories(user_id)],
        "documents": documents,
    }


def switch_message(info: dict) -> str:
    """The confirmation shown after a switch; `info` is a describe_scope()
    result. Used by both the typed command and the picker so they read alike."""
    def plural(n: int) -> str:
        return f"{n} document" + ("" if n == 1 else "s")

    if info["type"] == "all":
        text = f"Switched to all documents — I can answer from {plural(info['count'])}."
    elif info["type"] == "category":
        text = (f"Switched to the {info['name']} category — {plural(info['count'])}."
                if info["count"] else
                f"Switched to the {info['name']} category, but it has no documents that can be "
                f"searched yet.")
    else:
        text = (f"Switched to {info['name']}"
                + (f" ({info['category']})" if info.get("category") else "")
                + ". Ask me anything about it.")
    if info["type"] != "document" and info["locked_count"]:
        text += f" {plural(info['locked_count'])} locked and skipped until unlocked."
    if info["type"] != "all":
        text += ' Say "all documents" to go back.'
    return text


# --------------------------------------------------------------------------- #
# Text understanding — rule-based and model-free: no session, no vector store,
# no embeddings, no LLM. Only read-only lookups of the given user's own
# document list and categories, so a call costs a few milliseconds.
# --------------------------------------------------------------------------- #

import re
import unicodedata
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

import config
from indicbert.processor import normalize
from modules.query_processing import INDIC_CHARS, fuzzy_stem_match, stem

# Words that name nothing by themselves ("my documents", "the file"), in
# English, Hindi and Marathi. Dropped from names and phrases before comparing.
_NOISE = frozenset(normalize(w) for w in (
    "my", "the", "all", "document", "documents", "doc", "docs", "file", "files",
    "category", "categories", "folder", "section", "please",
    "मेरा", "मेरी", "मेरे", "माझा", "माझी", "माझे", "सभी", "सारे", "सब", "सर्व",
    "दस्तावेज", "दस्तावेज़", "कागदपत्र", "कागदपत्रे", "फाइल", "फ़ाइल",
    "श्रेणी", "विभाग", "कृपया"))

# A file extension at the end of a word, in lower case: any format that can be
# uploaded (config.UPLOAD_FORMATS), longest first so ".html" is not read as ".htm".
_EXTENSION = re.compile(
    r"(?<=\S)\.(?:%s)(?![a-z0-9])" % "|".join(
        re.escape(ext) for ext in sorted(config.ALLOWED_DOCUMENT_EXTENSIONS, key=lambda e: (-len(e), e))))

# A word: letters and digits, plus the whole Indian-script range — \w alone
# drops the vowel signs that sit inside Hindi/Tamil/Bengali words. Underscore,
# hyphen, dot and every other punctuation mark separate words.
_WORD = re.compile(rf"(?:[^\W_]|[{INDIC_CHARS}])+")


def _fold(text: str) -> str:
    """NFC (indicbert/processor) plus lower case: one spelling for names,
    phrases and questions, so they compare equal whatever was typed."""
    return normalize(text).lower()


@lru_cache(maxsize=4096)
def _plain_words(text: str, is_document: bool) -> tuple[str, ...]:
    """The words of a name — a document's without its extension — with nothing removed."""
    folded = _fold(text)
    return tuple(_WORD.findall(_EXTENSION.sub(" ", folded) if is_document else folded))


def _significant(words: tuple[str, ...]) -> tuple[str, ...]:
    """`words` without the noise words, unless that would leave nothing
    (a document really called "documents.pdf" must stay reachable)."""
    return tuple(w for w in words if w not in _NOISE) or words


@lru_cache(maxsize=4096)
def _name_words(text: str, is_document: bool) -> tuple[str, ...]:
    return _significant(_plain_words(text, is_document))

# --------------------------------------------------------------------------- #
# parse_switch_command
# --------------------------------------------------------------------------- #

# A switch command is short; anything longer is a question with a verb in it.
_MAX_COMMAND_CHARS = 200
_MAX_PHRASE_WORDS = 8

_CURLY_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
_QUOTES = "\"'`"
# Sentence punctuation a message may end with, danda included.
_TRAILING_PUNCTUATION = ".!?,;:…।॥"

_WORD_END = rf"(?![\w{INDIC_CHARS}'])"
_LEADING_FILLER = re.compile(
    r"^(?:(?:please|kindly|okay|ok|hey|so|now|hmm+|can you|could you|would you|will you"
    r"|can we|could we|let'?s|let us|i want to|i wanna|i would like to|i'd like to"
    r"|i need to|help me|कृपया|प्लीज़?|अब|आता)"
    rf"{_WORD_END}[\s,:;-]*)+", re.IGNORECASE)
_TRAILING_FILLER = re.compile(
    r"(?:[\s,]+(?:please|pls|plz|now|right now|for me|thanks|thank you|thx|instead|again"
    r"|only|kindly|okay|ok|कृपया|प्लीज़?|अभी|अब|आता)){1,4}$", re.IGNORECASE)

# "Go back to everything": always the WHOLE message, never a word inside a
# question. Bare "all", "back" and "reset" are deliberately not commands.
_ALL_NOUNS = (r"(?:all(?:\s+of)?(?:\s+(?:my|the|our))?\s+(?:documents|docs|files|papers|categories|folders)"
              r"|everything|(?:the\s+)?main\s+chat(?:bot)?)")
_ALL_ANY = rf"(?:{_ALL_NOUNS}|all)"
_ALL_VERBS = (r"(?:search(?:\s+(?:only\s+)?in|\s+across|\s+through)?|use|open|select|choose|pick"
              r"|look\s+(?:in|at)|chat\s+(?:with|about)|talk\s+(?:to|with|about)|speak\s+(?:to|with)"
              r"|ask\s+about|focus\s+on|(?:only|just)\s+(?:use|search(?:\s+in)?))")
_INDIC_ALL = (
    rf"(?:सभी|सारे|सब|सर्व)\s+(?:(?:मेरे|माझे)\s+)?"
    rf"(?:दस्तावेज़?|कागदपत्रे|कागदपत्र|कागज़?ात)[{INDIC_CHARS}]*"
    r"(?:\s+(?:(?:पर|में|वर)\s+)?(?:स्विच\s+(?:करो|करें|कीजिए|कीजिये|करा)|दिखाओ|दिखाइए|दिखाएं"
    r"|खोजो|खोजें|खोलो|खोलें|चुनो|निवडा|उघडा|शोधा|दाखवा))?"
    r"|वापस\s+(?:जाओ|जाएं|जाएँ|चलो|चलें)|मागे\s+(?:जा|चला)")
_ALL_COMMAND = re.compile(
    rf"(?:{_ALL_NOUNS}"
    rf"|(?:switch|change|go|move|jump|shift|navigate)(?:\s+me)?(?:\s+(?:back|over))?\s+(?:to|into)\s+{_ALL_ANY}"
    rf"|(?:take|bring)\s+me\s+(?:back\s+)?to\s+{_ALL_ANY}"
    rf"|back\s+to\s+{_ALL_ANY}"
    r"|(?:switch|go)\s+back"
    rf"|{_ALL_VERBS}\s+{_ALL_ANY}"
    r"|(?:reset|clear)(?:\s+(?:the|my|this|current))?\s+(?:scope|selection|filter|focus)"
    r"|(?:exit|leave)(?:\s+(?:this|the|current))?\s+(?:document|category|folder|scope)"
    r"|stop\s+focusing(?:\s+on\s+(?:this|the|it)(?:\s+(?:document|category|folder))?)?"
    rf"|{_INDIC_ALL})", re.IGNORECASE)

# Verbs that can only mean "change scope" versus everyday words ("open",
# "use") that the caller trusts only when the name really exists.
_EXPLICIT_VERB = re.compile(
    r"^(?:switch(?:\s+me)?(?:\s+over)?\s+(?:to|into)|change(?:\s+over)?\s+to|go\s+to|move\s+to"
    r"|jump\s+to|shift\s+to|navigate\s+to|take\s+me\s+to|bring\s+me\s+to"
    r"|set\s+(?:the\s+)?scope\s+to|set\s+(?:the\s+)?focus\s+(?:to|on))\s+(?P<rest>.+)$", re.IGNORECASE)
_PLAIN_VERB = re.compile(
    r"^(?:open|select|choose|pick|use|focus\s+on|chat\s+(?:with|about)|talk\s+(?:to|about|with)"
    r"|speak\s+(?:to|with)|ask\s+about|search\s+(?:only\s+)?in|look\s+(?:in|at)"
    r"|(?:only|just)\s+(?:use|search(?:\s+in)?))\s+(?P<rest>.+)$", re.IGNORECASE)
# Hindi and Marathi put the verb last: "<name> पर स्विच करो".
_INDIC_COMMAND = re.compile(
    r"^(?P<name>.+?)\s+(?:(?:पर|वर|को|में)\s+)?(?:"
    r"(?P<explicit>स्विच\s+(?:करो|करें|कीजिए|कीजिये|करा)|चलो|चलें|चलिए|बदलो|बदलें|बदलिए)"
    r"|खोलो|खोलें|खोलिए|खोलिये|चुनो|चुनें|चुनिए|चुनिये|उघडा|निवडा)$")

# What follows the verb must be a bare name: a second sentence, a list or a
# request attached with "and/then/to ..." means the user is asking something.
_MID_PUNCTUATION = re.compile(r"[?!;।॥]|[.,:](?:\s|$)")
_CLAUSE = re.compile(
    r"\b(?:and|then|but|also|because|if|while|so|to)\s+(?:please\s+)?(?:tell|show|give|explain"
    r"|summari[sz]e|describe|find|list|check|see|what|how|when|where|which|who|why|i|you|we|is|are"
    r"|do|does|did|can|could|should|will|would)\b", re.IGNORECASE)
_QUESTION_WORDS = frozenset({"how", "what", "when", "where", "which", "who", "whom", "whose", "why"}
                            | {normalize(w) for w in (
                                "क्या", "कौन", "कब", "कहाँ", "कहां", "कैसे", "कितना", "कितनी", "कितने",
                                "क्यों", "काय", "कोण", "केव्हा", "कधी", "कुठे", "कसे", "किती")})
_LEADING_WORDS = frozenset(normalize(w) for w in (
    "the", "my", "our", "this", "that", "a", "an", "to", "into", "in", "on", "of",
    "मेरा", "मेरी", "मेरे", "माझा", "माझी", "माझे", "इस", "उस", "यह", "वह", "ये", "वो"))
# Words that say what KIND of thing is named. They are not part of the name:
# removed from the phrase, and they set the hint. Plural "documents/files"
# (None) are just filler — "my Bank documents" says nothing about one document.
_KIND_WORDS = {normalize(w): kind for kind, words in (
    ("category", ("category", "categories", "folder", "folders", "section", "sections",
                  "group", "groups", "श्रेणी", "श्रेणियाँ", "विभाग")),
    ("document", ("document", "doc", "file", "pdf", "scan", "photo", "image",
                  "फाइल", "फ़ाइल", "पीडीएफ")),
    (None, ("documents", "docs", "files", "papers", "दस्तावेज", "दस्तावेज़",
            "कागदपत्र", "कागदपत्रे")),
) for w in words}


def _tidy(question: str) -> str:
    """The message as the parser wants it: NFC, single spaces, straight
    quotes, without matching surrounding quotes or trailing punctuation."""
    text = " ".join(normalize(question).translate(_CURLY_QUOTES).split())
    while True:
        before = text
        text = text.rstrip(_TRAILING_PUNCTUATION + " ")
        if len(text) > 1 and text[0] == text[-1] and text[0] in _QUOTES:
            text = text[1:-1].strip()
        if text == before:
            return text


def _target(rest: str) -> tuple[str, str | None] | None:
    """(phrase, hint) for what follows a scope verb; None when it isn't a
    bare name (a clause, a second sentence, a question word, too long, empty)."""
    if _MID_PUNCTUATION.search(rest) or _CLAUSE.search(rest):
        return None
    words = [w for w in (w.strip(_QUOTES) for w in rest.split()) if w]
    while words and words[0].lower() in _LEADING_WORDS:
        words.pop(0)
    kept = [w for w in words if w.lower() not in _KIND_WORDS]
    if not kept or len(kept) > _MAX_PHRASE_WORDS or any(w.lower() in _QUESTION_WORDS for w in kept):
        return None
    kinds = {_KIND_WORDS.get(w.lower()) for w in words}
    if any(_EXTENSION.search(w.lower()) for w in kept):
        hint = "document"
    elif "category" in kinds:
        hint = "category"
    else:
        hint = "document" if "document" in kinds else None
    return " ".join(kept), hint


def parse_switch_command(question: str) -> dict | None:
    """
    Is this message an instruction to change scope rather than a question?
    Returns None for a normal question. Otherwise one of:
        {"kind": "all"}                      "switch to all documents", "go back", ...
        {"kind": "target", "phrase": "car insurance", "explicit": True | False,
         "hint": "category" | "document" | None}
    `phrase` is the name the user gave, cleaned of filler (my/the/document(s)/
    category/...) but in the user's own spelling and case. `explicit` is True
    for unambiguous switch verbs ("switch to", "change to", "go to", ...) and
    False for verbs that are also everyday
    words ("open", "use", "chat with", "focus on"): the caller only acts on a
    non-explicit command when its phrase resolves to a real document/category,
    and otherwise treats the message as an ordinary question. `hint` records
    what the removed filler said about the KIND of thing named — "category"
    for "the Insurance category/folder", "document" for "car_insurance.pdf" or
    "the ... file" — and is passed on to resolve_target() to break ties.
    """
    text = _tidy(question)
    if not text or len(text) > _MAX_COMMAND_CHARS:
        return None
    body = _TRAILING_FILLER.sub("", _LEADING_FILLER.sub("", text)).strip()
    if _ALL_COMMAND.fullmatch(body):
        return {"kind": "all"}
    indic = _INDIC_COMMAND.match(body)
    if indic:
        rest, explicit = indic.group("name"), indic.group("explicit") is not None
    else:
        found = _EXPLICIT_VERB.match(body)
        explicit = found is not None
        found = found or _PLAIN_VERB.match(body)
        if not found:
            return None
        rest = found.group("rest")
    target = _target(rest)
    if target is None:
        return None
    return {"kind": "target", "phrase": target[0], "explicit": explicit, "hint": target[1]}


# --------------------------------------------------------------------------- #
# resolve_target
# --------------------------------------------------------------------------- #

_MAX_CANDIDATES = 6
_MAX_SUGGESTIONS = 3
# The top candidate wins outright only when it is this much closer to what
# was typed than the runner-up ("car insurance" -> car_insurance.pdf, not
# car_insurance_renewal_2026.pdf).
_CLEAR_WIN = Fraction(1, 5)


class _Candidate(NamedTuple):
    match: dict
    words: tuple[str, ...]

    @property
    def kind(self) -> str:
        return self.match["kind"]


def _same_word(typed: str, name: str) -> bool:
    """A typed word matches a name word when equal, singular/plural of each
    other, a prefix of it (4+ letters) or one typo away (4+ letters)."""
    if typed == name:
        return True
    if typed.isascii() and name.isascii() and stem(typed) == stem(name):
        return True
    if len(typed) >= 4 and name.startswith(typed):
        return True
    return fuzzy_stem_match(typed, name)


def _candidates(user_id: str, documents_only: bool) -> list[_Candidate]:
    found = [_Candidate({"kind": "document", "name": r["filename"],
                         "scope": {"type": "document", "document_id": r["document_id"]},
                         "document_id": r["document_id"], "category": r["category"]},
                        _name_words(r["filename"], True))
             for r in document_manager.list_documents(user_id)]
    if not documents_only:
        found += [_Candidate({"kind": "category", "name": label,
                              "scope": {"type": "category", "label": label}},
                             _name_words(label, False))
                  for label in document_categories.list_categories(user_id)]
    return found


def _prefer_kind(found: list[_Candidate], hint: str | None) -> list[_Candidate]:
    """Only the candidates of the hinted kind — or all of them when none is."""
    kept = [c for c in found if c.kind == hint]
    return kept if hint in ("category", "document") and kept else found


def resolve_target(user_id: str, phrase: str, documents_only: bool = False,
                   hint: str | None = None) -> dict:
    """
    Which of THIS user's documents/categories does `phrase` name?
        {"status": "unique",    "match": <match>}
        {"status": "ambiguous", "candidates": [<match>, ...]}    best first, at most 6
        {"status": "none",      "suggestions": [<match>, ...]}   up to 3 closest; may be empty
    where <match> is
        {"kind": "document"|"category", "name": <filename or label>, "scope": <scope dict>}
        (+ "document_id" and "category" for a document).
    Locked documents ARE matched — the caller shows the unlock prompt for them.
    Only the user's own documents and categories are ever considered.
    `hint` ("category" | "document" | None, from parse_switch_command) settles
    a tie between a category and a document of the same name.
    """
    folded = _fold(phrase)
    without_extension = _EXTENSION.sub(" ", folded)
    typed = _significant(tuple(_WORD.findall(without_extension)))
    if not typed:
        return {"status": "none", "suggestions": []}
    pool = _candidates(user_id, documents_only or without_extension != folded)

    covering, related = [], []
    for candidate in pool:
        hits = sum(any(_same_word(t, n) for n in candidate.words) for t in typed)
        if hits == len(typed):
            covering.append(candidate)
        elif hits:
            related.append((hits, candidate))

    if not covering:
        related.sort(key=lambda r: (-r[0], -Fraction(r[0], len(r[1].words)),
                                    r[1].match["name"].casefold()))
        close = _prefer_kind([c for _, c in related], hint)
        return {"status": "none", "suggestions": [c.match for c in close[:_MAX_SUGGESTIONS]]}

    covering = _prefer_kind(covering, hint)

    def closeness(c: _Candidate) -> Fraction:
        return min(Fraction(1), Fraction(len(typed), len(c.words)))

    covering.sort(key=lambda c: (c.words != typed, -closeness(c), c.match["name"].casefold(), c.kind))
    exact = sum(c.words == typed for c in covering)
    if (exact == 1 or len(covering) == 1
            or closeness(covering[0]) - closeness(covering[1]) >= _CLEAR_WIN):
        return {"status": "unique", "match": covering[0].match}
    return {"status": "ambiguous", "candidates": [c.match for c in covering[:_MAX_CANDIDATES]]}


# --------------------------------------------------------------------------- #
# detect_mentions
# --------------------------------------------------------------------------- #

# A file name without its extension is recognised as a single word only when
# it is this long: "bank" or "id" in a sentence is just a word, "passport" is
# (almost certainly) the file.
_MIN_BARE_NAME_CHARS = 6
_CATEGORY_PREPOSITIONS = frozenset({"in", "from", "within", "under", "inside", "among", "across", "of"})
_CATEGORY_DETERMINERS = frozenset({"my", "the", "all", "our", "these", "those", "every"})
# "in my Bank documents" names the category; so does "the Bank category"
# anywhere, with or without a preposition.
_CATEGORY_NOUNS = frozenset({"documents", "docs", "files", "category", "folder", "section"})
_CATEGORY_TAGS = frozenset({"category", "folder"})

_Span = tuple[int, int]


class _FileName(NamedTuple):
    whole: str                  # lower-cased name with its extension, "" if it has none
    words: tuple[str, ...]      # the words without the extension
    needle: str                 # " car insurance " — "" when the bare name is too generic to count


@lru_cache(maxsize=4096)
def _file_name(filename: str) -> _FileName:
    folded = _fold(filename)
    words = _plain_words(filename, True)
    generic = not words or all(w in _NOISE for w in words) or (
        len(words) == 1 and len(words[0]) < _MIN_BARE_NAME_CHARS)
    return _FileName(folded if _EXTENSION.search(folded) else "", words,
                     "" if generic else f" {' '.join(words)} ")


def _name_char(ch: str) -> bool:
    return ch.isalnum() or ch in "_-" or unicodedata.category(ch).startswith("M")


def _literal_spans(text: str, name: str) -> list[_Span]:
    """Where the whole file name stands in `text`, not inside a longer name."""
    spans, start = [], text.find(name)
    while start != -1:
        end = start + len(name)
        if (start == 0 or not _name_char(text[start - 1])) and (end == len(text) or not _name_char(text[end])):
            spans.append((start, end))
        start = text.find(name, start + 1)
    return spans


def _word_spans(words: list[str], offsets: list[_Span], sequence: tuple[str, ...]) -> list[_Span]:
    """Where `sequence` occurs as consecutive whole words."""
    size = len(sequence)
    return [(offsets[i][0], offsets[i + size - 1][1]) for i in range(len(words) - size + 1)
            if tuple(words[i:i + size]) == sequence]


def _after_preposition(words: list[str], index: int) -> bool:
    """Is words[index] preceded by "<preposition> [my/the/all]"?"""
    start = index
    while start > 0 and index - start < 2 and words[start - 1] in _CATEGORY_DETERMINERS:
        start -= 1
    return start > 0 and words[start - 1] in _CATEGORY_PREPOSITIONS


def _category_spans(words: list[str], offsets: list[_Span], label: tuple[str, ...]) -> list[_Span]:
    """Where the question names the category `label` explicitly."""
    size, spans = len(label), []
    for i in range(len(words) - size + 1):
        if tuple(words[i:i + size]) != label:
            continue
        after = words[i + size] if i + size < len(words) else ""
        if after in _CATEGORY_TAGS:
            last = i + size
        elif _after_preposition(words, i) and (after in _CATEGORY_NOUNS or label[-1] in _CATEGORY_NOUNS):
            last = i + size if after in _CATEGORY_NOUNS else i + size - 1
        else:
            continue
        spans.append((offsets[i][0], offsets[last][1]))
    return spans


def _inside_longer(span: _Span, others: list[_Span]) -> bool:
    start, end = span
    return any(s <= start and end <= e and e - s > end - start for s, e in others)


def detect_mentions(user_id: str, question: str) -> dict:
    """
    Does an ordinary question NAME a specific document or category
    ("what is the policy number in car_insurance.pdf?")?
        {"documents": [document_id, ...], "category": <label> | None, "names": [<display names>]}
    Conservative: only a document whose filename (with or without its
    extension) appears in the question as a whole, or an explicit category
    phrase ("in my Insurance documents", "from the Bank category"), counts.
    An implicit word — "insurance" in "what is my insurance premium" — must
    NOT narrow the search. Empty result when nothing is named.
    """
    text = _fold(question)
    found = list(_WORD.finditer(text))
    nothing = {"documents": [], "category": None, "names": []}
    if not found:
        return nothing
    words = [m.group() for m in found]
    offsets = [m.span() for m in found]
    padded = f" {' '.join(words)} "

    categories: dict[str, list[_Span]] = {}
    for label in document_categories.list_categories(user_id):
        label_words = _plain_words(label, False)
        if label == config.DEFAULT_CATEGORY or all(w in _NOISE for w in label_words):
            continue
        spans = _category_spans(words, offsets, label_words)
        if spans:
            categories[label] = spans
    category_spans = [s for spans in categories.values() for s in spans]

    hits: list[tuple[dict, list[_Span]]] = []
    for record in document_manager.list_documents(user_id):
        name = _file_name(record["filename"])
        spans = _literal_spans(text, name.whole) if name.whole else []
        if name.needle and name.needle in padded:
            spans += _word_spans(words, offsets, name.words)
        if spans:
            hits.append((record, spans))

    # A name inside a longer one that is also named ("insurance" inside
    # "car insurance"), or inside an explicit category phrase ("Insurance" in
    # "in my Insurance documents"), is only part of that longer name.
    specific = []
    for index, (record, spans) in enumerate(hits):
        others = category_spans + [s for j, (_, more) in enumerate(hits) if j != index for s in more]
        if not all(_inside_longer(s, others) for s in spans):
            specific.append((min(spans), record))
    if specific:
        records = [record for _, record in sorted(specific, key=lambda item: item[0])]
        return {"documents": [r["document_id"] for r in records], "category": None,
                "names": [r["filename"] for r in records]}
    if len(categories) == 1:
        label = next(iter(categories))
        return {"documents": [], "category": label, "names": [label]}
    return nothing
