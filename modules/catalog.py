"""
Deterministic answers about the document LIBRARY itself — how many documents
there are, what they're called, which category or language, when uploaded,
which are private — straight from the document index. No AI is involved, so
nothing can be invented, and it works for locked documents too: only their
metadata (the same thing My Documents already shows their owner) is used,
never their contents.

answer_library_question() is a pure function of its arguments — no Flask, no
session, no files, no models, no clock (dates come from the records' own
uploaded_at strings) — so it is safe to call before anything expensive.

Invariants:
  * Hijacking a real question is the worst failure, so the WHOLE question has
    to be a library question. Every pattern is anchored at both ends (after
    polite framing such as "can you ..." or "... please" is peeled off) and
    every name a pattern captures — category, language, document — must
    resolve exactly against the user's own records. "List the documents
    required for a home loan", "what is in my insurance documents" or "how
    many pages are in the policy" therefore go to document search, not here.
  * "for" and "about" are never library words: "what documents do I have for
    car insurance" asks which documents are RELEVANT to something, which only
    document search can answer, so it is left to search.
  * A question with no explicit target ("how many documents do I have?") is
    about the whole library whatever the chat's scope is; only "this
    document" / "this category" / "here" use the scope.
  * Output is the records' own words (file names, category labels, language
    names, dates, counts) inside fixed templates. Document ids, stored names
    and file contents never appear; a locked document shows only what My
    Documents shows: name, category, upload date, pages, languages, "locked".
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial

_MAX_QUESTION_LENGTH = 240   # a library question is short; anything longer is a real question
_LIST_LIMIT = 60             # longer lists are cut, with a pointer to ask one category at a time
_RECENT_LIMIT = 5
_CHOICE_LIMIT = 6            # matches shown when a name is ambiguous
_ECHO_LIMIT = 60

# Every language indicbert/scripts.py can report, so "which documents are in
# Tamil" gets a plain "none" instead of going to search when nothing is Tamil.
_KNOWN_LANGUAGES = ("English", "Hindi", "Marathi", "Bengali", "Assamese", "Gujarati", "Kannada",
                    "Malayalam", "Odia", "Punjabi", "Tamil", "Telugu")


# --------------------------------------------------------------------------- #
# Text handling
# --------------------------------------------------------------------------- #

# Invisible characters carry no meaning for matching. The nukta ("ज़" vs "ज")
# and chandrabindu/anusvara ("हैं" vs "हैँ") are typed inconsistently in Hindi
# and Marathi, so both the question and every pattern use the folded form.
_FOLD = str.maketrans({
    0x200B: None, 0x200C: None, 0x200D: None, 0xFEFF: None, 0x00AD: None,
    0x093C: None, 0x0901: 0x0902,
    0x2018: "'", 0x2019: "'", 0x02BC: "'", 0x201C: '"', 0x201D: '"', 0x201E: '"',
})
_APOSTROPHE_AT_EDGE = re.compile(r"(?<![^\W\d_])'|'(?![^\W\d_])")
_CONTRACTIONS = ((re.compile(r"\bwhat(?:'s|s)\b", re.I), "what is"),
                 (re.compile(r"\bi've\b", re.I), "i have"),
                 (re.compile(r"\bi'd\b", re.I), "i would"))
_TRAILING_PUNCTUATION = " ?!.,;:।"

_LEADING_POLITENESS = re.compile(
    r"(?:please|kindly|pls|plz|hey|hi|hello|ok|okay|so|and|also|then|well|just|quickly"
    r"|(?:can|could|would|will) you(?: please| kindly)?|(?:tell|show) me"
    r"|(?:i want|i need|i would like) to (?:see|know)|let me (?:see|know)|do you know)"
    r"(?:[\s,.;:!?]+|$)", re.I)
_TRAILING_POLITENESS = re.compile(
    r"(?:[\s,.;:!?]+(?:please|pls|plz|thanks|thank you|thx|for me|now|right now|asap))+$", re.I)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text).translate(_FOLD)


def _words(text: str) -> list[str]:
    """Case-folded words: letters, digits and combining marks (so Hindi vowel
    signs stay inside their word) make up a word; spaces, punctuation and
    underscores separate words — "Car_Insurance.pdf" is [car, insurance, pdf]."""
    words: list[str] = []
    current: list[str] = []
    for char in _fold(text).casefold():
        if unicodedata.category(char)[0] in "LNM":
            current.append(char)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def _key(text: str) -> str:
    return " ".join(_words(text))


def _clean(question: str) -> str:
    text = _fold(question)
    for pattern, replacement in _CONTRACTIONS:
        text = pattern.sub(replacement, text)
    text = _APOSTROPHE_AT_EDGE.sub("", text).replace('"', " ").replace("`", " ")
    return re.sub(r"\s+", " ", text).strip().rstrip(_TRAILING_PUNCTUATION)


def _variants(text: str) -> list[str]:
    """The question as typed, then with each leading politeness phrase peeled
    off in turn. "show me" is both politeness ("show me how many...") and a
    list verb ("show me my documents"), so the patterns must see both forms."""
    current = _TRAILING_POLITENESS.sub("", text).rstrip(_TRAILING_PUNCTUATION)
    variants: list[str] = []
    while current and current not in variants:
        variants.append(current)
        lead = _LEADING_POLITENESS.match(current)
        current = current[lead.end():] if lead else ""
    return variants


def _count(n: int, noun: str, plural: str | None = None) -> str:
    return f"{n} {noun if n == 1 else plural or noun + 's'}"


def _join(items: list[str]) -> str:
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _upper_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def _echo(phrase: str) -> str:
    phrase = phrase.strip()
    return phrase if len(phrase) <= _ECHO_LIMIT else phrase[:_ECHO_LIMIT - 3] + "..."


# --------------------------------------------------------------------------- #
# Record fields
# --------------------------------------------------------------------------- #

_DATE = re.compile(r"\s*(\d{4}-\d{2}-\d{2})")
_EARLIEST = datetime.min.replace(tzinfo=timezone.utc)
_EXTENSION = re.compile(r"\.[A-Za-z0-9]{1,5}$")
_FILE_LIKE = re.compile(r"\.(?=[a-z0-9]*[a-z])[a-z0-9]{2,5}$|_", re.I)


def _category(record: dict) -> str:
    category = record.get("category")
    return category.strip() if isinstance(category, str) else ""


def _date(record: dict) -> str:
    match = _DATE.match(str(record.get("uploaded_at") or ""))
    return match.group(1) if match else ""


def _uploaded(record: dict) -> datetime:
    try:
        value = datetime.fromisoformat(str(record.get("uploaded_at") or "").strip())
    except ValueError:
        return _EARLIEST
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _languages(record: dict) -> list[str]:
    found = record.get("languages")
    if not isinstance(found, (list, tuple)):
        return []
    names = [name.strip() for name in found if isinstance(name, str) and name.strip()]
    return list(dict.fromkeys(names))


def _language_keys(record: dict) -> set[str]:
    """What a question may call this document's languages: each label as
    stored ("hindi marathi") and each part of it ("hindi", "marathi") —
    Devanagari text is reported as "Hindi/Marathi" since the script can't tell."""
    keys = set()
    for label in _languages(record):
        keys.add(_key(label))
        keys.update(filter(None, (_key(part) for part in label.split("/"))))
    return keys


def _page_count(record: dict) -> int | None:
    pages = record.get("page_count")
    return pages if isinstance(pages, int) and not isinstance(pages, bool) and pages >= 0 else None


def _name_words(record: dict) -> list[str]:
    return _words(record["filename"])


def _stem_words(record: dict) -> list[str]:
    stem = _EXTENSION.sub("", record["filename"])
    return _words(stem) if stem else []


# --------------------------------------------------------------------------- #
# Filters ("private documents in Insurance") and the library they apply to
# --------------------------------------------------------------------------- #

_DETERMINERS = frozenset({"my", "the", "our", "your", "all", "of"})
_DOCUMENT_NOUNS = frozenset({"document", "documents", "doc", "docs", "file", "files", "upload",
                             "uploads", "paper", "papers"})
# A question about the library asks for documents in the plural; "what is the
# document" or "show the file" is about one particular document.
_PLURAL_NOUNS = frozenset({"documents", "docs", "files", "uploads", "papers"})
_CATEGORY_NOUNS = frozenset({"category", "categories", "folder", "folders"})
# Words that never name one particular document.
_GENERIC = _DETERMINERS | _DOCUMENT_NOUNS | frozenset({
    "a", "an", "it", "this", "that", "these", "those", "them", "one", "pdf", "pdfs", "image",
    "images", "scan", "scans", "thing", "something", "anything", "everything", "current",
    "selected"})
_STATE_OF = {"private": "private", "protected": "private", "password protected": "private",
             "public": "public", "locked": "locked"}
_VAULT_PHRASES = frozenset({("vault",), ("document", "vault"), ("documents", "vault"),
                            ("library",), ("document", "library"), ("documents", "library")})
_THIS_DOCUMENT = re.compile(
    r"(?:this|that|the|current|the current|selected|the selected) (?:document|doc|file|pdf)")
# "in each category", "by category": the whole library, which is what the
# per-category counts and category-ordered lists already show.
_EVERY_CATEGORY = frozenset({"category", "categories", "each category", "every category",
                             "all categories", "all the categories", "all my categories",
                             "folder", "folders", "each folder", "every folder", "all folders"})
_THIS_CATEGORY = re.compile(
    r"(?:this|that|the current|current|the selected|selected) (?:category|folder)")
_CATEGORY_NOUN = re.compile(
    r"(?:(?:my|the|all|all my|all the|our|your|of my|of the) )?(?:custom )?"
    r"(?:categories|category|folders|folder)")


@dataclass(frozen=True)
class _Filter:
    """What a question narrows the library to; an empty filter is the whole
    library. `category` and `language` are display names (labels as stored)."""
    state: str | None = None       # "private" | "public" | "locked"
    category: str | None = None
    language: str | None = None

    @property
    def is_whole_library(self) -> bool:
        return self.state is None and self.category is None and self.language is None

    @property
    def is_category_only(self) -> bool:
        return self.category is not None and self.state is None and self.language is None


def _merge(first: _Filter | None, second: _Filter | None) -> _Filter | None:
    """Both filters at once, or None when they contradict each other ("private
    documents that are public") or ask for a category and a language together."""
    if first is None or second is None:
        return None
    merged = {}
    for field in ("state", "category", "language"):
        a, b = getattr(first, field), getattr(second, field)
        if a and b and a != b:
            return None
        merged[field] = a or b
    if merged["category"] and merged["language"]:
        return None
    return _Filter(**merged)


def _strip_determiners(words: list[str]) -> list[str]:
    start = 0
    while start < len(words) and words[start] in _DETERMINERS:
        start += 1
    return words[start:]


def _describe(wanted: _Filter, n: int) -> str:
    """"private documents in Insurance" — the noun phrase for a filtered count."""
    adjective = f"{wanted.state} " if wanted.state else ""
    place = f" in {wanted.category}" if wanted.category else f" in {wanted.language}" if wanted.language else ""
    return f"{adjective}{'document' if n == 1 else 'documents'}{place}"


class _Library:
    """The user's records in answer order (category order, then file name) and
    the lookups the answers need. Built only once a pattern has matched."""

    def __init__(self, records, locked_ids, category_labels, scope):
        self.locked = {i for i in (locked_ids or ()) if isinstance(i, str)}
        documents = [r for r in (records or ()) if isinstance(r, dict)
                     and isinstance(r.get("filename"), str) and r["filename"].strip()]
        labels: dict[str, str] = {}
        for label in category_labels if isinstance(category_labels, (list, tuple)) else ():
            if isinstance(label, str) and label.strip():
                labels.setdefault(label.strip().casefold(), label.strip())
        # A record filed under a category the label list lacks still counts.
        for label in sorted({_category(r) for r in documents} - {""}, key=str.casefold):
            labels.setdefault(label.casefold(), label)
        self.labels = list(labels.values())
        rank = {_key(label): position for position, label in enumerate(self.labels)}
        self.records = sorted(documents, key=lambda r: (
            rank.get(_key(_category(r)), len(rank)), r["filename"].casefold(),
            r["filename"], str(r.get("document_id"))))
        self.scope = scope if isinstance(scope, dict) else {}
        self._label_words = sorted(((label, _words(label)) for label in self.labels if _words(label)),
                                   key=lambda item: -len(item[1]))
        self._languages = self._language_names()

    def _language_names(self) -> list[tuple[str, list[str]]]:
        """(display name, words) for every language a question may mention:
        the known ones plus whatever the records say, longest name first."""
        names: dict[str, str] = {_key(name): name for name in _KNOWN_LANGUAGES}
        for record in self.records:
            for label in _languages(record):
                names.setdefault(_key(label), label)
                for part in label.split("/"):
                    if _key(part):
                        names.setdefault(_key(part), part.strip())
        return sorted(((display, key.split()) for key, display in names.items() if key),
                      key=lambda item: -len(item[1]))

    # -- record state -------------------------------------------------------

    def is_locked(self, record: dict) -> bool:
        document_id = record.get("document_id")
        return isinstance(document_id, str) and document_id in self.locked

    def is_private(self, record: dict) -> bool:
        return record.get("visibility") == "private" or self.is_locked(record)

    def select(self, wanted: _Filter) -> list[dict]:
        return [r for r in self.records if self._fits(r, wanted)]

    def _fits(self, record: dict, wanted: _Filter) -> bool:
        if wanted.category is not None and _key(_category(record)) != _key(wanted.category):
            return False
        if wanted.state == "private" and not self.is_private(record):
            return False
        if wanted.state == "public" and self.is_private(record):
            return False
        if wanted.state == "locked" and not self.is_locked(record):
            return False
        return wanted.language is None or _key(wanted.language) in _language_keys(record)

    # -- scope --------------------------------------------------------------

    def scope_document(self) -> dict | None:
        if self.scope.get("type") != "document":
            return None
        return next((r for r in self.records if r.get("document_id") == self.scope.get("document_id")), None)

    def scope_category(self, *, from_document: bool = True) -> str | None:
        """The category "this category" means: the scoped category, or (when
        `from_document`) the category of the scoped document."""
        kind = self.scope.get("type")
        if kind == "category" and isinstance(self.scope.get("label"), str):
            return self._label_for(self.scope["label"])
        if kind == "document" and from_document:
            record = self.scope_document()
            return self._label_for(_category(record)) if record else None
        return None

    def _label_for(self, label: str) -> str | None:
        return next((known for known in self.labels if _key(known) == _key(label)), None)

    # -- understanding names ------------------------------------------------

    def subject_filter(self, phrase: str) -> _Filter | None:
        """What "my private insurance documents" or "hindi files" asks about,
        or None when any word of it is unknown — a name must resolve exactly."""
        words = _strip_determiners(_words(phrase))
        if not words or words[-1] not in _PLURAL_NOUNS:
            return None   # "show my insurance" may well ask for its contents
        bare = self._qualified(words[:-1]) if len(words) > 1 else _Filter()
        # Else the noun may be part of a category's own name ("Tax Documents").
        return bare if bare is not None else self._qualified(words)

    def where_filter(self, phrase: str, *, only_category: bool = False) -> _Filter | None:
        """What "in <phrase>" points at: a category, a language, the vault
        itself or (with a scope) "this category" / "here". `only_category` is
        for "what is in ...": "what is in my insurance documents" asks for
        contents, so only "<category>", "the <category> category/folder" or
        "my vault" count there."""
        text = _key(phrase)
        if text in _EVERY_CATEGORY:
            return _Filter()
        if text == "here":
            category = self.scope_category(from_document=False)
            return _Filter(category=category) if category else None
        if _THIS_CATEGORY.fullmatch(text):
            category = self.scope_category()
            return _Filter(category=category) if category else None
        words = text.split()
        core = _strip_determiners(words)
        if tuple(core) in _VAULT_PHRASES:
            return _Filter()
        named_category = bool(core) and core[-1] in _CATEGORY_NOUNS
        if only_category and core != words and not named_category:
            return None   # "what is in my bank" may be about a bank account
        readings = [core]
        if named_category or (not only_category and core and core[-1] in _DOCUMENT_NOUNS):
            readings.insert(0, core[:-1])   # else the noun may be part of the name ("Tax Documents")
        for reading in readings:
            found = self._qualified(reading, allow_state=False)
            if found is not None and (found.category or not (only_category or named_category)):
                return found
        return None

    def _qualified(self, words: list[str], allow_state: bool = True) -> _Filter | None:
        if not words:
            return None
        wanted: _Filter | None = _Filter()
        position = 0
        while position < len(words):
            part = self._take(words[position:], allow_state)
            if part is None:
                return None
            piece, size = part
            wanted = _merge(wanted, piece)
            if wanted is None:
                return None
            position += size
        return wanted

    def _take(self, words: list[str], allow_state: bool) -> tuple[_Filter, int] | None:
        """One state, category or language at the start of `words` (longest
        name first, so "Tax Documents" wins over "Tax")."""
        if allow_state:
            if words[:2] == ["password", "protected"]:
                return _Filter(state="private"), 2
            if words[0] in _STATE_OF:
                return _Filter(state=_STATE_OF[words[0]]), 1
        for label, label_words in self._label_words:
            if words[:len(label_words)] == label_words:
                return _Filter(category=label), len(label_words)
        for name, name_words in self._languages:
            if words[:len(name_words)] == name_words:
                return _Filter(language=name), len(name_words)
        return None

    def find_document(self, phrase: str, *, strict: bool = False) -> tuple[dict | None, str | None] | None:
        """
        Which document `phrase` names: (record, None) for exactly one,
        (None, message) when the name is ambiguous or — only when it plainly
        is a file name — missing, and None when the phrase isn't a document
        name at all ("it", "the policy"), so the question goes to search.
        A name matches the whole file name or the name without its extension,
        else (unless `strict`) a run of whole words inside exactly one name.
        `strict` is for the "how many pages are in ..." wording, which is also
        the shape of a content question: there only a real file name counts.
        """
        text = _key(phrase)
        if _THIS_DOCUMENT.fullmatch(text):
            record = self.scope_document()
            return (record, None) if record else None
        words = _strip_determiners(text.split())
        variants = [words]
        if len(words) > 1 and words[0] in _DOCUMENT_NOUNS:
            variants.append(words[1:])
        if len(words) > 1 and words[-1] in _DOCUMENT_NOUNS:
            variants.append(words[:-1])
        if len(words) > 2 and words[0] in _DOCUMENT_NOUNS and words[-1] in _DOCUMENT_NOUNS:
            variants.append(words[1:-1])
        file_like = bool(_FILE_LIKE.search(phrase.strip()))
        # "it", "the file" name nothing in particular — unless it is spelled like a file name.
        variants = [v for v in variants if v and (file_like or not all(w in _GENERIC for w in v))]
        if not variants or (strict and not file_like):
            return None
        for variant in variants:
            hits = [r for r in self.records if variant in (_name_words(r), _stem_words(r))]
            if hits:
                return self._one_of(hits)
        if not strict:
            for variant in variants:
                if len(" ".join(variant)) < 3:
                    continue
                hits = [r for r in self.records if _contains(_name_words(r), variant)]
                if hits:
                    return self._one_of(hits)
        if file_like:
            return None, f"I couldn't find a document called {_echo(phrase)}."
        return None

    def _one_of(self, hits: list[dict]) -> tuple[dict | None, str | None]:
        if len(hits) == 1:
            return hits[0], None
        lines = [self.line(r, pages=False) for r in hits[:_CHOICE_LIMIT]]
        if len(hits) > _CHOICE_LIMIT:
            lines.append(f"...and {len(hits) - _CHOICE_LIMIT} more.")
        return None, ("More than one of your documents matches that name. Which one do you mean?\n"
                      + "\n".join(lines))

    # -- answers ------------------------------------------------------------

    def line(self, record: dict, *, category: bool = True, languages: bool = False,
             pages: bool = True) -> str:
        """One "- name - Category - 1 page - added 2026-09-30 - locked" line."""
        parts = [record["filename"]]
        if category and _category(record):
            parts.append(_category(record))
        if languages and _languages(record):
            parts.append(", ".join(_languages(record)))
        if pages and _page_count(record) is not None:
            parts.append(_count(_page_count(record), "page"))
        if _date(record):
            parts.append(f"added {_date(record)}")
        if self.is_locked(record):
            parts.append("locked")
        return "- " + " - ".join(parts)

    def _locked_note(self, records: list[dict]) -> str:
        locked = sum(1 for r in records if self.is_locked(r))
        if not locked:
            return ""
        if len(records) == 1:
            return " (it is locked)"
        if locked == len(records):
            return " (all are locked)"
        return f" ({locked} is locked)" if locked == 1 else f" ({locked} are locked)"

    def empty_message(self, wanted: _Filter) -> str:
        if wanted.is_whole_library:
            return "You haven't uploaded any documents yet."
        if wanted.is_category_only:
            return f"There are no documents in {wanted.category} yet."
        return f"You have no {_describe(wanted, 0)}."

    def count_answer(self, wanted: _Filter) -> str:
        records = self.select(wanted)
        if not records:
            return self.empty_message(wanted)
        note = "" if wanted.state == "locked" else self._locked_note(records)
        if not wanted.is_whole_library:
            return f"You have {len(records)} {_describe(wanted, len(records))}{note}."
        if len(records) == 1:
            category = _category(records[0])
            return f"You have 1 document{', in ' + category if category else ''}{note}."
        per_category = Counter(_key(_category(r)) for r in records)
        parts = [f"{per_category[_key(label)]} in {label}" for label in self.labels
                 if per_category.get(_key(label))]
        return f"You have {len(records)} documents: {_join(parts)}{note}."

    def list_answer(self, wanted: _Filter) -> str:
        records = self.select(wanted)
        if not records:
            return self.empty_message(wanted)
        if wanted.is_whole_library:
            header = f"Your documents ({len(records)}):"
        elif wanted.is_category_only:
            header = f"{wanted.category} ({_count(len(records), 'document')}):"
        else:
            header = f"{_upper_first(_describe(wanted, 0))} ({len(records)}):"
        lines = [self.line(r, category=wanted.category is None, languages=wanted.language is not None)
                 for r in records[:_LIST_LIMIT]]
        if len(records) > _LIST_LIMIT:
            rest = f"...and {len(records) - _LIST_LIMIT} more."
            example = next((label for label in self.labels if self.select(_Filter(category=label))), None)
            if wanted.category is None and example:
                rest += f' Ask for one category at a time, for example "list {example} documents".'
            lines.append(rest)
        return header + "\n" + "\n".join(lines)

    def categories_count(self) -> str:
        if not self.labels:
            return "You don't have any categories yet."
        return f"You have {_count(len(self.labels), 'category', 'categories')}: {_join(self.labels)}."

    def categories_list(self) -> str:
        if not self.labels:
            return "You don't have any categories yet."
        per_category = Counter(_key(_category(r)) for r in self.records)
        lines = []
        for label in self.labels:
            documents = per_category.get(_key(label))
            lines.append(f"- {label} - {_count(documents, 'document') if documents else 'no documents'}")
        return f"Your categories ({len(self.labels)}):\n" + "\n".join(lines)

    def languages_overview(self) -> str:
        if not self.records:
            return "You haven't uploaded any documents yet."
        per_language: Counter = Counter()
        unknown = 0
        for record in self.records:
            languages = _languages(record)
            per_language.update(languages)
            unknown += not languages
        if not per_language:
            return "I don't have language information for your documents."
        ranked = sorted(per_language.items(), key=lambda item: (-item[1], item[0].casefold()))
        text = "Languages in your documents:\n" + "\n".join(
            f"- {name} - {_count(n, 'document')}" for name, n in ranked)
        if unknown:
            text += f"\nNo language is recorded for {_count(unknown, 'document')}."
        return text

    def recent_answer(self, *, several: bool) -> str:
        if not self.records:
            return "You haven't uploaded any documents yet."
        newest_first = sorted(self.records, key=_uploaded, reverse=True)   # stable: ties keep name order
        if several:
            return ("Your most recent uploads:\n"
                    + "\n".join(self.line(r) for r in newest_first[:_RECENT_LIMIT]))
        record = newest_first[0]
        text = f"Your most recent upload is {record['filename']}"
        if _category(record):
            text += f" ({_category(record)})"
        if _date(record):
            text += f", uploaded {_date(record)}"
        return text + (". It is locked." if self.is_locked(record) else ".")


def _contains(haystack: list[str], needle: list[str]) -> bool:
    size = len(needle)
    return any(haystack[i:i + size] == needle for i in range(len(haystack) - size + 1))


# --------------------------------------------------------------------------- #
# Patterns — English
# --------------------------------------------------------------------------- #

_WHO = r"(?:i|we|you)"
_HAVE_NOW = (rf"(?:do {_WHO} (?:currently |now )?have|have {_WHO} (?:uploaded|added|saved|stored|got)"
             rf"|did {_WHO} (?:upload|add|save|store))")
_HAVE = (rf"(?:{_HAVE_NOW}|{_WHO} (?:currently |now )?have|{_WHO} (?:uploaded|added|saved|stored)"
         r"|are there|there are)")
_STATE = r"(?:private|public|locked|protected|password protected)"
_PRED = rf"(?:are|is) (?:currently |now )?(?P<pred>{_STATE})"
_TAIL = r"(?:in total|in all|altogether|overall|so far|uploaded|stored|saved)"
_WHERE = r"(?:(?:in|under|within|by|per) (?P<where>.+?)|(?P<here>here))"
_AUX = rf"(?: {_HAVE}| are| is)?"
# The part after the subject of a count/list question. The subject itself is
# captured loosely and resolved strictly (subject_filter), so the pattern only
# has to get the skeleton right.
_REST = rf"(?: {_PRED})?(?: {_TAIL})?(?: {_WHERE})?"
_LIST_VERB = (r"(?:(?:list|show|display|give)(?: me)?(?: (?:a|the))?(?: (?:full|complete))?(?: list of)?"
              r"|(?:a |the )?(?:full |complete )?list of)")
_LATEST = r"(?:latest|newest|most recent|last)"
_NAME = r"(?P<name>.+?)"
_PAGES_OF = r"(?:(?:what is )?the )?(?:number of pages|page count)"


def _narrow(library: _Library, wanted: _Filter | None, match: re.Match) -> _Filter | None:
    """Adds the "... are private", "in <where>" and "here" parts of a match."""
    groups = match.groupdict()
    if groups.get("pred"):
        wanted = _merge(wanted, _Filter(state=_STATE_OF[_key(groups["pred"])]))
    if groups.get("where"):
        wanted = _merge(wanted, library.where_filter(groups["where"]))
    if groups.get("here"):
        wanted = _merge(wanted, library.where_filter("here"))
    return wanted


def _on_count(library: _Library, match: re.Match) -> str | None:
    subject = match.group("subj")
    if _CATEGORY_NOUN.fullmatch(_key(subject)) and not any(
            match.groupdict().get(name) for name in ("pred", "where", "here")):
        return library.categories_count()
    wanted = _narrow(library, library.subject_filter(subject), match)
    return library.count_answer(wanted) if wanted else None


def _on_list(library: _Library, match: re.Match) -> str | None:
    wanted = _narrow(library, library.subject_filter(match.group("subj")), match)
    return library.list_answer(wanted) if wanted else None


def _on_have(library: _Library, match: re.Match) -> str | None:
    """"What do I have (in Insurance)?" — the list, with no subject phrase."""
    wanted = _narrow(library, _Filter(), match)
    return library.list_answer(wanted) if wanted else None


def _on_contents(library: _Library, match: re.Match) -> str | None:
    wanted = library.where_filter(match.group("where"), only_category=True)
    return library.list_answer(wanted) if wanted else None


def _on_categories(library: _Library, match: re.Match) -> str:
    return library.categories_list()


def _on_languages(library: _Library, match: re.Match) -> str:
    return library.languages_overview()


def _on_recent(library: _Library, match: re.Match, *, several: bool) -> str:
    return library.recent_answer(several=several)


def _about_document(library: _Library, match: re.Match, *, strict: bool, describe) -> str | None:
    found = library.find_document(match.group("name"), strict=strict)
    if found is None:
        return None
    record, message = found
    return describe(library, record, match) if record is not None else message


def _describe_upload(library: _Library, record: dict, match: re.Match) -> str:
    name = record["filename"]
    return (f"{name} was uploaded on {_date(record)}." if _date(record)
            else f"I don't have an upload date for {name}.")


def _describe_pages(library: _Library, record: dict, match: re.Match) -> str:
    name, pages = record["filename"], _page_count(record)
    return f"{name} has {_count(pages, 'page')}." if pages is not None else f"I don't have a page count for {name}."


def _describe_category(library: _Library, record: dict, match: re.Match) -> str:
    name, category = record["filename"], _category(record)
    return (f"{name} is in the {category} category." if category
            else f"I don't have a category recorded for {name}.")


def _describe_language(library: _Library, record: dict, match: re.Match) -> str:
    name, languages = record["filename"], _languages(record)
    return f"{name} is in {_join(languages)}." if languages else f"I don't have a language recorded for {name}."


def _describe_status(library: _Library, record: dict, match: re.Match) -> str:
    name = record["filename"]
    asked = _STATE_OF[_key(match.group("state"))]
    locked, private = library.is_locked(record), library.is_private(record)
    if asked == "private":
        if not private:
            return f"No, {name} is public."
        return (f"Yes, {name} is private and locked." if locked
                else f"Yes, {name} is private, but it is unlocked right now.")
    if asked == "public":
        return f"No, {name} is private." if private else f"Yes, {name} is public."
    if locked:
        return f"Yes, {name} is locked."
    return (f"No, {name} is private but unlocked right now." if private
            else f"No, {name} is public, so it is not locked.")


def _on_called(library: _Library, match: re.Match) -> str | None:
    """"What is this document called?" — only ever about the scoped document."""
    record = library.scope_document()
    if record is None or not _THIS_DOCUMENT.fullmatch(_key(match.group("name"))):
        return None
    return f"This document is called {record['filename']}."


def _named(regex: str, describe, *, strict: bool = False):
    return regex, partial(_about_document, strict=strict, describe=describe)


_ENGLISH = [
    # one document, by name or as "this document"
    _named(rf"when (?:was|is) {_NAME} (?:uploaded|added|saved|stored)", _describe_upload),
    _named(rf"when (?:did )?{_WHO} (?:upload|uploaded|add|added|save|saved|store|stored) {_NAME}",
           _describe_upload),
    _named(rf"(?:on )?(?:what|which) (?:date|day) (?:was|is) {_NAME} (?:uploaded|added|saved|stored)",
           _describe_upload),
    _named(rf"(?:what is )?the upload(?:ed)? date (?:of|for) {_NAME}", _describe_upload),
    _named(rf"how many pages (?:does|did) {_NAME} (?:have|contain)", _describe_pages),
    _named(rf"how many pages (?:are )?(?:there )?in {_NAME}", _describe_pages, strict=True),
    _named(rf"{_PAGES_OF} (?:of|for|in) {_NAME}", _describe_pages, strict=True),
    _named(rf"(?:in )?(?:what|which) category (?:is|was) {_NAME}"
           r"(?: (?:in|under|filed in|filed under|kept in|listed under|classified as))?",
           _describe_category),
    _named(rf"(?:what|which) category does {_NAME} (?:belong to|belong in|come under|fall under"
           r"|fit in|fit under|go in|go under)", _describe_category),
    _named(rf"what is the category (?:of|for) {_NAME}", _describe_category),
    _named(rf"is {_NAME} (?:a )?(?:currently |now )?(?P<state>{_STATE})(?: (?:document|file))?",
           _describe_status),
    _named(rf"(?:in )?(?:what|which) languages? (?:is|are) {_NAME}(?: (?:written in|written|in))?",
           _describe_language),
    _named(rf"(?:what|which) languages? does {_NAME} (?:use|have|contain)", _describe_language),
    _named(rf"what is the language (?:of|for) {_NAME}", _describe_language),
    (rf"what is {_NAME} (?:called|named)", _on_called),
    (rf"what is the (?:name|title|file ?name) of {_NAME}", _on_called),
    # recent uploads
    (rf"(?:(?:what|which) (?:is|was) )?(?:my |the )?{_LATEST}(?: uploaded| added)? (?:document|file|upload)",
     partial(_on_recent, several=False)),
    (rf"(?:show|list|give|display)(?: me)? (?:my |the )?{_LATEST}(?: uploaded| added)? "
     r"(?:document|file|upload)", partial(_on_recent, several=False)),
    (r"when did (?:i|we) last (?:upload|add) (?:a |any |the )?(?:document|file|anything|something)",
     partial(_on_recent, several=False)),
    (r"what (?:did|have) (?:i|we) (?:upload|uploaded|add|added) last",
     partial(_on_recent, several=False)),
    (r"what (?:did|have) (?:i|we) last (?:upload|uploaded|add|added)", partial(_on_recent, several=False)),
    (r"what (?:did|have) (?:i|we) (?:(?:most |just )?recently|lately) (?:upload|uploaded|add|added)",
     partial(_on_recent, several=True)),
    (r"what (?:did|have) (?:i|we) (?:upload|uploaded|add|added)(?: most)? (?:recently|lately)",
     partial(_on_recent, several=True)),
    (rf"(?:(?:show|list|give|display)(?: me)? )?(?:my |the )?(?:recent|{_LATEST}|recently (?:uploaded|added))"
     r"(?: uploaded| added)? (?:documents|files|uploads)", partial(_on_recent, several=True)),
    # categories and languages of the whole library
    (r"(?:what|which) (?:custom )?(?:categories|folders)"
     r"(?: do (?:i|we|you) have| are there| exist| are available)?", _on_categories),
    (r"what are (?:my|the|all my|all the) (?:custom )?(?:categories|folders)", _on_categories),
    (r"(?:list|show|display)(?: me)?(?: (?:all|the))?(?: my)?(?: all)? (?:custom )?(?:categories|folders)",
     _on_categories),
    (r"(?:what|which) languages?(?: are| do| is)? (?:all )?(?:my |the |our )?"
     r"(?:documents|docs|files|uploads|papers)(?: (?:written in|in|have|use|contain|are in))?",
     _on_languages),
    (r"(?:what|which) languages? do (?:i|we) have(?: (?:documents?|files?))?(?: in)?", _on_languages),
    # counts and lists
    (rf"how many (?P<subj>.+?){_AUX}{_REST}", _on_count),
    (rf"(?:what is )?(?:the )?(?:total )?number of (?P<subj>.+?){_AUX}{_REST}", _on_count),
    (rf"total (?P<subj>.+?){_AUX}{_REST}", _on_count),
    (rf"{_LIST_VERB} (?P<subj>.+?){_REST}", _on_list),
    (rf"(?:what|which)(?: (?:are|is))? (?P<subj>.+?){_AUX}{_REST}", _on_list),
    (rf"what(?: all)? (?:{_HAVE_NOW})(?: {_TAIL})?(?: {_WHERE})?", _on_have),
    (r"what (?:are|is) (?:(?:stored|saved|uploaded|kept) )?in (?P<where>.+)", _on_contents),
]


# --------------------------------------------------------------------------- #
# Hindi and Marathi — count and list of the whole library, answered in the
# language of the question. Patterns are written in the folded form (no
# nukta, anusvara for chandrabindu): _clean() folds the question the same way.
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class _Tongue:
    empty: str
    one: str                # {category} is " (Insurance)" or ""; {locked} a lock note or ""
    many: str               # {n} {parts} {locked}
    part: str               # {label} {count}
    locked_one: str
    locked_all: str
    locked_some: str        # {k} {be}
    be: tuple[str, str]     # "is"/"are" for {k} of one / several
    header: str             # {n}
    pages: str              # {n}
    added: str              # {date}
    lock_tag: str
    more: str               # {rest}


_HINDI = _Tongue(
    empty="आपने अभी तक कोई दस्तावेज़ अपलोड नहीं किया है।",
    one="आपके पास 1 दस्तावेज़ है{category}{locked}।",
    many="आपके पास कुल {n} दस्तावेज़ हैं: {parts}{locked}।",
    part="{label} में {count}",
    locked_one=" (यह लॉक है)",
    locked_all=" (सभी लॉक हैं)",
    locked_some=" (इनमें से {k} लॉक {be})",
    be=("है", "हैं"),
    header="आपके दस्तावेज़ ({n}):",
    pages="{n} पेज",
    added="{date} को अपलोड",
    lock_tag="लॉक",
    more="...और {rest} दस्तावेज़।",
)
_MARATHI = _Tongue(
    empty="तुम्ही अजून कोणतेही कागदपत्र अपलोड केलेले नाही.",
    one="तुमच्याकडे 1 कागदपत्र आहे{category}{locked}.",
    many="तुमच्याकडे एकूण {n} कागदपत्रे आहेत: {parts}{locked}.",
    part="{label} मध्ये {count}",
    locked_one=" (ते लॉक आहे)",
    locked_all=" (सर्व लॉक आहेत)",
    locked_some=" (त्यापैकी {k} लॉक {be})",
    be=("आहे", "आहेत"),
    header="तुमची कागदपत्रे ({n}):",
    pages="{n} पेज",
    added="{date} रोजी अपलोड",
    lock_tag="लॉक",
    more="...आणखी {rest} कागदपत्रे.",
)


def _indic_count(library: _Library, match: re.Match, *, tongue: _Tongue) -> str:
    records = library.records
    if not records:
        return tongue.empty
    locked = sum(1 for r in records if library.is_locked(r))
    if not locked:
        note = ""
    elif len(records) == 1:
        note = tongue.locked_one
    elif locked == len(records):
        note = tongue.locked_all
    else:
        note = tongue.locked_some.format(k=locked, be=tongue.be[0 if locked == 1 else 1])
    if len(records) == 1:
        category = _category(records[0])
        return tongue.one.format(category=f" ({category})" if category else "", locked=note)
    per_category = Counter(_key(_category(r)) for r in records)
    parts = [tongue.part.format(label=label, count=per_category[_key(label)])
             for label in library.labels if per_category.get(_key(label))]
    return tongue.many.format(n=len(records), parts=", ".join(parts), locked=note)


def _indic_list(library: _Library, match: re.Match, *, tongue: _Tongue) -> str:
    records = library.records
    if not records:
        return tongue.empty
    lines = []
    for record in records[:_LIST_LIMIT]:
        parts = [record["filename"]]
        if _category(record):
            parts.append(_category(record))
        if _page_count(record) is not None:
            parts.append(tongue.pages.format(n=_page_count(record)))
        if _date(record):
            parts.append(tongue.added.format(date=_date(record)))
        if library.is_locked(record):
            parts.append(tongue.lock_tag)
        lines.append("- " + " - ".join(parts))
    if len(records) > _LIST_LIMIT:
        lines.append(tongue.more.format(rest=len(records) - _LIST_LIMIT))
    return tongue.header.format(n=len(records)) + "\n" + "\n".join(lines)


_HI_NOUN = (r"(?:दस्तावेज(?:ों|ो|ें)?|डॉक्यूमेंट(?:्स|स)?|डाक्यूमेंट(?:्स|स)?|फाइल(?:ें|ों|े|ो)?"
            r"|कागजात|कागज(?:ों|ो)?)")
_HI_SHOW = (r"(?:दिखाओ|दिखाइए|दिखाइये|दिखाएं|दिखाए|दिखाना|दिखा\s+(?:दो|दीजिए|दीजिये|दें)"
            r"|बताओ|बताइए|बताइये|बताएं|बताए|बता\s+(?:दो|दीजिए|दीजिये|दें)|दीजिए|दीजिये|दें)")
_HI_ASK = r"(?:बताओ|बताइए|बताइये|बताएं|बताए)"
_HI_BEFORE = r"(?:(?:कृपया|जरा|मुझे|अभी|बताओ|बताइए|बताइये|बताएं|बताए)\s+)*"
_HI_AFTER = r"(?:\s+(?:कृपया|जरा|अभी|जल्दी))*"
_HI_MY = r"(?:(?:मेरे|मेरी|मेरा|हमारे|हमारी)\s+)?"
_HI_ALL = r"(?:(?:सभी|सारे|सारी|सब)\s+)?"
_HI_IS = r"(?:हैं|है)"
_HI_WHICH = r"कौन(?:[\s-]*कौन)?\s*(?:से|सी)"

_MR_NOUN = (r"(?:कागदपत्रे|कागदपत्र|कागदपत्रें|फाईल्स|फाइल्स|फाईल|फाइल|डॉक्युमेंट्स|डॉक्यूमेंट्स"
            r"|डॉक्युमेंट|डॉक्यूमेंट)")
_MR_OF = (r"(?:कागदपत्रांची|कागदपत्रांचे|कागदपत्रांचा|फाईल्सची|फाइल्सची|फाईल्सचे|फाइल्सचे"
          r"|डॉक्युमेंट्सची|डॉक्यूमेंट्सची)")
_MR_SHOW = r"(?:दाखवा|दाखव|दाखवू|सांगा|सांग|द्या|दे)"
_MR_BEFORE = r"(?:(?:कृपया|मला|सांगा|सांग)\s+)*"
_MR_MY = r"(?:(?:माझी|माझे|माझ्या|माझा)\s+)?"
_MR_ALL = r"(?:(?:सर्व|सगळी|सगळे|सगळ्या)\s+)?"
_MR_IS = r"(?:आहेत|आहे)"

_INDIC = [
    # Hindi: how many
    (rf"{_HI_BEFORE}{_HI_MY}(?:पास\s+)?(?:कुल\s+)?(?:मैंने\s+)?(?:कितने|कितनी)\s+{_HI_NOUN}"
     rf"(?:\s+(?:अपलोड|जमा)(?:\s+(?:किए|किये|की|हुए|हुई))?)?(?:\s+(?:हुए\s+)?{_HI_IS})?"
     rf"(?:\s+(?:मेरे|हमारे)\s+पास)?(?:\s+{_HI_ASK})?{_HI_AFTER}", partial(_indic_count, tongue=_HINDI)),
    (rf"{_HI_BEFORE}{_HI_MY}{_HI_ALL}{_HI_NOUN}\s+(?:की|के)\s+(?:कुल\s+)?संख्या"
     rf"(?:\s+(?:कितनी|क्या)(?:\s+है)?|\s+है)?(?:\s+{_HI_ASK})?{_HI_AFTER}",
     partial(_indic_count, tongue=_HINDI)),
    (rf"{_HI_BEFORE}{_HI_MY}(?:पास\s+)?{_HI_NOUN}\s+(?:कितने|कितनी)\s+{_HI_IS}{_HI_AFTER}",
     partial(_indic_count, tongue=_HINDI)),
    # Hindi: list
    (rf"{_HI_BEFORE}{_HI_MY}{_HI_ALL}{_HI_NOUN}\s+{_HI_SHOW}{_HI_AFTER}",
     partial(_indic_list, tongue=_HINDI)),
    (rf"{_HI_BEFORE}{_HI_SHOW}\s+{_HI_MY}{_HI_ALL}{_HI_NOUN}{_HI_AFTER}",
     partial(_indic_list, tongue=_HINDI)),
    (rf"{_HI_BEFORE}{_HI_MY}{_HI_ALL}{_HI_NOUN}\s+(?:की|के)\s+(?:सूची|सूचि|लिस्ट)"
     rf"(?:\s+{_HI_SHOW})?{_HI_AFTER}", partial(_indic_list, tongue=_HINDI)),
    (rf"{_HI_BEFORE}{_HI_MY}(?:पास\s+)?{_HI_WHICH}\s+{_HI_NOUN}\s+{_HI_IS}(?:\s+{_HI_ASK})?{_HI_AFTER}",
     partial(_indic_list, tongue=_HINDI)),
    (rf"{_HI_BEFORE}{_HI_MY}(?:पास\s+)?{_HI_NOUN}\s+{_HI_WHICH}\s+{_HI_IS}(?:\s+{_HI_ASK})?{_HI_AFTER}",
     partial(_indic_list, tongue=_HINDI)),
    # Marathi: how many
    (rf"{_MR_BEFORE}(?:(?:माझ्याकडे|तुमच्याकडे|आपल्याकडे|मी)\s+)?(?:एकूण\s+)?{_MR_MY}किती\s+{_MR_NOUN}"
     r"(?:\s+(?:अपलोड|जमा)(?:\s+(?:केली|केले|केलेली|केलेले|केल्या|केलीत))?)?"
     rf"(?:\s+{_MR_IS})?(?:\s+माझ्याकडे)?(?:\s+(?:सांगा|सांग))?", partial(_indic_count, tongue=_MARATHI)),
    (rf"{_MR_BEFORE}{_MR_MY}{_MR_ALL}{_MR_OF}\s+(?:एकूण\s+)?संख्या"
     rf"(?:\s+(?:किती|काय)(?:\s+आहे)?|\s+आहे)?(?:\s+(?:सांगा|सांग))?",
     partial(_indic_count, tongue=_MARATHI)),
    # Marathi: list
    (rf"{_MR_BEFORE}{_MR_MY}{_MR_ALL}{_MR_NOUN}\s+{_MR_SHOW}", partial(_indic_list, tongue=_MARATHI)),
    (rf"{_MR_BEFORE}{_MR_MY}{_MR_ALL}{_MR_OF}\s+(?:यादी|सूची|लिस्ट)(?:\s+{_MR_SHOW})?",
     partial(_indic_list, tongue=_MARATHI)),
    (rf"{_MR_BEFORE}(?:(?:माझ्याकडे|तुमच्याकडे|आपल्याकडे)\s+)?(?:कोणती|कोणते)\s+{_MR_NOUN}\s+{_MR_IS}"
     r"(?:\s+(?:सांगा|सांग))?", partial(_indic_list, tongue=_MARATHI)),
]

_PATTERNS = [(re.compile(regex, re.I), handler) for regex, handler in _ENGLISH + _INDIC]


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def answer_library_question(question: str, records: list[dict], *, locked_ids=frozenset(),
                            category_labels: list[str] | None = None,
                            scope: dict | None = None) -> str | None:
    """
    Returns the answer text when `question` is about the library itself,
    otherwise None (the question then goes to document search as usual).

    records         ALL of the user's document index records (locked included)
    locked_ids      document_ids that are locked right now
    category_labels every category the user has, built-in and custom, in order
    scope           the chat's current scope dict ({"type": "all"} |
                    {"type": "category", "label"} | {"type": "document",
                    "document_id"}); a question with no explicit target
                    ("how many documents do I have?") is about the whole
                    library, only "this document" / "this category" / "here"
                    use the scope
    """
    if not isinstance(question, str):
        return None
    text = _clean(question)
    if not text or len(text) > _MAX_QUESTION_LENGTH:
        return None
    library = None
    for variant in _variants(text):
        for pattern, handler in _PATTERNS:
            match = pattern.fullmatch(variant)
            if match is None:
                continue
            if library is None:
                library = _Library(records, locked_ids, category_labels, scope)
            answer = handler(library, match)
            if answer is not None:
                return answer
    return None
