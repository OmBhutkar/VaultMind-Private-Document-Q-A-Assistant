"""
Which document, category or reminder a command means.

    find_document(user_id, ref, chat) -> Found
        "it" / "this" / ""   the document of this chat, or the one just talked about
        "car_insurance.pdf", "car insurance"   its file name (chat_scope.resolve_target)
        "my passport", "the electricity bill"  its type or its contents, when the file
                                               name doesn't say (never a locked
                                               document's contents)
    find_in_bin(user_id, ref, chat) -> Found       the Recycle bin's documents
    find_category(user_id, name) -> (label | None, existing?)
    find_reminders(user_id, ref) -> [entry, ...]
    remember(user_id, chat, document_id)           "it" in the next command
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime

from modules import chat_scope, document_categories, document_manager, retrieval
from modules import query_processing as qp

_PRONOUN = re.compile(r"^(?:it|this|that|these|those|same|the\s+same|this\s+one|that\s+one|"
                      r"(?:this|that|the|my)\s+(?:document|doc|file|pdf|one|scan|copy))$", re.IGNORECASE)
_FILLER = re.compile(r"^(?:my|the|this|that|our|a|an|your)\s+|\s+(?:document|doc|file|pdf|scan|copy|one)$",
                     re.IGNORECASE)
_MAX_CHOICES = 6
_RECENT_SECONDS = 30 * 60

_last: dict = {}             # (user_id, chat key) -> (document_id, when)
_last_lock = threading.Lock()


@dataclass
class Found:
    status: str                                   # unique | ambiguous | none | unknown_context
    record: dict | None = None
    candidates: list[dict] = field(default_factory=list)


def clean_ref(ref: str) -> str:
    ref = " ".join((ref or "").split()).strip(" ,.?!\"'“”")
    previous = None
    while previous != ref:
        previous = ref
        ref = _FILLER.sub("", ref).strip()
    return ref


def is_pronoun(ref: str) -> bool:
    raw = " ".join((ref or "").split()).strip(" ,.?!")
    return not clean_ref(ref) or bool(_PRONOUN.match(raw))


def remember(user_id: str, chat: dict, document_id: str) -> None:
    with _last_lock:
        _last[(user_id, chat.get("key"))] = (document_id, time.time())


def _from_history(user_id: str, chat: dict) -> tuple[str | None, float]:
    """The one document the latest answer came from (and when), if it was one."""
    from chat_history import store
    document_id = chat.get("document_id") if chat.get("key") != "main" else None
    try:
        messages = store.load(user_id, document_id)
    except Exception:
        return None, 0.0
    for message in reversed(messages[-8:]):
        if message.get("role") != "assistant":
            continue
        ids = {s.get("document_id") for s in message.get("sources") or [] if s.get("document_id")}
        if not ids:
            continue
        try:
            when = datetime.fromisoformat(message.get("timestamp") or "").timestamp()
        except ValueError:
            when = 0.0
        return (ids.pop() if len(ids) == 1 else None), when
    return None, 0.0


def context_document_id(user_id: str, chat: dict) -> str | None:
    if chat.get("document_id"):
        return chat["document_id"]
    with _last_lock:
        acted = _last.get((user_id, chat.get("key")))
    talked, talked_at = _from_history(user_id, chat)
    if acted and time.time() - acted[1] < _RECENT_SECONDS and acted[1] >= talked_at:
        return acted[0]
    return talked


def _content_matches(user_id: str, phrase: str) -> list[dict]:
    """Documents whose type, name or opening text holds every word of `phrase`
    ("my passport" -> scan_0042.pdf, an Identity document reading "PASSPORT")."""
    words = [w for w in qp.content_terms(phrase) if w not in {"document", "file"}]
    if not words:
        return []
    category = qp.detect_category(phrase)
    locked = retrieval.locked_document_ids(user_id)
    every, nearly = [], []
    for record in document_manager.list_documents(user_id):
        hay = set(qp.content_terms(f"{record['filename'].replace('_', ' ')} {record['category']}"))
        if record["document_id"] not in locked:      # never a locked document's contents
            pages = document_manager.get_document_text(user_id, record["document_id"]) or []
            hay |= set(qp.content_terms(" ".join(p.get("text") or "" for p in pages)[:2500]))
        hits = sum(any(qp.fuzzy_stem_match(w, h) for h in hay) for w in words)
        if hits == len(words):
            every.append(record)
        elif category and record["category"] == category and hits >= len(words) - 1:
            nearly.append(record)
    # A document holding every word beats one that only shares the kind of document.
    return every or nearly


def find_document(user_id: str, ref: str, chat: dict) -> Found:
    if is_pronoun(ref):
        document_id = context_document_id(user_id, chat)
        record = document_manager.get_document(user_id, document_id) if document_id else None
        return Found("unique", record) if record else Found("unknown_context")
    phrase = clean_ref(ref)
    # Words that only name a KIND of document ("my insurance", "the policy") mean every
    # document of that kind: with two insurance policies that is a question, not a pick.
    terms = set(qp.content_terms(phrase))
    category = qp.detect_category(phrase)
    if category and terms and terms <= {qp.stem(w) for w in qp._CATEGORY_TRIGGERS.get(category, ())}:
        same_kind = [r for r in document_manager.list_documents(user_id) if r["category"] == category]
        if len(same_kind) == 1:
            return Found("unique", same_kind[0])
        if len(same_kind) > 1:
            return Found("ambiguous", candidates=same_kind[:_MAX_CHOICES])
    resolved = chat_scope.resolve_target(user_id, phrase, documents_only=True)
    if resolved["status"] == "unique":
        record = document_manager.get_document(user_id, resolved["match"]["document_id"])
        if record:
            return Found("unique", record)
    if resolved["status"] == "ambiguous":
        records = [document_manager.get_document(user_id, m["document_id"]) for m in resolved["candidates"]]
        return Found("ambiguous", candidates=[r for r in records if r][:_MAX_CHOICES])
    by_content = _content_matches(user_id, phrase)
    if len(by_content) == 1:
        return Found("unique", by_content[0])
    if by_content:
        return Found("ambiguous", candidates=by_content[:_MAX_CHOICES])
    suggestions = [document_manager.get_document(user_id, m["document_id"])
                   for m in resolved.get("suggestions", []) if m.get("document_id")]
    return Found("none", candidates=[r for r in suggestions if r])


def find_in_bin(user_id: str, ref: str, chat: dict) -> Found:
    from recycle_bin import store as recycle_bin

    entries = recycle_bin.entries(user_id)
    if not entries:
        return Found("none")
    if is_pronoun(ref):
        with _last_lock:
            acted = _last.get((user_id, chat.get("key")))
        recent = next((e for e in entries if acted and e["document_id"] == acted[0]), None)
        if recent:
            return Found("unique", recent)
        return Found("unique", entries[0]) if len(entries) == 1 else Found("ambiguous", candidates=entries[:_MAX_CHOICES])
    words = [w for w in re.findall(r"[a-z0-9]+", clean_ref(ref).lower()) if w not in {"pdf", "deleted", "old"}]
    matches = []
    for entry in entries:
        name_words = re.findall(r"[a-z0-9]+", f"{entry['filename']} {entry.get('category', '')}".lower())
        if words and all(any(chat_scope._same_word(w, n) for n in name_words) for w in words):
            matches.append(entry)
    if len(matches) == 1:
        return Found("unique", matches[0])
    if matches:
        return Found("ambiguous", candidates=matches[:_MAX_CHOICES])
    return Found("none", candidates=entries[:3])


def find_category(user_id: str, name: str) -> tuple[str | None, bool]:
    """(the existing category `name` means, True) — or (a cleaned new label, False)."""
    name = " ".join((name or "").split()).strip(" .\"'“”")
    name = re.sub(r"\s+(?:category|folder|section|documents?|files?)$", "", name, flags=re.IGNORECASE).strip()
    if not name:
        return None, False
    labels = document_categories.list_categories(user_id)
    for label in labels:
        if label.casefold() == name.casefold():
            return label, True
    typed = re.findall(r"[a-z0-9]+", name.lower())
    close = [label for label in labels
             if len(re.findall(r"[a-z0-9]+", label.lower())) == len(typed)
             and all(chat_scope._same_word(t, n) for t, n in zip(typed, re.findall(r"[a-z0-9]+", label.lower())))]
    if len(close) == 1:
        return close[0], True
    return name[:1].upper() + name[1:], False


def find_reminders(user_id: str, ref: str) -> list[dict]:
    from alerts import custom_reminders

    entries = custom_reminders.entries(user_id)
    words = [w for w in re.findall(r"[a-z0-9]+", clean_ref(ref).lower()) if w not in {"my", "the", "all"}]
    if not words:
        return entries
    names = {r["document_id"]: r["filename"] for r in document_manager.list_documents(user_id)}
    found = []
    for entry in entries:
        hay = re.findall(r"[a-z0-9]+", f"{entry.get('title', '')} {names.get(entry['document_id'], '')}".lower())
        if all(any(chat_scope._same_word(w, h) for h in hay) for w in words):
            found.append(entry)
    return found
