"""
The signed-in user's chats, kept until they press "Clear chat":

    data/users/<user_id>/chat/history.json                    "Chat with My Documents"
    data/users/<user_id>/chat/documents/<document_id>.json    one document's own chat

Each is a list of Message.to_dict() rows, oldest first. Nothing is ever dropped
except by clear(). Same rules as alerts/completion_store.py: only this user's own
files are read or written, writes replace a file atomically, and a damaged file
starts afresh instead of taking the chat page down.

Password-protected documents (Private + password): their chat is kept "under the
lock", not edited:
  * a document's own chat is only handed out while the document is unlocked
    (document_access(); the same access_control.can_view rule as its chat page), and
    app.py relocks it as soon as the user leaves its pages;
  * an answer in the main chat drawn from such a document is saved in full, tagged
    with the document (`locked_by`), and readable() shows it only while every one of
    those documents is unlocked — otherwise a "Locked" placeholder stands in its place.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid

import config
from chat_history.models import Message, now

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_DOCUMENT_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def history_path(user_id: str, document_id: str | None = None) -> str:
    base = os.path.join(config.USERS_DIR, user_id, "chat")
    if document_id is None:
        return os.path.join(base, "history.json")
    if not _DOCUMENT_ID.fullmatch(document_id):  # it becomes a file name
        raise ValueError(f"Not a document id: {document_id!r}")
    return os.path.join(base, "documents", f"{document_id}.json")


def _read(path: str) -> list:
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        logger.exception("Could not read %s", path)
        return []
    return data if isinstance(data, list) else []


def _write(path: str, rows: list) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + f".{uuid.uuid4().hex[:8]}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    os.replace(tmp_path, path)


def append(user_id: str, *messages: Message, document_id: str | None = None) -> None:
    """Adds messages to the end of a chat (several at once in one write)."""
    path = history_path(user_id, document_id)
    with _lock:
        _write(path, _read(path) + [message.to_dict() for message in messages])


def replace_last_assistant(user_id: str, message: Message, document_id: str | None = None) -> bool:
    """Replaces the LAST saved message with a new assistant one — used for a "not
    helpful" regenerate, so the chat keeps only the final answer instead of both.
    Does nothing and returns False when the last message isn't an assistant answer
    (the chat was cleared, or this is somehow the very first message); the caller
    then falls back to a normal append so the turn is never silently dropped."""
    path = history_path(user_id, document_id)
    with _lock:
        rows = _read(path)
        if not rows or rows[-1].get("role") != "assistant":
            return False
        rows[-1] = message.to_dict()
        _write(path, rows)
        return True


def truncate_at_question(user_id: str, turn: int, original: str, document_id: str | None = None) -> bool:
    """An edited question: forgets that question and everything after it, so the edited
    one is saved in its place (record_turn appends it) and the chat's follow-up context
    (modules/conversation_context) no longer sees the old one.

    `turn` is the question's position among the chat's questions (0 = the first), as
    the browser counts them; `original` its text before the edit. When the question at
    `turn` doesn't have that text (the browser showed a question that was never saved —
    a request that failed), the last saved question with that text is used instead.
    Returns False, changing nothing, when no saved question matches."""
    path = history_path(user_id, document_id)
    with _lock:
        rows = _read(path)
        questions = [i for i, row in enumerate(rows)
                     if isinstance(row, dict) and row.get("role") == "user" and isinstance(row.get("text"), str)]
        same = [i for i in questions if rows[i]["text"].strip() == original.strip()]
        if 0 <= turn < len(questions) and questions[turn] in same:
            cut = questions[turn]
        elif same:
            cut = same[-1]
        else:
            return False
        _write(path, rows[:cut])
        return True


def load(user_id: str, document_id: str | None = None) -> list[dict]:
    """Every saved message of a chat, oldest first, as dicts — as stored, nothing
    hidden: what may be SHOWN is document_access() / readable()."""
    path = history_path(user_id, document_id)
    with _lock:
        rows = _read(path)
    return [message.to_dict() for message in map(Message.from_dict, rows) if message is not None]


def clear(user_id: str, document_id: str | None = None) -> None:
    path = history_path(user_id, document_id)
    with _lock:
        if os.path.exists(path):
            os.remove(path)


# --------------------------------------------------------------------------- #
# Password-protected documents
# --------------------------------------------------------------------------- #

def _is_protected(record: dict) -> bool:
    return record.get("visibility") == "private" and bool(record.get("auth_enabled"))


def _protected_documents(user_id: str) -> list[dict]:
    from modules import document_manager  # here, not at the top: no import cycle with modules/rag

    return [record for record in document_manager.list_documents(user_id) if _is_protected(record)]


def _locked_by(user_id: str, result: dict) -> list[str]:
    """The password-protected documents an answer may hold content of: its sources
    (by name — a public namesake counts too, the safe side) and the document it was
    asked inside. The unlock prompt itself holds nothing."""
    if (result.get("event") or {}).get("type") == "locked":
        return []
    protected = _protected_documents(user_id)
    names = {source.get("filename") for source in result.get("sources") or []}
    scoped = (result.get("scope") or {}).get("document_id")
    return sorted({record["document_id"] for record in protected
                   if record["filename"] in names or record["document_id"] == scoped})


def locked_placeholder(names: list[str]) -> str:
    which = ", ".join(names) if names else "a password-protected document"
    return f"Locked — this answer is from {which}. Unlock it to see the answer."


def readable(user_id: str, messages: list[dict]) -> list[dict]:
    """The main chat as it may be shown NOW: an answer from a password-protected
    document that is locked in this session is replaced by a placeholder
    ("locked": True). Needs the request's session (access_control)."""
    from modules import access_control, document_manager

    names = {record["document_id"]: record["filename"] for record in document_manager.list_documents(user_id)}
    shown = []
    for message in messages:
        locked = [doc_id for doc_id in message.get("locked_by") or []
                  if not access_control.is_unlocked(user_id, doc_id)]
        if locked:
            message = {**message, "text": locked_placeholder([names[d] for d in locked if d in names]),
                       "locked": True}
        message.pop("locked_by", None)  # internal: which documents, not for the browser
        shown.append(message)
    return shown


def document_access(user_id: str, document_id: str) -> str | None:
    """None when `user_id` may read `document_id`'s chat right now; otherwise why not:
    "locked" (password-protected and not unlocked in this session) or "not_found"
    (no such document, or one this user may never see — existence is not revealed)."""
    from modules import access_control, document_manager

    if not _DOCUMENT_ID.fullmatch(document_id or ""):
        return "not_found"
    found = document_manager.get_any_document(document_id)
    if found is None:
        return "not_found"
    owner_id, record = found
    if access_control.can_view(user_id, owner_id, record):
        return None
    return "locked" if _is_protected(record) else "not_found"


# --------------------------------------------------------------------------- #
# Deleting every chat at once (the profile menu's "Delete all chats")
# --------------------------------------------------------------------------- #

def _kept_main_rows(rows: list, protected: set[str]) -> list:
    """The main chat's question-and-answer pairs whose answer came from a document that
    is password-protected now — kept for the user to delete themselves."""
    kept, i = [], 0
    while i < len(rows):
        pair = [rows[i]]
        if rows[i].get("role") == "user" and i + 1 < len(rows) and rows[i + 1].get("role") == "assistant":
            pair.append(rows[i + 1])
            i += 1
        i += 1
        answer = pair[-1]
        if answer.get("role") == "assistant" and set(answer.get("locked_by") or []) & protected:
            kept.extend(pair)
    return kept


def delete_all(user_id: str) -> dict:
    """
    Deletes all of this user's chats — the main chat and every document's own chat —
    EXCEPT what belongs to a password-protected document: its own chat, and the main
    chat's answers drawn from it. Those the user deletes themselves, from inside the
    document once it is unlocked (or with its own "Clear chat").
    Returns {"deleted": chats deleted, "kept": names of the protected documents whose
    chat was kept, "kept_ids": their ids, "kept_main": main-chat answers kept}.
    """
    from modules import document_manager

    protected = {record["document_id"] for record in _protected_documents(user_id)}
    deleted, kept_ids, kept_main = 0, [], 0

    main = history_path(user_id)
    with _lock:
        rows = _read(main)
        if rows:
            keep = _kept_main_rows(rows, protected)
            kept_main = sum(1 for row in keep if row.get("role") == "assistant")
            if len(keep) < len(rows):
                deleted += 1
                if keep:
                    _write(main, keep)
                else:
                    os.remove(main)

    folder = os.path.dirname(history_path(user_id, "x"))
    names = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    for name in names:
        document_id, ext = os.path.splitext(name)
        if ext != ".json" or not _DOCUMENT_ID.fullmatch(document_id):
            continue
        found = document_manager.get_any_document(document_id)
        if found is not None and _is_protected(found[1]):
            kept_ids.append(document_id)
            continue
        with _lock:
            path = os.path.join(folder, name)
            if os.path.exists(path):
                os.remove(path)
                deleted += 1

    titles = {}
    for document_id in kept_ids:
        found = document_manager.get_any_document(document_id)
        titles[document_id] = found[1]["filename"] if found else document_id
    for document_id in {d for row in _read(main) for d in row.get("locked_by") or []} - set(kept_ids):
        found = document_manager.get_any_document(document_id)
        if found is not None and _is_protected(found[1]):
            titles[document_id] = found[1]["filename"]
    return {"deleted": deleted, "kept": sorted(titles.values(), key=str.casefold),
            "kept_ids": sorted(kept_ids), "kept_main": kept_main}


# --------------------------------------------------------------------------- #
# Recording an answered question
# --------------------------------------------------------------------------- #

def record_turn(user_id: str, question: str, result: dict, asked_at: str | None = None,
                document_id: str | None = None, regenerate: bool = False) -> None:
    """
    Saves one question and its answer (a rag answer_question* result): one user
    message, one assistant message — to the main chat, or to `document_id`'s own chat.

    regenerate=True (a "not helpful" retry of the very same question): replaces the
    last saved assistant message in place instead of adding a second question+answer
    pair, so re-opening the chat later shows only the final, hopefully better, answer
    — not the rejected one followed by the retry. Falls back to a normal append when
    there is nothing to replace (replace_last_assistant), so the turn is never lost.

    Never raises: a history that cannot be written must not cost the user their
    answer. A user without a folder of their own (no real account: a script, a test)
    is not recorded.
    """
    if not os.path.isdir(os.path.join(config.USERS_DIR, user_id)):
        return
    try:
        switched = (result.get("event") or {}).get("type") == "switched"
        answer = Message("assistant", result.get("answer") or "", sources=result.get("sources") or None,
                         kind="switch" if switched else None,
                         locked_by=None if document_id else (_locked_by(user_id, result) or None))
        if regenerate and replace_last_assistant(user_id, answer, document_id=document_id):
            return
        append(user_id, Message("user", question, timestamp=asked_at or now()), answer, document_id=document_id)
    except Exception:
        logger.exception("Could not save the chat turn to the history")
