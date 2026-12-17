"""
Permission decisions for cross-user document access (Public/Private sharing).

Single chokepoint for "can THIS session view/query THAT document", the same
way modules/vector_store.py is the only module that talks to Chroma and
modules/security.py is the only place identity comes from. Every route and
every RAG entry point that deals with another user's document must go
through can_view() here rather than re-deriving the rule itself.

Unlock state and failed-attempt counters live in the signed Flask session —
never trusted from the client body, and not forgeable without the app's
secret key (see modules/security.py).
"""

from __future__ import annotations

import re
import time

from flask import session

PIN_PATTERN = re.compile(r"^\d{4}$")

MAX_ATTEMPTS = 5
LOCKOUT_SECONDS = 60


def verify_pin(pin: str) -> bool:
    """Format check only — a document password must be exactly 4 digits."""
    return bool(PIN_PATTERN.match(pin or ""))


def _key(owner_id: str, document_id: str) -> str:
    return f"{owner_id}:{document_id}"


def is_unlocked(owner_id: str, document_id: str) -> bool:
    return _key(owner_id, document_id) in session.get("unlocked_documents", [])


def mark_unlocked(owner_id: str, document_id: str) -> None:
    key = _key(owner_id, document_id)
    unlocked = list(session.get("unlocked_documents", []))
    if key not in unlocked:
        unlocked.append(key)
    session["unlocked_documents"] = unlocked
    reset_failed_attempts(owner_id, document_id)


def relock_all_except(document_id: str | None) -> None:
    """
    Revokes every unlock in this session except `document_id`'s (None
    revokes them all) — the "temporary" half of document authentication:
    unlocking a document is only good while the user stays on that
    document's own pages. app.py calls this server-side on every page
    navigation, rather than relying on a browser "page is closing" signal,
    which raced the reload that follows a successful unlock and relocked the
    document straight away. Logout already wipes everything (session.clear()).

    Deliberately does NOT touch the failed-attempt/lockout counters — those
    must survive navigation, otherwise a script could dodge the lockout in
    record_failed_attempt() by visiting another page every 4 guesses.
    """
    unlocked = session.get("unlocked_documents")
    if not unlocked:
        return
    keep = [k for k in unlocked if document_id and k.endswith(f":{document_id}")]
    if keep != unlocked:
        session["unlocked_documents"] = keep


def can_view(user_id: str, owner_id: str, record: dict) -> bool:
    """
    True if `user_id` may see `record` (owned by `owner_id`):
      - a Private document with the password requirement turned on is
        visible to NO ONE, including its own owner, until this session has
        unlocked it with the correct 4-digit account password — locking a
        document locks it for its owner too, not just other users
      - otherwise, the owner can always see their own document
      - otherwise, a Public document is visible to anyone logged in
      - otherwise (Private, password requirement off), there's no path in
        for anyone but the owner (spec: "only the owner can access it")
    """
    if record.get("owner_only") and user_id != owner_id:
        return False      # the user's own information for the bot (knowledge/): never shared
    if record.get("visibility") == "private" and record.get("auth_enabled"):
        return is_unlocked(owner_id, record["document_id"])
    if user_id == owner_id:
        return True
    if record.get("visibility") == "public":
        return True
    return False


def is_protected(record: dict | None) -> bool:
    """Private with the password requirement on — the documents a PIN protects."""
    return bool(record) and record.get("visibility") == "private" and bool(record.get("auth_enabled"))


def needs_password(user_id: str, owner_id: str, record: dict | None) -> bool:
    """Whether opening `record` right now takes its PIN: protected and not unlocked."""
    return is_protected(record) and not can_view(user_id, owner_id, record)


def _attempts() -> dict:
    return session.get("unlock_attempts", {})


def is_locked_out(owner_id: str, document_id: str) -> bool:
    entry = _attempts().get(_key(owner_id, document_id))
    if not entry:
        return False
    return entry.get("count", 0) >= MAX_ATTEMPTS and time.time() < entry.get("locked_until", 0)


def lockout_seconds_remaining(owner_id: str, document_id: str) -> int:
    entry = _attempts().get(_key(owner_id, document_id))
    if not entry:
        return 0
    return max(0, int(entry.get("locked_until", 0) - time.time()))


def record_failed_attempt(owner_id: str, document_id: str) -> None:
    key = _key(owner_id, document_id)
    attempts = dict(_attempts())
    entry = dict(attempts.get(key, {"count": 0, "locked_until": 0}))
    entry["count"] = entry.get("count", 0) + 1
    if entry["count"] >= MAX_ATTEMPTS:
        entry["locked_until"] = time.time() + LOCKOUT_SECONDS
    attempts[key] = entry
    session["unlock_attempts"] = attempts


def reset_failed_attempts(owner_id: str, document_id: str) -> None:
    """Clears the wrong-password count after a correct one (an unlock, or
    the owner switching the document Private/Public). Call it ONLY after a PIN
    was really checked and accepted: clearing the count after a request that
    checked nothing would let wrong guesses be interleaved with it forever."""
    key = _key(owner_id, document_id)
    attempts = dict(_attempts())
    if key in attempts:
        del attempts[key]
        session["unlock_attempts"] = attempts
