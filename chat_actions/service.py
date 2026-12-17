"""
Actions from chat — the entry point used by modules/rag.py.

    handle(user_id, text, chat) -> result | None
        None: not a command, the chat answers it as a question.
        Otherwise a chat result {"answer", "sources": [], "method": "action", ...} with one of
            "action":  {"token", "confirm_label", "needs_pin", "new_pin", "danger"} — a
                       confirmation card; nothing has changed yet
            "clarify": [...]  what's missing, as buttons (which document / name / date)
            "links":   [{"label", "href", "download"}]  done straight away (open, download)
    confirm(user_id, token, password) -> (status, payload)   POST .../confirm
    cancel(user_id, token)

`chat` says where the message was typed: {"key": "main" | <document_id>, "document_id":
the document of a document chat (or the main chat's document scope), "owner_id": that
document's owner (a shared document's chat)}. Only the user's OWN documents are changed.

PIN rule: anything done to a password-protected (Private) document — change, move,
delete, restore, open, download, export, a reminder — needs its 4-digit document
password in the card, checked here under the same wrong-PIN lockout as everywhere else
(modules/access_control). Making a document Private sets that password the first time.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime

from flask import url_for

from chat_actions import intent as intents
from chat_actions import targets, when as when_mod
from modules import access_control, auth, document_categories, document_manager, fuzzy_query, rename

logger = logging.getLogger(__name__)

TTL_SECONDS = 600
_CANCEL = {"cancel", "never mind", "nevermind", "no", "nope", "stop", "forget it", "leave it", "don't", "dont",
           "no thanks", "not now", "skip"}


@dataclass
class _Pending:
    user_id: str
    chat: dict
    kind: str
    document_id: str | None
    value: str = ""
    extra: dict = field(default_factory=dict)
    needs_pin: bool = False
    summary: str = ""
    created: float = field(default_factory=time.time)


@dataclass
class _Awaiting:
    intent: intents.Intent
    missing: str                      # document | name | category | date | reminder
    document_id: str | None = None
    created: float = field(default_factory=time.time)


_pending: dict[str, _Pending] = {}
_awaiting: dict[tuple, _Awaiting] = {}
_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #

def _reply(answer: str, **extra) -> dict:
    return {"answer": answer, "sources": [], "method": "action", **extra}


def _name(record: dict) -> str:
    return record.get("filename") or "this document"


def _short(record: dict) -> str:
    base = (record.get("filename") or "document").rsplit(".", 1)[0]
    return " ".join(base.replace("_", " ").replace("-", " ").split())


def _protected(record: dict) -> bool:
    return access_control.is_protected(record)


def _card(user_id: str, chat: dict, kind: str, record: dict | None, summary: str, *, value: str = "",
          extra: dict | None = None, confirm_label: str = "Confirm", danger: bool = False,
          needs_pin: bool | None = None, new_pin: bool = False) -> dict:
    needs_pin = _protected(record) if needs_pin is None and record else bool(needs_pin)
    token = secrets.token_urlsafe(16)
    with _lock:
        _drop_expired()
        _pending[token] = _Pending(user_id, dict(chat), kind, record["document_id"] if record else None, value,
                                   extra or {}, needs_pin or new_pin, summary)
    if needs_pin and not new_pin:
        summary += "\nThis document is password-protected: enter its 4-digit PIN to go ahead."
    elif new_pin:
        summary += ("\nChoose a 4-digit PIN. It becomes your document password for every Private document "
                    "and can't be changed later, so remember it.")
    return _reply(summary, action={"token": token, "confirm_label": confirm_label, "needs_pin": needs_pin or new_pin,
                                   "new_pin": new_pin, "danger": danger})


def _drop_expired() -> None:
    now = time.time()
    for token in [t for t, p in _pending.items() if now - p.created > TTL_SECONDS]:
        _pending.pop(token, None)
    for key in [k for k, a in _awaiting.items() if now - a.created > TTL_SECONDS]:
        _awaiting.pop(key, None)


def _ask(user_id: str, chat: dict, intent: intents.Intent, missing: str, question: str, options: list[str],
         document_id: str | None = None) -> dict:
    with _lock:
        _awaiting[(user_id, chat.get("key"))] = _Awaiting(intent, missing, document_id)
    return _reply(question, clarify=options[:8])


# --------------------------------------------------------------------------- #
# the entry point
# --------------------------------------------------------------------------- #

def handle(user_id: str, text: str, chat: dict) -> dict | None:
    text = (text or "").strip()
    if not text or fuzzy_query.small_talk_reply(text):
        return None
    key = (user_id, chat.get("key"))
    with _lock:
        _drop_expired()
        waiting = _awaiting.get(key)
    # As typed first; then without a friendly wrapper ("hi, please move it to Bank, thanks").
    command = text
    parsed = intents.parse(text)
    if parsed is None:
        command = fuzzy_query.strip_small_talk(text)
        parsed = intents.parse(command)

    if waiting and parsed is None:
        if command.lower().strip(" .!") in _CANCEL:
            with _lock:
                _awaiting.pop(key, None)
            return _reply("Okay, cancelled. Nothing was changed.")
        if not intents._QUESTION.match(command) and len(command.split()) <= 10 and not command.endswith("?"):
            with _lock:
                _awaiting.pop(key, None)
            return _fill(user_id, chat, waiting, command)
        with _lock:                       # a new question: the earlier one is dropped
            _awaiting.pop(key, None)
        return None
    if parsed is None:
        return None
    with _lock:
        _awaiting.pop(key, None)
    owner = chat.get("owner_id")
    if owner and owner != user_id:
        return _reply("I can only change your own documents. You can ask me anything about this one, though.")
    try:
        return _prepare(user_id, chat, parsed)
    except Exception:
        logger.exception("Chat action failed to prepare: %s", parsed.kind)
        return _reply("Sorry, I couldn't work out how to do that. Please try saying it another way.")


def _fill(user_id: str, chat: dict, waiting: _Awaiting, answer: str) -> dict:
    intent = waiting.intent
    record = document_manager.get_document(user_id, waiting.document_id) if waiting.document_id else None
    if waiting.missing == "document":
        return _prepare(user_id, chat, intent, ref_override=answer)
    if waiting.missing == "bin_document":
        intent.ref = answer
        return _prepare(user_id, chat, intent)
    if waiting.missing == "name":
        intent.value = intents._strip_name(answer)
    elif waiting.missing == "category":
        intent.value = intents._strip_name(answer)
    elif waiting.missing == "date":
        intent.text = f"{intent.text} {answer}"
    elif waiting.missing == "reminder":
        intent.ref = answer
    return _prepare(user_id, chat, intent, record=record)


def _resolve(user_id: str, chat: dict, intent: intents.Intent, verb: str, ref_override: str | None = None):
    """(record, None) — or (None, a reply asking which document)."""
    ref = intent.ref if ref_override is None else ref_override
    found = targets.find_document(user_id, ref, chat)
    if found.status == "unique":
        targets.remember(user_id, chat, found.record["document_id"])
        return found.record, None
    if found.status == "ambiguous":
        return None, _ask(user_id, chat, intent, "document", f"Which document should I {verb}?",
                          [_name(r) for r in found.candidates])
    recent = [_name(r) for r in document_manager.list_documents(user_id)[:6]]
    if found.status == "unknown_context":
        if not recent:
            return None, _reply("You don't have any documents yet. Upload one from the dashboard first.")
        return None, _ask(user_id, chat, intent, "document", f"Which document should I {verb}?", recent)
    options = [_name(r) for r in found.candidates] or recent
    return None, _ask(user_id, chat, intent, "document",
                      f"I couldn't find a document matching “{targets.clean_ref(ref)}”. Which one did you mean?",
                      options)


def _prepare(user_id: str, chat: dict, intent: intents.Intent, record: dict | None = None,
             ref_override: str | None = None) -> dict:
    kind = intent.kind
    if kind == "list_reminders":
        return _list_reminders(user_id)
    if kind == "create_category":
        return _prepare_create_category(user_id, chat, intent)
    if kind == "delete_reminder":
        return _prepare_delete_reminder(user_id, chat, intent)
    if kind == "restore":
        return _prepare_restore(user_id, chat, intent)
    if kind == "remind":
        return _prepare_remind(user_id, chat, intent, record, ref_override)

    verbs = {"rename": "rename", "move": "move", "private": "make Private", "public": "make Public",
             "delete": "delete", "view": "open", "download": "download", "export": "export",
             "unlock": "unlock"}
    if record is None:
        record, question = _resolve(user_id, chat, intent, verbs.get(kind, "use"), ref_override)
        if question:
            return question
    name = _name(record)

    if kind == "rename":
        if not intent.value:
            return _ask(user_id, chat, intent, "name", f"What should I rename “{name}” to?", [],
                        record["document_id"])
        try:
            new_name = rename.clean_name(intent.value, record["filename"])
        except document_manager.DocumentError as exc:
            return _reply(str(exc))
        if new_name == record["filename"]:
            return _reply(f"“{name}” already has that name.")
        taken = {r["filename"].casefold() for r in document_manager.list_documents(user_id)
                 if r["document_id"] != record["document_id"]}
        if new_name.casefold() in taken:
            return _reply(f"You already have a document called “{new_name}”. Choose another name.")
        return _card(user_id, chat, "rename", record, f"Rename “{name}” to “{new_name}”?", value=intent.value,
                     confirm_label="Rename")

    if kind == "move":
        if not intent.value:
            labels = [c for c in document_categories.list_categories(user_id) if c != record["category"]]
            return _ask(user_id, chat, intent, "category", f"Which category should “{name}” go to?", labels,
                        record["document_id"])
        if re_bin(intent.value):
            return _prepare_delete(user_id, chat, record)
        label, existing = targets.find_category(user_id, intent.value)
        if not label:
            return _ask(user_id, chat, intent, "category", f"Which category should “{name}” go to?",
                        document_categories.list_categories(user_id), record["document_id"])
        if existing and label == record["category"]:
            return _reply(f"“{name}” is already in {label}.")
        if existing:
            return _card(user_id, chat, "move", record, f"Move “{name}” from {record['category']} to {label}?",
                         value=label, confirm_label="Move")
        return _card(user_id, chat, "move", record,
                     f"There's no category called “{label}” yet. Create it and move “{name}” there?",
                     value=label, extra={"create": True}, confirm_label="Create and move")

    if kind == "private":
        if _protected(record):
            return _reply(f"“{name}” is already Private — it needs your 4-digit PIN to open.")
        first = not auth.has_document_password(user_id)
        return _card(user_id, chat, "private", record,
                     f"Make “{name}” Private? It will need your 4-digit document PIN to open, "
                     "and other users won't see it.", confirm_label="Make Private", needs_pin=True,
                     new_pin=first)

    if kind == "public":
        if not _protected(record):
            return _reply(f"“{name}” is already Public.")
        return _card(user_id, chat, "public", record,
                     f"Make “{name}” Public? It will open without a PIN, and other signed-in users "
                     "of this app can see it.", confirm_label="Make Public", danger=True)

    if kind == "delete":
        return _prepare_delete(user_id, chat, record)

    if kind in {"view", "unlock", "download", "export"}:
        return _prepare_read(user_id, chat, kind, record, intent.value)
    return _reply("Sorry, I can't do that from the chat yet.")


def re_bin(value: str) -> bool:
    import re
    return bool(re.fullmatch(r"(?:the\s+)?(?:recycle\s*bin|trash|bin|dustbin)", value.strip(), re.IGNORECASE))


def _prepare_delete(user_id: str, chat: dict, record: dict) -> dict:
    from recycle_bin import store as recycle_bin
    return _card(user_id, chat, "delete", record,
                 f"Move “{_name(record)}” to the Recycle bin? You can restore it for "
                 f"{recycle_bin.RETENTION_DAYS} days.", confirm_label="Move to Recycle bin", danger=True)


def _links_for(kind: str, record: dict, fmt: str = "") -> list[dict]:
    document_id = record["document_id"]
    if kind == "download":
        return [{"label": f"Download {_name(record)}", "href": url_for("download_document_route",
                                                                       document_id=document_id),
                 "download": True}]
    if kind == "export":
        fmt = fmt or "pdf"
        return [{"label": f"Download the text as {fmt.upper()}",
                 "href": url_for("pdf_export.export_text", document_id=document_id, fmt=fmt), "download": True}]
    return [{"label": f"Open {_name(record)}", "href": url_for("document_view", document_id=document_id)}]


def _prepare_read(user_id: str, chat: dict, kind: str, record: dict, fmt: str) -> dict:
    name = _name(record)
    if kind == "unlock" and not _protected(record):
        return _reply(f"“{name}” isn't locked — it opens without a PIN.", links=_links_for("view", record))
    if not _protected(record):
        words = {"view": f"Here is “{name}”.", "download": f"Here is the original file of “{name}”.",
                 "export": f"Here is the extracted text of “{name}” as {(fmt or 'pdf').upper()}."}
        return _reply(words[kind], links=_links_for(kind, record, fmt))
    labels = {"view": "Unlock and open", "unlock": "Unlock", "download": "Unlock and download",
              "export": "Unlock and export"}
    what = {"view": "open it", "unlock": "unlock it for now", "download": "download it",
            "export": "export its text"}
    return _card(user_id, chat, kind, record, f"“{name}” is locked. To {what[kind]}, confirm with your PIN.",
                 value=fmt, confirm_label=labels[kind])


def _prepare_restore(user_id: str, chat: dict, intent: intents.Intent) -> dict:
    found = targets.find_in_bin(user_id, intent.ref, chat)
    if found.status == "none" and not found.candidates:
        return _reply("Your Recycle bin is empty — there's nothing to restore.")
    if found.status != "unique":
        names = [e["filename"] for e in found.candidates]
        question = ("Which document should I restore from the Recycle bin?" if found.status == "ambiguous"
                    else f"I couldn't find “{targets.clean_ref(intent.ref)}” in the Recycle bin. Which one?")
        return _ask(user_id, chat, intent, "bin_document", question, names)
    entry = found.record
    return _card(user_id, chat, "restore", entry, f"Restore “{entry['filename']}” to My Documents "
                 f"({entry.get('category') or 'Other'})?", confirm_label="Restore")


def _prepare_create_category(user_id: str, chat: dict, intent: intents.Intent) -> dict:
    label, existing = targets.find_category(user_id, intent.value)
    if not label:
        return _ask(user_id, chat, intent, "category", "What should the new category be called?", [])
    if existing:
        return _reply(f"You already have a category called “{label}”.")
    return _card(user_id, chat, "create_category", None, f"Create a new category called “{label}”?",
                 value=label, confirm_label="Create category")


def _reminder_line(entry: dict, names: dict) -> str:
    when = date.fromisoformat(entry["date"]).strftime("%d %b %Y")
    return f"“{entry['title']}” on {when} ({names.get(entry['document_id'], 'a document')})"


def _list_reminders(user_id: str) -> dict:
    from alerts import custom_reminders
    from modules import retrieval

    names = {r["document_id"]: r["filename"] for r in document_manager.list_documents(user_id)}
    locked = retrieval.locked_document_ids(user_id)
    entries = [e for e in custom_reminders.entries(user_id) if e["document_id"] in names]
    shown = sorted((e for e in entries if e["document_id"] not in locked), key=lambda e: e["date"])
    hidden = len(entries) - len(shown)
    if not entries:
        return _reply("You haven't set any reminders yet. Try “remind me 30 days before my passport expires”.")
    lines = [f"- {_reminder_line(e, names)}" for e in shown]
    text = "Your reminders:\n" + "\n".join(lines) if lines else "Your reminders are all on locked documents."
    if hidden:
        text += f"\n\n{hidden} more on locked documents — unlock them to see these."
    return _reply(text, links=[{"label": "Open Alerts", "href": url_for("alerts.alerts_page")}])


def _prepare_delete_reminder(user_id: str, chat: dict, intent: intents.Intent) -> dict:
    names = {r["document_id"]: r["filename"] for r in document_manager.list_documents(user_id)}
    found = [e for e in targets.find_reminders(user_id, intent.ref) if e["document_id"] in names]
    if not found:
        return _reply("I couldn't find a reminder like that. Say “show my reminders” to see them all.")
    if len(found) > 1:
        return _ask(user_id, chat, intent, "reminder", "Which reminder should I delete?",
                    [e["title"] for e in found])
    entry = found[0]
    record = document_manager.get_document(user_id, entry["document_id"])
    return _card(user_id, chat, "delete_reminder", record, f"Delete your reminder {_reminder_line(entry, names)}?",
                 value=entry["id"], confirm_label="Delete reminder", danger=True)


# --------------------------------------------------------------------------- #
# reminders
# --------------------------------------------------------------------------- #

_EVENT_TYPES = {"expiry": {"expiry", "warranty_expiry", "renewal"}, "renewal": {"renewal", "expiry"},
                "due": {"due", "payment_due", "deadline"}}


def _event_date(user_id: str, record: dict, event: str) -> date | None:
    """The document's own expiry / due / renewal date (alerts/), the latest one ahead."""
    from alerts import alert_service

    pages = document_manager.get_document_text(user_id, record["document_id"]) or []
    alerts = alert_service.alerts_for_document(record, pages, date.today(), datetime.now().isoformat())
    wanted = _EVENT_TYPES.get(event, {"expiry"})
    days = sorted(date.fromisoformat(a.date) for a in alerts if a.action_type in wanted)
    ahead = [d for d in days if d >= date.today()]
    return (ahead or days or [None])[0]


def _reminder_refs(text: str) -> list[str]:
    """Where a reminder command names its document: "... before my passport expires",
    "... for the car insurance ...", "... to renew my passport"."""
    import re
    refs = []
    stop = r"(?=$|\s+(?:on|in|at|by|before|after|tomorrow|today|next|every|expir\w*|due|renew\w*)\b|[,.])"
    patterns = (r"\b(?:expiry|expiration|renewal|due)\s+(?:date\s+)?of\s+(?P<ref>.+?)" + stop,
                r"\bbefore\s+(?P<ref>.+?)\s+(?:expires?|expiry|is\s+due|due|renews?|renewal|lapses?|ends)\b",
                r"\bto\s+(?:renew|pay|submit|update|check|file|send|collect|apply\s+for)\s+(?P<ref>(?:my|the)\s+.+?)"
                + stop)
    for pattern in patterns:
        for found in re.finditer(pattern, text, re.IGNORECASE):
            refs.append(found.group("ref").strip())
    # "for/about/on/of my X": tried after EVERY such word, so "on the expiry date of my
    # health policy" yields "my health policy" too, not only the whole tail.
    for word in re.finditer(r"\b(?:for|about|on|of|regarding)\s+", text, re.IGNORECASE):
        found = re.match(r"(?P<ref>(?:my|the|this|that)\s+.+?|[\w.\-]+\.(?:pdf|png|jpe?g|docx?))" + stop,
                         text[word.end():], re.IGNORECASE)
        if found:
            refs.append(found.group("ref").strip())
    return list(dict.fromkeys(r for r in refs if r))


def _reminder_title(text: str, span, record: dict, when: when_mod.When | None) -> str:
    import re
    body = text if not span else text[:span[0]] + " " + text[span[1]:]
    task = re.search(r"\bto\s+(?P<task>(?!me\b).+)$", body, re.IGNORECASE)
    if task:
        title = re.split(r"\s+(?:on|by|at|in)\s*$", task.group("task").strip(" ,.?!"))[0]
        title = re.sub(r"\s+(?:on|by|at|in|before)\s*$", "", title).strip()
        if title:
            return title[:1].upper() + title[1:]
    if when and when.before:
        event = {"due": "due date", "renewal": "renewal"}.get(when.event, "expiry")
        return f"{_short(record)} {event}"
    return f"Reminder: {_short(record)}"


def _prepare_remind(user_id: str, chat: dict, intent: intents.Intent, record: dict | None,
                    ref_override: str | None) -> dict:
    today = date.today()
    text = intent.text
    when = when_mod.parse(text, today)
    if record is None:
        if ref_override is not None:
            record, question = _resolve(user_id, chat, intent, "set this reminder for", ref_override)
            if question:
                return question
        else:
            refs = _reminder_refs(text)
            unclear = None
            for ref in refs:
                found = targets.find_document(user_id, ref, chat)
                if found.status == "unique":
                    record = found.record
                    break
                if found.status == "ambiguous" and unclear is None:
                    unclear = found
            if record is None and unclear is not None:
                # The command names a document, but more than one fits: ask, never guess.
                return _ask(user_id, chat, intent, "document", "Which document is this reminder for?",
                            [_name(r) for r in unclear.candidates])
            if record is None:
                # Nothing named ("remind me tomorrow to ..."): this chat's document, or ask.
                record, question = _resolve(user_id, chat, intent, "set this reminder for", "")
                if question:
                    return question
    targets.remember(user_id, chat, record["document_id"])
    name = _name(record)

    if when is None:
        options = ["tomorrow", "in a week", "in a month"]
        if not _protected(record) and _event_date(user_id, record, "expiry"):
            options = ["30 days before it expires", "7 days before it expires", "on the expiry date"] + options
        return _ask(user_id, chat, intent, "date", f"When should I remind you about “{name}”?", options,
                    record["document_id"])

    title = _reminder_title(text, when.span, record, when)
    if when.before:
        amount, unit = when.before
        ahead = ("on the day" if amount == 0 else f"{amount} {unit}{'' if amount == 1 else 's'} before")
        event = {"due": "is due", "renewal": "renews"}.get(when.event, "expires")
        if _protected(record):   # its dates stay hidden until the PIN is entered
            return _card(user_id, chat, "remind", record,
                         f"Set a reminder “{title}” {ahead} “{name}” {event}?", value=title,
                         extra={"before": list(when.before), "event": when.event}, confirm_label="Set reminder")
        event_day = _event_date(user_id, record, when.event)
        if event_day is None:
            return _ask(user_id, chat, intent, "date",
                        f"I couldn't find an expiry or due date in “{name}”. When should I remind you?",
                        ["tomorrow", "in a week", "in a month"], record["document_id"])
        day = when_mod.shift(event_day, -amount, unit)
        if day < today:
            day = today
        detail = f" ({ahead} it {event} on {event_day:%d %b %Y})" if amount else f" (the day it {event})"
        return _card(user_id, chat, "remind", record, f"Set a reminder “{title}” on {day:%d %b %Y}{detail} "
                     f"for “{name}”?", value=title, extra={"date": day.isoformat()}, confirm_label="Set reminder")
    if when.date < today:
        return _ask(user_id, chat, intent, "date", f"{when.date:%d %b %Y} has already passed. When should I remind you?",
                    ["tomorrow", "in a week", "in a month"], record["document_id"])
    return _card(user_id, chat, "remind", record, f"Set a reminder “{title}” on {when.date:%d %b %Y} for “{name}”?",
                 value=title, extra={"date": when.date.isoformat()}, confirm_label="Set reminder")


# --------------------------------------------------------------------------- #
# doing it
# --------------------------------------------------------------------------- #

def _check_pin(user_id: str, pending: _Pending, password: str) -> tuple[int, dict] | None:
    key = pending.document_id or "chat-action"
    if access_control.is_locked_out(user_id, key):
        wait = access_control.lockout_seconds_remaining(user_id, key)
        return 429, {"success": False, "error": f"Too many incorrect attempts. Try again in {wait} seconds."}
    if not access_control.verify_pin(password or ""):
        return 400, {"success": False, "error": "Enter the 4-digit PIN.", "needs_pin": True}
    if pending.kind == "private" and not auth.has_document_password(user_id):
        return None      # the first Private document: this PIN becomes the password
    if not auth.verify_document_password(user_id, password):
        access_control.record_failed_attempt(user_id, key)
        return 400, {"success": False, "error": "Incorrect PIN.", "needs_pin": True}
    access_control.reset_failed_attempts(user_id, key)
    return None


def _record_outcome(pending: _Pending, message: str) -> None:
    from chat_history import store
    from chat_history.models import Message
    try:
        document_id = pending.chat.get("key") if pending.chat.get("key") != "main" else None
        store.append(pending.user_id, Message("assistant", message), document_id=document_id)
    except Exception:
        logger.exception("Could not save the action's outcome to the chat history")


def cancel(user_id: str, token: str) -> bool:
    with _lock:
        pending = _pending.get(token)
        if pending is None or pending.user_id != user_id:
            return False
        _pending.pop(token, None)
    _record_outcome(pending, "Cancelled — nothing was changed.")
    return True


def confirm(user_id: str, token: str, password: str = "") -> tuple[int, dict]:
    with _lock:
        _drop_expired()
        pending = _pending.get(token)
    if pending is None or pending.user_id != user_id:
        return 404, {"success": False, "error": "This request has expired. Please ask again."}
    if pending.needs_pin:
        problem = _check_pin(user_id, pending, password)
        if problem:
            return problem
    try:
        message, links = _run(user_id, pending, password)
    except (document_manager.DocumentError, ValueError) as exc:
        return 400, {"success": False, "error": str(exc)}
    except Exception as exc:
        from alerts import custom_reminders
        if isinstance(exc, custom_reminders.ReminderError):
            return 400, {"success": False, "error": str(exc)}
        logger.exception("Chat action %s failed", pending.kind)
        return 500, {"success": False, "error": "That didn't work. Please try again."}
    with _lock:
        _pending.pop(token, None)
    if pending.document_id:
        targets.remember(user_id, pending.chat, pending.document_id)
    _record_outcome(pending, message)
    return 200, {"success": True, "message": message, "links": links,
                 "changed": pending.kind not in {"view", "unlock", "download", "export"}}


def _run(user_id: str, p: _Pending, password: str) -> tuple[str, list[dict]]:
    from recycle_bin import store as recycle_bin

    if p.kind == "create_category":
        document_categories.add_category(user_id, p.value)
        return f"Created the category “{p.value}”.", [{"label": "Open My Documents", "href": url_for("documents")}]
    if p.kind == "restore":
        entry = recycle_bin.get(user_id, p.document_id)
        if entry is None:
            raise ValueError("That document is no longer in the Recycle bin.")
        record = recycle_bin.restore(user_id, p.document_id)
        return (f"Restored “{record['filename']}” to My Documents ({record['category']}).",
                _links_for("view", record))

    record = document_manager.get_document(user_id, p.document_id) if p.document_id else None
    if record is None:
        raise ValueError("That document isn't there any more.")
    name = _name(record)
    if p.kind == "rename":
        updated = rename.rename_document(user_id, p.document_id, p.value, password or None)
        return f"Renamed “{name}” to “{updated['filename']}”.", _links_for("view", updated)
    if p.kind == "move":
        if p.extra.get("create"):
            document_categories.add_category(user_id, p.value)
        document_manager.change_category(user_id, p.document_id, p.value)
        return f"Moved “{name}” to {p.value}.", _links_for("view", record)
    if p.kind == "private":
        document_manager.make_private(user_id, p.document_id, password)
        return f"“{name}” is now Private. It needs your 4-digit PIN to open.", []
    if p.kind == "public":
        document_manager.make_public(user_id, p.document_id, password)
        return f"“{name}” is now Public — it opens without a PIN.", _links_for("view", record)
    if p.kind == "delete":
        document_manager.delete_document(user_id, p.document_id, password or None)
        return (f"Moved “{name}” to the Recycle bin. Say “restore {_short(record)}” to bring it back.",
                [{"label": "Open the Recycle bin", "href": url_for("recycle_bin.recycle_bin_page")}])
    if p.kind == "remind":
        from alerts import alert_service
        when_iso = p.extra.get("date")
        if not when_iso:   # counted back from a locked document's own date, now that it's unlocked
            amount, unit = p.extra["before"]
            event_day = _event_date(user_id, record, p.extra.get("event", "expiry"))
            if event_day is None:
                raise ValueError(f"I couldn't find an expiry or due date in “{name}”. "
                                 "Ask again with a date, e.g. “remind me on 5 Nov”.")
            when_iso = max(when_mod.shift(event_day, -amount, unit), date.today()).isoformat()
        alert = alert_service.add_reminder(user_id, p.document_id, p.value, when_iso, password=password or None)
        return (f"Done — I'll remind you on {alert.date_display}: “{p.value}” ({name}).",
                [{"label": "Open Alerts", "href": url_for("alerts.alerts_page")}])
    if p.kind == "delete_reminder":
        from alerts import alert_service
        if _protected(record):
            access_control.mark_unlocked(user_id, p.document_id)
        if not alert_service.delete_reminder(user_id, p.value):
            raise ValueError("That reminder is no longer there.")
        return "Deleted the reminder.", []
    if p.kind in {"view", "unlock", "download", "export"}:
        if _protected(record):
            access_control.mark_unlocked(user_id, p.document_id)
        done = {"view": f"Unlocked “{name}”.", "unlock": f"Unlocked “{name}” until you leave its pages.",
                "download": f"Unlocked “{name}” — here is the original file.",
                "export": f"Unlocked “{name}” — here is its text."}[p.kind]
        return done, _links_for("view" if p.kind == "unlock" else p.kind, record, p.value)
    raise ValueError("Sorry, I can't do that from the chat yet.")
