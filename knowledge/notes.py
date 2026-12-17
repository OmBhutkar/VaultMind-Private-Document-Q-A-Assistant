"""
The user's own information: notes (typed or spoken) and files added from a chat.
Each has a TITLE and DETAILS, kept separately.

    create_note(user_id, details, title="", linked_document_id=None, source="typed") -> record
    update_note(user_id, note_id, details, title="") -> record
    set_file_details(user_id, record, title="", details="") -> record   a file's own title and note
    delete_info(user_id, document_id)              -> the Recycle bin, like any document
    mark_added(user_id, record, linked_document_id) a file uploaded from a chat
    list_info(user_id, linked_document_id=None) -> [item, ...]
    linked_ids(owner_id, document_id) -> [document_id, ...]   what a document's chat also reads

A note is stored as a small text file — its title on the first line, then its details —
so the title is searched and answered from along with the details. A file keeps its
own text; its title becomes its name and its details are added to it as an extra page
marked {"note": true} (the document page shows it as "Your note"), so they're searched
too.

Records get:
    kind = "note"                 a typed/spoken note
    added_via = "chat"            anything added with "Add info"
    owner_only = True             never visible to another user, Public or not
    linked_document_id            the document whose chat it was added in (None: the main chat)
    source = typed | voice | file
    note_title, description       what the user typed into the two boxes
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone

from indicbert import processor as indic_stage
from modules import access_control, document_categories, document_manager, rename, vector_store
from utils import file_utils

logger = logging.getLogger(__name__)

NOTES_CATEGORY = "Notes"
MAX_CHARS = 5000
MAX_TITLE = 80
_TITLE_WORDS = 8
_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
# Words whose full stop doesn't end a sentence: "Mr. Dinesh Kumar", "Rs. 2,400", "No. 5".
_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "no", "nos", "rs", "re", "vs", "etc",
                  "eg", "ie", "approx", "dept", "govt", "ltd", "pvt", "co", "inc", "a/c", "acc", "ref", "sh",
                  "smt", "shri", "kum", "km", "mt", "dt", "ph", "mob", "tel"}


class InfoError(RuntimeError):
    """Shown to the user (bad text, not theirs, locked...)."""


class _TextFile:
    """Shaped like an upload (a .filename and a .save()) for document_manager.upload_document."""

    def __init__(self, text: str, filename: str):
        self.text, self.filename = text, filename

    def save(self, destination: str) -> None:
        with open(destination, "w", encoding="utf-8") as f:
            f.write(self.text)


# --------------------------------------------------------------------------- #
# title and details
# --------------------------------------------------------------------------- #

def _normal(text: str) -> str:
    return indic_stage.normalize((text or "").replace("\r\n", "\n")).strip()


def clean_details(text: str, required: bool = True) -> str:
    text = _normal(text)
    if required and not text:
        raise InfoError("Type or say the details to save.")
    if len(text) > MAX_CHARS:
        raise InfoError(f"That's too long for one note — keep it under {MAX_CHARS:,} characters, "
                        "or add it as a file.")
    return text


def clean_title(title: str) -> str:
    title = " ".join(_normal(title).split())
    if len(title) > MAX_TITLE:
        raise InfoError(f"Keep the title under {MAX_TITLE} characters.")
    return title


def first_sentence(text: str) -> str:
    """The first sentence — not cut at "Mr.", "Rs.", "No." or an initial ("A. Kumar")."""
    line = next((l.strip() for l in text.splitlines() if l.strip()), "")
    for match in re.finditer(r"[.!?।](?=\s|$)", line):
        before = re.search(r"([\w/]+)$", line[:match.start()])
        word = (before.group(1) if before else "").lower()
        if match.group() == "." and (word in _ABBREVIATIONS or len(word) == 1):
            continue
        return line[:match.start()].strip()
    return line


def auto_title(details: str) -> str:
    words = first_sentence(details).split()
    title = " ".join(words[:_TITLE_WORDS]) + ("…" if len(words) > _TITLE_WORDS else "")
    return title.strip(" ,;:-")[:MAX_TITLE] or "Note"


def _safe_name(title: str) -> str:
    return _UNSAFE.sub(" ", title).strip(" .") or "Note"


def _filename(user_id: str, title: str, exclude_id: str | None = None) -> str:
    base = _safe_name(title)[:MAX_TITLE]
    taken = {r["filename"].casefold() for r in document_manager.list_documents(user_id)
             if r["document_id"] != exclude_id}
    name, n = f"{base}.txt", 2
    while name.casefold() in taken:
        name, n = f"{base} ({n}).txt", n + 1
    return name


def _note_body(title: str, details: str) -> str:
    """What is stored and searched: the title, then the details — or just the details
    when the title is only their own beginning (made from them)."""
    if not details:
        return title
    if details.casefold().startswith(title.rstrip("…").casefold()):
        return details
    return f"{title}\n{details}"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _ensure_category(user_id: str) -> None:
    if NOTES_CATEGORY not in document_categories.list_categories(user_id):
        document_categories.add_category(user_id, NOTES_CATEGORY)


def check_link(user_id: str, linked_document_id: str | None) -> str | None:
    """The document a chat's information is linked to — only ever the user's own."""
    if not linked_document_id:
        return None
    record = document_manager.get_document(user_id, linked_document_id)
    if record is None:
        raise InfoError("You can only add information to your own documents.")
    if record.get("added_via") == "chat":                 # a note's own chat: link to its document
        return record.get("linked_document_id")
    if not access_control.can_view(user_id, user_id, record):
        raise InfoError(f"“{record['filename']}” is locked. Open it with your PIN first, then add the information.")
    return linked_document_id


def targets(user_id: str) -> list[dict]:
    """What "Add info" in the main chat can attach information to: the user's own
    documents (not what was added with "Add info" itself), by category. Choosing a locked
    one asks for its PIN (/shared/<id>/unlock); nothing is added to it until then."""
    groups: dict[str, list[dict]] = {}
    for record in document_manager.list_documents(user_id):
        if record.get("added_via") == "chat":
            continue
        groups.setdefault(record["category"], []).append({
            "document_id": record["document_id"], "filename": record["filename"],
            "locked": not access_control.can_view(user_id, user_id, record)})
    ordered = [c for c in document_categories.list_categories(user_id) if c in groups]
    ordered += [c for c in groups if c not in ordered]
    return [{"label": label, "documents": sorted(groups[label], key=lambda d: d["filename"].casefold())}
            for label in ordered]


def _forget_answers(user_id: str, *document_ids: str | None) -> None:
    """Cached answers that may now be out of date (answer_cache/)."""
    from answer_cache import service as answer_cache
    for document_id in {d for d in document_ids if d} or {"main"}:
        answer_cache.forget_document(user_id, document_id)


def _own_info(user_id: str, document_id: str) -> dict:
    record = document_manager.get_document(user_id, document_id)
    if record is None or record.get("added_via") != "chat":
        raise InfoError("That information isn't there any more.")
    if not access_control.can_view(user_id, user_id, record):
        raise InfoError("This is locked. Open it with your PIN first.")
    return record


def _reindex(user_id: str, record: dict) -> dict:
    vector_store.delete_document(user_id, record["document_id"])
    document_manager._index_document(user_id, record)
    return document_manager.get_document(user_id, record["document_id"]) or record


def _remind(user_id: str, record: dict, text: str) -> dict:
    from knowledge import events
    events.forget_reminders(user_id, record)
    made = events.remind_from_text(user_id, record, text) if text else []
    return document_manager._update_record(user_id, record["document_id"], auto_reminders=made) or record


# --------------------------------------------------------------------------- #
# notes
# --------------------------------------------------------------------------- #

def create_note(user_id: str, details: str, title: str = "", linked_document_id: str | None = None,
                source: str = "typed") -> dict:
    details = clean_details(details, required=not title.strip())
    title = clean_title(title) or auto_title(details)
    linked = check_link(user_id, linked_document_id)
    _ensure_category(user_id)
    try:
        # Stored on disk under a short name (<id>_note.txt): Windows refuses paths over 260
        # characters. The title is the name the user sees.
        record = document_manager.upload_document(user_id, _TextFile(_note_body(title, details), "note.txt"))
    except document_manager.DocumentError as exc:
        raise InfoError(str(exc)) from exc
    if record["category"] != NOTES_CATEGORY:
        # reembed=False: _refresh_chunks below re-embeds it under its title AND this category, once.
        record = document_manager.change_category(user_id, record["document_id"], NOTES_CATEGORY,
                                                  reembed=False) or record
    record = document_manager._update_record(
        user_id, record["document_id"], filename=_filename(user_id, title), note_title=title, description=details,
        kind="note", added_via="chat", owner_only=True, source="voice" if source == "voice" else "typed",
        linked_document_id=linked) or record
    rename._refresh_chunks(user_id, record)          # its chunks under the title, not "note.txt"
    record = _remind(user_id, record, _note_body(title, details))
    _forget_answers(user_id, linked, record["document_id"])
    return record


def update_note(user_id: str, note_id: str, details: str, title: str = "") -> dict:
    from ocr import engine as ocr_engine

    record = _own_info(user_id, note_id)
    if record.get("kind") != "note":
        return set_file_details(user_id, record, title, details)
    details = clean_details(details, required=not title.strip())
    title = clean_title(title) or auto_title(details)

    # The note's own file, then its text exactly as an upload would read it.
    stored = os.path.join(file_utils.user_category_dir(user_id, record["category"]), record["stored_name"])
    _TextFile(_note_body(title, details), "note.txt").save(stored)
    work = tempfile.mkdtemp(prefix="note_")
    try:
        copy = os.path.join(work, "note.txt")
        shutil.copyfile(stored, copy)
        result = ocr_engine.extract(copy, "note.txt")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    pages = result["pages"]
    for page in pages:
        page["text"] = indic_stage.normalize(page.get("text") or "")
    with open(file_utils.document_ocr_path(user_id, note_id), "w", encoding="utf-8") as f:
        json.dump({"pages": pages}, f, indent=2)

    record = document_manager._update_record(
        user_id, note_id, filename=_filename(user_id, title, exclude_id=note_id), note_title=title,
        description=details, page_count=len(pages),
        languages=indic_stage.process_document_text(_note_body(title, details))["languages"],
        ocr=document_manager._ocr_record(result["summary"]),
        edited_at=datetime.now(timezone.utc).isoformat()) or record
    record = _reindex(user_id, record)
    record = _remind(user_id, record, _note_body(title, details))
    _forget_answers(user_id, record.get("linked_document_id"), note_id)
    return record


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #

def set_file_details(user_id: str, record: dict, title: str = "", details: str = "") -> dict:
    """A file's title (its name) and the user's own note about it (an extra page)."""
    title = clean_title(title)
    details = clean_details(details, required=False)
    document_id = record["document_id"]
    if title and title != os.path.splitext(record["filename"])[0]:
        try:
            record = rename.rename_document(user_id, document_id, title) or record
        except document_manager.DocumentError as exc:
            raise InfoError(str(exc)) from exc
    if details != (record.get("description") or ""):
        pages = [p for p in (document_manager.get_document_text(user_id, document_id) or []) if not p.get("note")]
        if details:
            pages.append({"page_number": len(pages) + 1, "text": details, "confidence": None, "note": True})
        with open(file_utils.document_ocr_path(user_id, document_id), "w", encoding="utf-8") as f:
            json.dump({"pages": pages}, f, indent=2)
        record = document_manager._update_record(
            user_id, document_id, description=details, page_count=len(pages),
            edited_at=datetime.now(timezone.utc).isoformat()) or record
        record = _reindex(user_id, record)
        record = _remind(user_id, record, details)
    _forget_answers(user_id, record.get("linked_document_id"), document_id)
    return record


def mark_added(user_id: str, record: dict, linked_document_id: str | None, title: str = "",
               details: str = "") -> dict:
    """A file uploaded with "Add info": private to its owner, read by the chat it was added in."""
    updated = document_manager._update_record(
        user_id, record["document_id"], added_via="chat", owner_only=True, source="file",
        linked_document_id=linked_document_id) or record
    if title.strip() or details.strip():
        updated = set_file_details(user_id, updated, title, details)
    _forget_answers(user_id, linked_document_id, record["document_id"])
    return updated


def delete_info(user_id: str, document_id: str, password: str | None = None) -> dict:
    record = document_manager.get_document(user_id, document_id)
    if record is None or record.get("added_via") != "chat":
        raise InfoError("That information isn't there any more.")
    try:
        document_manager.delete_document(user_id, document_id, password)
    except document_manager.DocumentError as exc:
        raise InfoError(str(exc)) from exc
    _forget_answers(user_id, record.get("linked_document_id"), document_id)
    return record


# --------------------------------------------------------------------------- #
# listing
# --------------------------------------------------------------------------- #

def linked_ids(owner_id: str, document_id: str) -> list[str]:
    return [r["document_id"] for r in document_manager.list_documents(owner_id)
            if r.get("added_via") == "chat" and r.get("linked_document_id") == document_id]


def _old_note_text(user_id: str, record: dict) -> str:
    pages = document_manager.get_document_text(user_id, record["document_id"]) or []
    return "\n".join((p.get("text") or "").strip() for p in pages).strip()


def title_and_details(user_id: str, record: dict) -> tuple[str, str]:
    if record.get("kind") == "note":
        if "note_title" in record:
            return record["note_title"], record.get("description") or ""
        # saved before notes had a separate title: the file name was "Note - <first words>.txt"
        return re.sub(r"^Note - |\.txt$", "", record["filename"]), _old_note_text(user_id, record)
    return os.path.splitext(record["filename"])[0], record.get("description") or ""


def list_info(user_id: str, linked_document_id: str | None = None) -> list[dict]:
    items = []
    for record in document_manager.list_documents(user_id):
        if record.get("added_via") != "chat":
            continue
        if linked_document_id and record.get("linked_document_id") != linked_document_id:
            continue
        locked = not access_control.can_view(user_id, user_id, record)
        title, details = title_and_details(user_id, record)
        linked = record.get("linked_document_id")
        linked_record = document_manager.get_document(user_id, linked) if linked else None
        note = record.get("kind") == "note"
        items.append({
            "document_id": record["document_id"],
            "title": title,
            "details": "" if locked else details,
            "text": "" if locked else details,           # (the old name of "details")
            "kind": "note" if note else "file",
            "filename": record["filename"],
            "source": record.get("source") or ("typed" if note else "file"),
            "locked": locked,
            "linked_document_id": linked,
            "linked_name": linked_record["filename"] if linked_record else "",
            "added_on": (record.get("edited_at") or record.get("uploaded_at") or "")[:10],
            "category": record.get("category"),
            "pages": record.get("page_count") or 0,
        })
    return items
