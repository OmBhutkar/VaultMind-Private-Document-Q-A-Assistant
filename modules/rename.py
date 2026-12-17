"""
Renaming a document: a new display name, without uploading it again.

    rename_document(user_id, document_id, new_name, password=None) -> record | None
    clean_name(new_name, old_name) -> str        the validated name (raises DocumentError)

What changes, and where it is picked up:
  * the index record's "filename" — My Documents, the document page, the dashboard,
    the alerts (built from the records on every request) and the chat's scope list
    and "switch to <name>" (modules/chat_scope, modules/catalog) all read it;
  * the document's Chroma chunks — their "filename" metadata (shown as each answer's
    source) AND their embeddings, which carry the name in a "Document: <name>" header
    (text_processing.chunk_pages), so "summarize <new name>" finds it by its new name.
    The stored OCR text is re-chunked and re-embedded; no OCR runs again.

What does not change: the stored file and its folder (stored_name is a separate,
collision-proof name), the document id — so links, the chat's saved scope, its saved
chat and alerts already marked as read all stay attached — and the file type: the
extension is kept, and typing a different document extension is refused.

A Private (password-protected) document is only renamed with the owner's 4-digit
document password, whether or not it happens to be unlocked right now — the same rule
as deleting it (document_manager.delete_document). The route counts wrong passwords
toward the same lockout as unlocking (app.py).

Names already used by another of the user's documents are refused: two documents
with one name make "switch to <name>" and chat answers ambiguous.
"""

from __future__ import annotations

import logging
import re
import unicodedata

import config
from modules import access_control, auth, document_manager, vector_store

logger = logging.getLogger(__name__)

MAX_NAME_LENGTH = 120

# Characters no file name may hold on Windows (and "/" anywhere), plus control characters.
_FORBIDDEN = re.compile(r'[\\/:*?"<>|\x00-\x1f\x7f]')


def _extension(name: str) -> str:
    """".pdf" of "x.pdf" — and of ".pdf" itself, which os.path.splitext calls a dotfile."""
    _stem, dot, extension = name.rpartition(".")
    return f".{extension}" if dot and extension else ""


def clean_name(new_name: str, old_name: str) -> str:
    """
    The name to store: `new_name` trimmed, with `old_name`'s extension (added when the
    user left it out: "Car policy" -> "Car policy.pdf"). Raises DocumentError for an
    empty name, a forbidden character, one that is too long, or a different file type.
    """
    name = unicodedata.normalize("NFC", " ".join((new_name or "").split()))
    extension = _extension(old_name)
    typed = _extension(name)
    if typed.lower() == extension.lower():
        name = name[: len(name) - len(typed)].rstrip()
    elif typed and typed.lower().lstrip(".") in config.ALLOWED_DOCUMENT_EXTENSIONS:
        raise document_manager.DocumentError(
            f"A document's file type can't be changed — it stays {extension or 'as it is'}.")
    name = name.strip(" .")
    if not name:
        raise document_manager.DocumentError("Enter a name for the document.")
    if _FORBIDDEN.search(name):
        raise document_manager.DocumentError('A name can\'t contain any of  \\ / : * ? " < > |')
    full = name + extension
    if len(full) > MAX_NAME_LENGTH:
        raise document_manager.DocumentError(f"Keep the name under {MAX_NAME_LENGTH} characters.")
    return full


def _require_password(user_id: str, record: dict, password: str | None) -> None:
    if record.get("visibility") != "private" or not record.get("auth_enabled"):
        return
    if not access_control.verify_pin(password or ""):
        raise document_manager.DocumentError("Enter the 4-digit document password to rename this document.")
    if not auth.verify_document_password(user_id, password):
        raise document_manager.WrongPasswordError("Incorrect password.")


def _refresh_chunks(user_id: str, record: dict) -> None:
    """Re-embeds the document's chunks under its new name (from the stored OCR text —
    no OCR). If that fails the name is still corrected in the chunks' metadata, so
    sources show it; only "find it by name" works less well until the next reindex."""
    if not record.get("indexed"):
        return
    if not document_manager.reembed_document(user_id, record):     # (a failure is logged there)
        vector_store.update_document_filename(user_id, record["document_id"], record["filename"])


def rename_document(user_id: str, document_id: str, new_name: str, password: str | None = None) -> dict | None:
    """
    Renames one of `user_id`'s own documents and returns its updated record — or None
    when it is not theirs (the route then 404s, having looked at nothing else).
    Raises DocumentError (bad name, missing PIN, name taken) or WrongPasswordError.
    """
    record = document_manager.get_document(user_id, document_id)
    if record is None:
        return None
    _require_password(user_id, record, password)

    name = clean_name(new_name, record["filename"])
    if name == record["filename"]:
        return record
    taken = {other["filename"].casefold() for other in document_manager.list_documents(user_id)
             if other["document_id"] != document_id}
    if name.casefold() in taken:
        raise document_manager.DocumentError(f'You already have a document called "{name}".')

    updated = document_manager._update_record(user_id, document_id, filename=name)
    if updated is None:  # deleted meanwhile
        return None
    _refresh_chunks(user_id, updated)
    logger.info("Renamed document_id=%s", document_id)
    return updated
