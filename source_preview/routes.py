"""
    POST /api/chat/source   {"document_id", "page_number", "answer", "english"?, "question"?}
                            (or "filename" instead of "document_id": answers saved
                            before sources carried an id — the user's own documents only)

-> {"success", "document_id", "filename", "page_number", "page_count", "text",
    "highlights": [[start, end], ...], "view_url"}

The same rule as viewing the document (chat_history.store.document_access ->
access_control.can_view): the owner's own or a Public document, a password-protected
one only while it is unlocked in this session (403 {"locked": true} otherwise), and
404 for anything this user may never see. An API call, so it relocks nothing. The
answer text only steers the highlighting; nothing comes back that the page itself
doesn't hold.
"""

from __future__ import annotations

from flask import Blueprint, jsonify, url_for

from chat_history import store
from modules import document_manager, security
from source_preview import highlight

bp = Blueprint("source_preview", __name__)

_MAX_TEXT = 8000   # characters of answer / question used for matching


def _text(value) -> str:
    return value[:_MAX_TEXT] if isinstance(value, str) else ""


def _page_number(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, str) and value.isdigit():
        return int(value) or None
    return None


def _own_document_named(user_id: str, filename) -> str | None:
    """The id of the user's one document called `filename`, if exactly one is."""
    if not isinstance(filename, str) or not filename:
        return None
    matches = [r["document_id"] for r in document_manager.list_documents(user_id) if r.get("filename") == filename]
    return matches[0] if len(matches) == 1 else None


def _error(message: str, status: int, **extra):
    return jsonify({"success": False, "error": message, **extra}), status


@bp.route("/api/chat/source", methods=["POST"])
@security.api_login_required
def source_page():
    user_id = security.current_user_id()
    data = security.json_body()
    page_number = _page_number(data.get("page_number"))
    if page_number is None:
        return _error("Which page? A page number is needed.", 400)
    document_id = data.get("document_id")
    if not isinstance(document_id, str) or not document_id:
        document_id = _own_document_named(user_id, data.get("filename"))
        if document_id is None:
            return _error("That document isn't available any more.", 404)

    problem = store.document_access(user_id, document_id)
    if problem == "locked":
        return _error("This document is locked. Open it and enter its password to see this page.", 403,
                      locked=True, view_url=url_for("shared_document_view", document_id=document_id))
    if problem:
        return _error("That document isn't available any more.", 404)

    owner_id, record = document_manager.get_any_document(document_id)
    pages = document_manager.get_document_text(owner_id, document_id) or []
    page = next((p for p in pages if p.get("page_number") == page_number), None)
    if page is None:
        return _error(f"Page {page_number} isn't in this document any more.", 404)
    text = page.get("text") or ""
    answer = "\n".join(part for part in (_text(data.get("answer")), _text(data.get("english"))) if part)
    return jsonify({
        "success": True,
        "document_id": document_id,
        "filename": record["filename"],
        "page_number": page_number,
        "page_count": record.get("page_count") or len(pages),
        "text": text,
        "highlights": highlight.find_highlights(text, answer, _text(data.get("question"))),
        "view_url": url_for("document_view" if owner_id == user_id else "shared_document_view",
                            document_id=document_id),
    })
