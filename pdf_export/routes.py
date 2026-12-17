"""
Flask blueprint for exporting the saved chats as PDF downloads.

    GET /api/chat/export/pdf                           the main chat
    GET /api/chat/documents/<document_id>/export/pdf   one document's own chat
    GET /documents/<document_id>/export/<txt|pdf>      a document's extracted text
                                                       (the document page's Export text menu)

The user comes from the session only (modules/security), never from the request,
and the same lock rules as the chats themselves apply (chat_history.store): a
password-protected document's chat exports only while it is unlocked, and in the
main chat its answers come out as "Locked" placeholders. A PDF holds private
document content, so it is never cached.

Register with:  app.register_blueprint(pdf_export.routes.bp)
"""

from __future__ import annotations

import os
import re
from datetime import datetime

from flask import Blueprint, abort, redirect, send_file, url_for

from chat_history import store
from chat_history.routes import access_error
from modules import document_manager, security
from pdf_export import chat_pdf, text_export

bp = Blueprint("pdf_export", __name__)


def _download(pdf, name: str):
    response = send_file(pdf, mimetype="application/pdf", as_attachment=True,
                         download_name=f"{name}_{datetime.now():%Y-%m-%d}.pdf")
    response.headers["Cache-Control"] = "no-store"
    return response


@bp.route("/api/chat/export/pdf")
@security.api_login_required
def export_pdf():
    user_id = security.current_user_id()
    messages = store.readable(user_id, store.load(user_id))
    return _download(chat_pdf.build(user_id, messages, username=security.current_username()), "chat_history")


@bp.route("/api/chat/documents/<document_id>/export/pdf")
@security.api_login_required
def export_document_pdf(document_id):
    user_id = security.current_user_id()
    error = access_error(user_id, document_id)
    if error:
        return error
    filename = document_manager.get_any_document(document_id)[1]["filename"]
    pdf = chat_pdf.build(user_id, store.load(user_id, document_id), username=security.current_username(),
                         subtitle=f"Chat about {filename}")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(filename)[0]).strip("_")[:60] or "document"
    return _download(pdf, f"chat_{stem}")


_TEXT_FORMATS = {"txt": "text/plain; charset=utf-8", "pdf": "application/pdf"}


@bp.route("/documents/<document_id>/export/<fmt>")
@security.login_required
def export_text(document_id, fmt):
    """The document's extracted text as a .txt or .pdf download. Same rule as
    viewing it: the owner's own or a Public document, and a password-protected one
    only while it is unlocked — otherwise back to its page, which asks for the
    password. A plain link, not an API call, so it never relocks anything."""
    if fmt not in _TEXT_FORMATS:
        abort(404)
    user_id = security.current_user_id()
    problem = store.document_access(user_id, document_id)
    if problem == "locked":
        return redirect(url_for("shared_document_view", document_id=document_id))
    if problem:
        abort(404)
    owner_id, record = document_manager.get_any_document(document_id)
    pages = document_manager.get_document_text(owner_id, document_id) or []
    if fmt == "pdf":
        data = text_export.build_pdf(record, pages, username=security.current_username())
    else:
        data = text_export.build_txt(record, pages)
    response = send_file(data, mimetype=_TEXT_FORMATS[fmt], as_attachment=True,
                         download_name=text_export.download_name(record, fmt))
    response.headers["Cache-Control"] = "no-store"
    return response
