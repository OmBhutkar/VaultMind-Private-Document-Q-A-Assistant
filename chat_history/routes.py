"""
Flask blueprint for the saved chats.

    GET  /api/chat/history                          the main chat ("Chat with My Documents")
    POST /api/chat/clear                            forget it
    GET  /api/chat/documents/<document_id>/history  one document's own chat
    POST /api/chat/documents/<document_id>/clear    forget it
    POST /api/chat/delete-all   {"password"}        every chat at once (the profile menu),
                                                    after the LOGIN password; a password-
                                                    protected document's chat is kept

The user comes from the session only (modules/security), never from the request.
A password-protected document's chat answers 403 {"locked": true} until the document
is unlocked in this session, exactly like its chat page; in the main chat, answers
from a locked document come back as "Locked" placeholders (store.readable).
None of these is a page, so none of them relocks anything (app.py).

Register with:  app.register_blueprint(chat_history.routes.bp)
"""

from __future__ import annotations

from flask import Blueprint, jsonify, url_for

from answer_cache import store as answer_cache
from chat_history import store
from modules import access_control, auth, security

bp = Blueprint("chat_history", __name__)

# The wrong-password counter for "Delete all chats" — the same 5 tries, then a minute's
# wait, as a document's PIN (modules/access_control), kept in its own slot.
_DELETE_ALL = "delete-all-chats"


@bp.app_context_processor
def inject_delete_chats_url() -> dict:
    """The profile menu's "Delete all chats" (templates/_nav.html)."""
    return {"delete_chats_url": url_for("chat_history.delete_all")} if security.current_user_id() else {}


def access_error(user_id: str, document_id: str):
    """The error response for a document chat this user may not read now, or None."""
    problem = store.document_access(user_id, document_id)
    if problem == "locked":
        return jsonify({"success": False, "locked": True,
                        "error": "This document is locked. Enter its password to see its chat."}), 403
    if problem:
        return jsonify({"success": False, "error": "Not found"}), 404
    return None


@bp.route("/api/chat/history")
@security.api_login_required
def history():
    user_id = security.current_user_id()
    return jsonify({"success": True, "messages": store.readable(user_id, store.load(user_id))})


@bp.route("/api/chat/clear", methods=["POST"])
@security.api_login_required
def clear():
    store.clear(security.current_user_id())
    return jsonify({"success": True})


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


@bp.route("/api/chat/delete-all", methods=["POST"])
@security.api_login_required
def delete_all():
    """Every chat of this user, after their LOGIN password — except the chats of
    password-protected documents (and the main chat's answers from them), which the
    user deletes from inside each document."""
    user_id = security.current_user_id()
    if access_control.is_locked_out(user_id, _DELETE_ALL):
        wait = access_control.lockout_seconds_remaining(user_id, _DELETE_ALL)
        return jsonify({"success": False, "error": f"Too many incorrect attempts. Try again in {wait} seconds."}), 429
    password = str(security.json_body().get("password") or "")
    if not password:
        return jsonify({"success": False, "error": "Enter your login password."}), 400
    user = auth.get_user(user_id)
    if user is None or auth.authenticate(user["username"], password) is None:
        access_control.record_failed_attempt(user_id, _DELETE_ALL)
        return jsonify({"success": False, "error": "Incorrect password."}), 400
    access_control.reset_failed_attempts(user_id, _DELETE_ALL)

    summary = store.delete_all(user_id)
    answer_cache.forget_all_except(user_id, [f"document:{d}" for d in summary["kept_ids"]])
    message = f"Deleted {_plural(summary['deleted'], 'chat')}." if summary["deleted"] else "There were no chats to delete."
    if summary["kept"]:
        message += (f" Kept the chats of {_plural(len(summary['kept']), 'password-protected document')} "
                    f"({', '.join(summary['kept'])}) — open each one to delete its chat.")
    return jsonify({"success": True, "deleted": summary["deleted"], "kept": summary["kept"],
                    "kept_main": summary["kept_main"], "message": message})


@bp.route("/api/chat/documents/<document_id>/history")
@security.api_login_required
def document_history(document_id):
    user_id = security.current_user_id()
    error = access_error(user_id, document_id)
    if error:
        return error
    return jsonify({"success": True, "messages": store.load(user_id, document_id)})


@bp.route("/api/chat/documents/<document_id>/clear", methods=["POST"])
@security.api_login_required
def document_clear(document_id):
    user_id = security.current_user_id()
    error = access_error(user_id, document_id)
    if error:
        return error
    store.clear(user_id, document_id)
    return jsonify({"success": True})
