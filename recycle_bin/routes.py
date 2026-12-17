"""
The Recycle bin page and its actions (opened from the username menu in the app bar).

    GET  /recycle-bin                       the page
    POST /api/recycle-bin/<id>/restore      back to My Documents
    POST /api/recycle-bin/<id>/text         its text, to look at  {"password"} if it is locked
    POST /api/recycle-bin/<id>/erase        delete forever        {"password"} if it is locked
    POST /api/recycle-bin/empty             erase everything      {"password"} if any is locked

Only the signed-in user's own bin (the user comes from the session). A document that
was Private (password-protected) when it was deleted stays locked in the bin: reading
or erasing it takes the 4-digit document password, under the same wrong-PIN lockout
as everywhere else. Restoring needs no password — it comes back still Private and
locked, so nothing is revealed.
"""

from __future__ import annotations

from flask import Blueprint, jsonify, render_template, url_for

from modules import access_control, auth, security
from recycle_bin import store

bp = Blueprint("recycle_bin", __name__)

_EMPTY_KEY = "recycle-bin-empty"   # the lockout counter for "Empty recycle bin"


def _error(message: str, status: int, **extra):
    return jsonify({"success": False, "error": message, **extra}), status


def _check_pin(user_id: str, key: str, password) -> tuple | None:
    """None when `password` is the user's document password; otherwise the error response."""
    if access_control.is_locked_out(user_id, key):
        wait = access_control.lockout_seconds_remaining(user_id, key)
        return _error(f"Too many incorrect attempts. Try again in {wait} seconds.", 429)
    password = str(password or "")
    if not access_control.verify_pin(password):
        return _error("Enter your 4-digit document password.", 400, needs_password=True)
    if not auth.verify_document_password(user_id, password):
        access_control.record_failed_attempt(user_id, key)
        return _error("Incorrect password.", 400, needs_password=True)
    access_control.reset_failed_attempts(user_id, key)
    return None


def view(entry: dict) -> dict:
    """What the page and the API show of an entry — never its text."""
    left = store.days_left(entry)
    return {
        "document_id": entry["document_id"],
        "filename": entry.get("filename") or "Document",
        "category": entry.get("category") or "",
        "page_count": entry.get("page_count") or 0,
        "deleted_on": store._deleted_at(entry).astimezone().strftime("%d %b %Y"),
        "expires_on": store.expires_on(entry),
        "days_left": left,
        "days_label": f"{left} day{'' if left == 1 else 's'} left",
        "soon": left <= 3,
        "locked": store.is_locked(entry),
    }


@bp.app_context_processor
def inject_recycle_bin_count() -> dict:
    user_id = security.current_user_id()
    if not user_id:
        return {}
    try:
        count = store.count(user_id)
    except Exception:   # the app bar must never fail over this
        count = 0
    return {"recycle_bin_count": count, "recycle_bin_days": store.RETENTION_DAYS,
            "recycle_bin_url": url_for("recycle_bin.recycle_bin_page")}


@bp.route("/recycle-bin")
@security.login_required
def recycle_bin_page():
    user_id = security.current_user_id()
    items = [view(entry) for entry in store.entries(user_id)]
    return render_template("recycle_bin.html", username=security.current_username(), active="recycle_bin",
                           items=items, retention_days=store.RETENTION_DAYS)


@bp.route("/api/recycle-bin/<document_id>/restore", methods=["POST"])
@security.api_login_required
def restore(document_id):
    user_id = security.current_user_id()
    try:
        record = store.restore(user_id, document_id)
    except store.RestoreError as exc:
        return _error(str(exc), 409)
    if record is None:
        return _error("That document is no longer in the Recycle bin.", 404)
    return jsonify({"success": True, "document_id": document_id, "filename": record["filename"],
                    "category": record["category"], "count": store.count(user_id),
                    "view_url": url_for("document_view", document_id=document_id)})


@bp.route("/api/recycle-bin/<document_id>/text", methods=["POST"])
@security.api_login_required
def text(document_id):
    user_id = security.current_user_id()
    entry = store.get(user_id, document_id)
    if entry is None:
        return _error("That document is no longer in the Recycle bin.", 404)
    if store.is_locked(entry):
        problem = _check_pin(user_id, document_id, security.json_body().get("password"))
        if problem:
            return problem
    pages = store.pages(user_id, document_id) or []
    return jsonify({"success": True, **view(entry),
                    "pages": [{"page_number": p.get("page_number"), "text": p.get("text") or ""} for p in pages]})


@bp.route("/api/recycle-bin/<document_id>/erase", methods=["POST"])
@security.api_login_required
def erase(document_id):
    user_id = security.current_user_id()
    entry = store.get(user_id, document_id)
    if entry is None:
        return _error("That document is no longer in the Recycle bin.", 404)
    if store.is_locked(entry):
        problem = _check_pin(user_id, document_id, security.json_body().get("password"))
        if problem:
            return problem
    store.erase(user_id, document_id)
    return jsonify({"success": True, "count": store.count(user_id)})


@bp.route("/api/recycle-bin/empty", methods=["POST"])
@security.api_login_required
def empty():
    user_id = security.current_user_id()
    items = store.entries(user_id)
    if any(store.is_locked(entry) for entry in items):
        problem = _check_pin(user_id, _EMPTY_KEY, security.json_body().get("password"))
        if problem:
            return problem
    return jsonify({"success": True, "erased": store.erase_all(user_id), "count": 0})
