"""
    POST /api/chat/actions/<token>/confirm   {"password": "1234"} when the card asks for the PIN
         -> {"success", "message", "links": [{"label", "href", "download"}], "changed"}
    POST /api/chat/actions/<token>/cancel

The token comes from the confirmation card (chat_actions/service.handle) and works only
for the user who asked, once, within 10 minutes.
"""

from __future__ import annotations

from flask import Blueprint, jsonify

from chat_actions import service
from modules import security

bp = Blueprint("chat_actions", __name__)


@bp.route("/api/chat/actions/<token>/confirm", methods=["POST"])
@security.api_login_required
def confirm(token):
    data = security.json_body()
    status, payload = service.confirm(security.current_user_id(), token, str(data.get("password") or ""))
    return jsonify(payload), status


@bp.route("/api/chat/actions/<token>/cancel", methods=["POST"])
@security.api_login_required
def cancel(token):
    if not service.cancel(security.current_user_id(), token):
        return jsonify({"success": False, "error": "This request has expired."}), 404
    return jsonify({"success": True, "message": "Cancelled — nothing was changed."})
