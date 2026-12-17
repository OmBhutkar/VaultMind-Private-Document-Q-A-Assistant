"""
Session gating for every protected route.

CRITICAL SECURITY INVARIANT: the authenticated user's identity always comes
from current_user_id() (i.e. from the signed Flask session cookie set at
login), never from a request parameter, form field, JSON body, or URL
segment. Routes must not accept a "user_id" from the client and use it for
anything — see modules/vector_store.py and modules/rag.py, which take
user_id as a required argument precisely so a route can't forget to scope a
query to it.
"""

from __future__ import annotations

from functools import wraps

from flask import jsonify, redirect, request, session, url_for


def json_body() -> dict:
    """The request's JSON object, or {} — also when the body is valid JSON that is not
    an object ([1, 2], "abc"), which would otherwise crash `.get()` into a 500."""
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def current_user_id() -> str | None:
    return session.get("user_id")


def current_username() -> str | None:
    return session.get("username")


def login_required(view):
    """For HTML page routes: redirects to /login when not authenticated."""

    @wraps(view)
    def wrapped(*args, **kwargs):
        if current_user_id() is None:
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


def api_login_required(view):
    """For JSON API routes: 401 JSON instead of a redirect."""

    @wraps(view)
    def wrapped(*args, **kwargs):
        if current_user_id() is None:
            return jsonify({"success": False, "error": "Authentication required"}), 401
        return view(*args, **kwargs)

    return wrapped
