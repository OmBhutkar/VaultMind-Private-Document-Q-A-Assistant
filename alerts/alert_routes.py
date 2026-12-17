"""
Flask blueprint for the alerts feature.

    GET  /alerts                     the Alerts page (the bell opens it)
    GET  /api/alerts                 the signed-in user's open alerts   (?severity=critical  ?limit=5)
    GET  /api/alerts/count           how many, and how many need attention
    GET  /api/alerts/completed       the alerts marked as read ("completed events")
    GET  /api/alerts/panel           the page's body + the bell, rendered, for the browser to swap in
    GET  /api/alerts/<id>            one alert in full
    POST /api/alerts/<id>/complete   mark an alert as read: it moves to the completed events
    POST /api/alerts/<id>/reopen     move a completed event back to the alerts
    POST /api/alerts/<id>/snooze     {"days": 1-365, default 7}: hide it until then (alerts/snooze_store.py)
    POST /api/alerts/<id>/unsnooze   show a snoozed alert again now
    GET  /api/alerts/<id>/calendar.ics   "Add to Calendar": an .ics file (alerts/calendar_export.py)
    POST   /api/alerts/reminders           the user's own reminder on a document (alerts/custom_reminders.py)
    DELETE /api/alerts/reminders/<id>      delete one of those

Like every route in this app the user comes from the session only
(modules/security), never from the request, so one user can never read another
user's alerts. The blueprint also puts `alert_summary` into every template for a
signed-in user — that is what the bell in the app bar shows.

Alerts of a locked (Private) document are not here until it is unlocked with
its password (POST /shared/<id>/unlock, the same as everywhere else); the page
lists such documents by name with a password box (alert_service.
get_locked_documents). The unlock only lasts while the user stays on the page —
see app.py's relock-on-navigation — and the panel/complete/reopen endpoints are
deliberately NOT pages, so using them never relocks anything.

Register with:  app.register_blueprint(alert_routes.bp)
"""

from __future__ import annotations

import logging

from flask import Blueprint, Response, jsonify, render_template, request

from alerts import alert_formatter, alert_service, calendar_export, custom_reminders, snooze_store
from alerts.models import Alert
from modules import security

logger = logging.getLogger(__name__)

bp = Blueprint("alerts", __name__)


def safe_alerts(user_id: str) -> list[Alert]:
    """The user's alerts, or none if they can't be computed — for pages that
    show alerts but must still load if the feature has a problem."""
    try:
        return alert_service.get_alerts(user_id)
    except Exception:
        logger.exception("Could not compute alerts for user_id=%s", user_id)
        return []


def _safely(what: str, call, user_id: str) -> list:
    try:
        return call(user_id)
    except Exception:
        logger.exception("Could not compute %s for user_id=%s", what, user_id)
        return []


def _panel_context(user_id: str) -> dict:
    """What the page body is drawn from."""
    return {
        "open_alerts": safe_alerts(user_id),
        "snoozed": _safely("snoozed alerts", alert_service.get_snoozed, user_id),
        "completed": _safely("completed alerts", alert_service.get_completed, user_id),
        "locked_docs": _safely("locked-document alerts", alert_service.get_locked_documents, user_id),
    }


def _payload(user_id: str) -> dict:
    """The page body and the app-bar bell, freshly rendered. Every action
    answers with this, so the browser shows exactly what the server now holds
    instead of working the new state out for itself."""
    context = _panel_context(user_id)
    return {
        "success": True,
        "panel": render_template("_alerts_panel.html", **context),
        "bell": render_template("_alert_bell.html", active="alerts"),
        "summary": alert_service.summarize(context["open_alerts"]),
    }


@bp.app_template_global()
def add_to_calendar_url(alert) -> str:
    """The "Add to Calendar" link of an alert (an Alert or its dict): Google Calendar
    with the event filled in (alerts/calendar_export)."""
    return calendar_export.google_calendar_url(alert)


@bp.app_context_processor
def inject_alert_summary() -> dict:
    user_id = security.current_user_id()
    if not user_id:
        return {}
    return {"alert_summary": alert_service.summarize(safe_alerts(user_id))}


@bp.route("/alerts")
@security.login_required
def alerts_page():
    user_id = security.current_user_id()
    return render_template("alerts.html", username=security.current_username(), active="alerts",
                           reveal=True, **_panel_context(user_id))


@bp.route("/api/alerts")
@security.api_login_required
def list_alerts():
    alerts = alert_service.get_alerts(security.current_user_id())
    summary = alert_service.summarize(alerts)
    severity = request.args.get("severity")
    if severity in alert_service.SEVERITIES:
        alerts = [a for a in alerts if a.severity == severity]
    limit = request.args.get("limit", type=int)
    if limit is not None and limit >= 0:
        alerts = alerts[:limit]
    return jsonify({"success": True, "alerts": [a.to_dict() for a in alerts],
                    "count": len(alerts), "summary": summary})


@bp.route("/api/alerts/count")
@security.api_login_required
def alert_count():
    return jsonify({"success": True, **alert_service.get_summary(security.current_user_id())})


@bp.route("/api/alerts/completed")
@security.api_login_required
def completed_alerts():
    completed = alert_service.get_completed(security.current_user_id())
    return jsonify({"success": True, "completed": completed, "count": len(completed)})


@bp.route("/api/alerts/panel")
@security.api_login_required
def alerts_panel():
    return jsonify(_payload(security.current_user_id()))


@bp.route("/api/alerts/<alert_id>/complete", methods=["POST"])
@security.api_login_required
def complete_alert(alert_id: str):
    user_id = security.current_user_id()
    if alert_service.complete(user_id, alert_id) is None:
        return jsonify({"success": False, "error": "That alert is no longer there."}), 404
    return jsonify(_payload(user_id))


@bp.route("/api/alerts/<alert_id>/reopen", methods=["POST"])
@security.api_login_required
def reopen_alert(alert_id: str):
    user_id = security.current_user_id()
    if not alert_service.reopen(user_id, alert_id):
        return jsonify({"success": False, "error": "That completed event is no longer there."}), 404
    return jsonify(_payload(user_id))


@bp.route("/api/alerts/<alert_id>/snooze", methods=["POST"])
@security.api_login_required
def snooze_alert(alert_id: str):
    """{"days": N}: any whole number of days from 1 to 365; 7 when left out
    (alerts/snooze_store.py)."""
    user_id = security.current_user_id()
    days = security.json_body().get("days", snooze_store.DEFAULT_DAYS)
    if not snooze_store.valid_days(days):
        return jsonify({"success": False, "error": f"Enter a number of days from {snooze_store.MIN_DAYS} "
                                                    f"to {snooze_store.MAX_DAYS}."}), 400
    snoozed = alert_service.snooze(user_id, alert_id, days)
    if snoozed is None:
        return jsonify({"success": False, "error": "That alert is no longer there."}), 404
    _alert, until = snoozed
    return jsonify({**_payload(user_id), "snooze_until": until.isoformat(),
                    "snooze_until_display": alert_formatter.format_date(until)})


@bp.route("/api/alerts/<alert_id>/unsnooze", methods=["POST"])
@security.api_login_required
def unsnooze_alert(alert_id: str):
    user_id = security.current_user_id()
    if not alert_service.unsnooze(user_id, alert_id):
        return jsonify({"success": False, "error": "That snoozed alert is no longer there."}), 404
    return jsonify(_payload(user_id))


@bp.route("/api/alerts/reminders", methods=["POST"])
@security.api_login_required
def add_reminder():
    """{"document_id", "title", "date": "YYYY-MM-DD", "password"?}: the user's own reminder
    on one of their documents (alerts/custom_reminders.py). A locked Private document
    needs its password — under the same wrong-attempt lockout as unlocking it."""
    from modules import access_control, document_manager

    user_id = security.current_user_id()
    data = security.json_body()
    document_id = str(data.get("document_id") or "")
    if access_control.is_locked_out(user_id, document_id):
        wait = access_control.lockout_seconds_remaining(user_id, document_id)
        return jsonify({"success": False, "error": f"Too many incorrect attempts. Try again in {wait} seconds."}), 429
    # Only a locked document checks the PIN here; for any other, none is looked at.
    pin_checked = access_control.needs_password(user_id, user_id, document_manager.get_document(user_id, document_id))
    try:
        alert = alert_service.add_reminder(user_id, document_id, str(data.get("title") or ""),
                                           str(data.get("date") or ""), str(data.get("password") or "") or None)
    except document_manager.WrongPasswordError as exc:
        access_control.record_failed_attempt(user_id, document_id)
        return jsonify({"success": False, "error": str(exc)}), 400
    except custom_reminders.ReminderLocked as exc:
        return jsonify({"success": False, "error": str(exc), "locked": True}), 403
    except custom_reminders.ReminderError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    if pin_checked:                                  # it was checked, and it was right
        access_control.reset_failed_attempts(user_id, document_id)
    return jsonify({"success": True, "alert": alert.to_dict(),
                    "message": f"Reminder set for {alert.date_display}.",
                    "summary": alert_service.get_summary(user_id)})


@bp.route("/api/alerts/reminders/<reminder_id>", methods=["DELETE"])
@security.api_login_required
def delete_reminder(reminder_id: str):
    user_id = security.current_user_id()
    if not alert_service.delete_reminder(user_id, reminder_id):
        return jsonify({"success": False, "error": "That reminder is no longer there."}), 404
    return jsonify(_payload(user_id))


@bp.route("/api/alerts/<alert_id>/calendar.ics")
@security.api_login_required
def alert_calendar(alert_id: str):
    """The alert as an all-day calendar event on its exact date (alerts/
    calendar_export.py) — for Google Calendar, Outlook and Apple Calendar."""
    alert = alert_service.find_alert(security.current_user_id(), alert_id)
    if alert is None:
        return jsonify({"success": False, "error": "Not found"}), 404
    response = Response(calendar_export.build_ics(alert), mimetype="text/calendar")
    response.headers["Content-Type"] = "text/calendar; charset=utf-8"
    response.headers["Content-Disposition"] = f'attachment; filename="{calendar_export.filename(alert)}"'
    response.headers["Cache-Control"] = "no-store"
    return response


@bp.route("/api/alerts/<alert_id>")
@security.api_login_required
def alert_detail(alert_id: str):
    alert = alert_service.get_alert(security.current_user_id(), alert_id)
    if alert is None:
        return jsonify({"success": False, "error": "Not found"}), 404
    return jsonify({"success": True, "alert": alert.to_dict()})
