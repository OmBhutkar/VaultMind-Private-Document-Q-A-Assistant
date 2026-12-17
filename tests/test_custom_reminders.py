"""
Custom reminders (alerts/custom_reminders.py): the user's own alert on one of their
documents. It joins the document's own dates as an ordinary alert — Mark as read,
Snooze, Add to Calendar and the bell all work on it — follows the same lock rule, and
goes with its document. Also: the dashboard's bulk-upload markup.
"""

from __future__ import annotations

from datetime import date, timedelta
from urllib.parse import parse_qs, urlparse

import pytest

from alerts import alert_service, calendar_export, custom_reminders
from modules import document_manager
from tests import helpers


def _in(days: int) -> str:
    return (date.today() + timedelta(days=days)).isoformat()


def _add(client, document_id, title="Renew passport", when=None, **extra):
    return client.post("/api/alerts/reminders",
                       json={"document_id": document_id, "title": title, "date": when or _in(20), **extra})


def _open(client) -> list[dict]:
    return client.get("/api/alerts").get_json()["alerts"]


@pytest.fixture()
def vault(client):
    user = helpers.register(client, "reminder_user")
    passport = helpers.add_document(user, "Passport.pdf", "Passport No.: Z1234567\nName: Om Bhutkar", "Identity")
    return {"client": client, "user": user, "passport": passport}


# --------------------------------------------------------------------------- #
# adding
# --------------------------------------------------------------------------- #

def test_a_reminder_becomes_an_alert_on_its_document(vault):
    client = vault["client"]
    before = client.get("/api/alerts/count").get_json()["count"]
    response = _add(client, vault["passport"]["document_id"], "Renew passport", _in(20))
    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["message"].startswith("Reminder set for ")
    alert = next(a for a in _open(client) if a["custom"])
    assert alert["subject"] == "Renew passport" and alert["title"] == "Passport"
    assert alert["date"] == _in(20) and alert["action_type"] == "reminder"
    assert alert["message"] == "Reminder in 20 days" and alert["severity"] == "upcoming"
    assert alert["document_id"] == vault["passport"]["document_id"]
    assert client.get("/api/alerts/count").get_json()["count"] == before + 1


def test_a_reminder_shows_however_far_ahead_and_today_is_critical(vault):
    client, doc = vault["client"], vault["passport"]["document_id"]
    _add(client, doc, "Five years on", _in(5 * 365))
    _add(client, doc, "Today", _in(0))
    alerts = {a["subject"]: a for a in _open(client) if a["custom"]}
    assert set(alerts) == {"Five years on", "Today"}
    assert alerts["Today"]["message"] == "Reminder today" and alerts["Today"]["severity"] == "critical"


def test_two_reminders_on_the_same_day_are_two_alerts(vault):
    client, doc = vault["client"], vault["passport"]["document_id"]
    _add(client, doc, "Book appointment", _in(10))
    _add(client, doc, "Get photos", _in(10))
    assert len([a for a in _open(client) if a["custom"]]) == 2


@pytest.mark.parametrize("title, when, message", [
    ("", None, "Say what the reminder is for"),
    ("   ", None, "Say what the reminder is for"),
    ("x" * 121, None, "under 120"),
    ("Renew", "not-a-date", "Choose the date"),
    ("Renew", "", "Choose the date"),
    ("Renew", "2020-01-01", "today or a later date"),
    ("Renew", (date.today() + timedelta(days=366 * 11)).isoformat(), "within 10 years"),
])
def test_a_bad_reminder_is_refused_with_its_reason(vault, title, when, message):
    response = vault["client"].post("/api/alerts/reminders", json={
        "document_id": vault["passport"]["document_id"], "title": title,
        "date": when if when is not None else _in(5)})
    assert response.status_code == 400 and message in response.get_json()["error"]


def test_a_reminder_needs_a_login(client):
    assert client.post("/api/alerts/reminders", json={}).status_code == 401
    assert client.delete("/api/alerts/reminders/r0123456789abcde").status_code == 401


def test_only_your_own_documents(vault):
    client, doc = vault["client"], vault["passport"]["document_id"]
    client.get("/logout")
    helpers.register(client, "reminder_stranger")
    response = _add(client, doc)
    assert response.status_code == 400 and "no longer there" in response.get_json()["error"]
    assert custom_reminders.entries(vault["user"]) == []


# --------------------------------------------------------------------------- #
# everything an alert can do
# --------------------------------------------------------------------------- #

def _reminder_id(client) -> str:
    return next(a["id"] for a in _open(client) if a["custom"])


def test_mark_as_read_snooze_and_calendar_work_on_reminders(vault):
    client = vault["client"]
    _add(client, vault["passport"]["document_id"], "Renew passport", _in(40))
    reminder_id = _reminder_id(client)

    snoozed = client.post(f"/api/alerts/{reminder_id}/snooze", json={"days": 7}).get_json()
    assert snoozed["snooze_until"] == _in(7)
    assert "your reminder" in snoozed["panel"]
    assert client.post(f"/api/alerts/{reminder_id}/unsnooze").status_code == 200

    html = client.get("/alerts").get_data(as_text=True)
    assert "Your reminder" in html and 'class="pg-ibtn al-delete-reminder-btn"' in html
    link = next(a for a in alert_service.get_alerts(vault["user"]) if a.id == reminder_id)
    params = parse_qs(urlparse(calendar_export.google_calendar_url(link)).query)
    assert params["text"] == ["Renew passport: Passport"]           # called what the user called it
    assert params["dates"] == [f"{_in(40).replace('-', '')}/{_in(41).replace('-', '')}"]

    assert client.post(f"/api/alerts/{reminder_id}/complete").status_code == 200
    assert reminder_id in [c["id"] for c in client.get("/api/alerts/completed").get_json()["completed"]]


def test_a_new_reminder_shows_at_once_despite_the_alerts_cache(vault):
    client = vault["client"]
    alert_service.get_alerts(vault["user"])                       # fill the cache
    _add(client, vault["passport"]["document_id"])
    assert any(a.custom for a in alert_service.get_alerts(vault["user"]))


# --------------------------------------------------------------------------- #
# deleting
# --------------------------------------------------------------------------- #

def test_deleting_a_reminder_removes_it_everywhere(vault):
    client = vault["client"]
    _add(client, vault["passport"]["document_id"])
    reminder_id = _reminder_id(client)
    client.post(f"/api/alerts/{reminder_id}/snooze", json={"days": 7})
    response = client.delete(f"/api/alerts/reminders/{reminder_id}")
    assert response.status_code == 200 and "panel" in response.get_json()
    assert not any(a["custom"] for a in _open(client))
    assert alert_service.get_snoozed(vault["user"]) == []
    assert client.delete(f"/api/alerts/reminders/{reminder_id}").status_code == 404


def test_a_documents_own_alert_cannot_be_deleted_as_a_reminder(client):
    user = helpers.register(client, "reminder_doc_alert")
    helpers.add_document(user, "Health_Insurance.pdf",
                         f"Expiry Date: {(date.today() + timedelta(days=30)).strftime('%d-%b-%Y')}", "Insurance")
    alert_id = _open(client)[0]["id"]
    assert client.delete(f"/api/alerts/reminders/{alert_id}").status_code == 404
    assert _open(client)[0]["id"] == alert_id


def test_another_users_reminder_cannot_be_deleted(vault):
    client = vault["client"]
    _add(client, vault["passport"]["document_id"])
    reminder_id = _reminder_id(client)
    client.get("/logout")
    helpers.register(client, "reminder_thief")
    assert client.delete(f"/api/alerts/reminders/{reminder_id}").status_code == 404
    assert [e["id"] for e in custom_reminders.entries(vault["user"])] == [reminder_id]


def test_a_deleted_documents_reminders_wait_in_the_recycle_bin_and_go_when_it_is_erased(vault):
    from recycle_bin import store as recycle_bin

    doc_id = vault["passport"]["document_id"]
    _add(vault["client"], doc_id)
    assert document_manager.delete_document(vault["user"], doc_id)
    assert not [a for a in _open(vault["client"]) if a.get("custom")]   # not shown while it is in the bin
    assert recycle_bin.restore(vault["user"], doc_id)
    assert [a for a in _open(vault["client"]) if a.get("custom")]       # restored with it
    assert document_manager.delete_document(vault["user"], doc_id)
    assert recycle_bin.erase(vault["user"], doc_id)
    assert custom_reminders.entries(vault["user"]) == []


# --------------------------------------------------------------------------- #
# locked (Private) documents
# --------------------------------------------------------------------------- #

def _private(vault):
    document_manager.make_private(vault["user"], vault["passport"]["document_id"], "1234")
    return vault["passport"]["document_id"]


def test_a_locked_document_needs_its_password_to_add_a_reminder(vault):
    client, doc = vault["client"], _private(vault)
    locked = _add(client, doc)
    assert locked.status_code == 403 and locked.get_json()["locked"] is True
    wrong = _add(client, doc, password="9999")
    assert wrong.status_code == 400 and wrong.get_json()["error"] == "Incorrect password."
    assert _add(client, doc, password="1234").status_code == 200


def test_a_locked_documents_reminder_stays_hidden_until_it_is_unlocked(vault):
    client, doc = vault["client"], _private(vault)
    _add(client, doc, "Renew passport", password="1234")
    assert not any(a["custom"] for a in _open(client))            # hidden with the document
    locked_row = next(d for d in alert_service.get_locked_documents(vault["user"]) if d["document_id"] == doc)
    assert locked_row["open"] == 1                                  # ... but counted behind the password box
    reminder_id = custom_reminders.entries(vault["user"])[0]["id"]
    assert client.delete(f"/api/alerts/reminders/{reminder_id}").status_code == 404   # untouchable meanwhile
    assert client.post(f"/shared/{doc}/unlock", json={"password": "1234"}).status_code == 200
    assert any(a["custom"] for a in _open(client))


def test_wrong_passwords_lock_adding_reminders_out(vault):
    client, doc = vault["client"], _private(vault)
    for _ in range(5):
        _add(client, doc, password="0000")
    assert _add(client, doc, password="1234").status_code == 429


# --------------------------------------------------------------------------- #
# the pages
# --------------------------------------------------------------------------- #

def test_my_documents_offers_add_reminder(vault):
    html = vault["client"].get("/documents").get_data(as_text=True)
    assert 'class="dl-pop-item reminder-btn"' in html and "Add reminder" in html
    assert 'class="lock-panel reminder-panel"' in html and 'type="date"' in html


def test_the_dashboard_takes_several_files_at_once(vault):
    html = vault["client"].get("/dashboard").get_data(as_text=True)
    assert 'id="fileInput"' in html and " multiple hidden>" in html
    assert 'id="batchBox"' in html and 'id="batchRowTemplate"' in html
    assert "several at once" in html


# --------------------------------------------------------------------------- #
# found by review: the lockout, odd JSON, completed reminders, time zones
# --------------------------------------------------------------------------- #

def test_a_request_that_checks_no_pin_never_clears_the_wrong_pin_count(vault):
    """Wrong guesses on a Public document must not be wiped by a reminder (or a rename,
    download or delete) that checked no PIN at all — or guessing would be unlimited."""
    client, doc = vault["client"], vault["passport"]["document_id"]     # Public
    other = helpers.add_document(vault["user"], "Bank.pdf", "Account No.: 123", "Bank")
    document_manager.make_private(vault["user"], other["document_id"], "1234")   # the account's PIN is set
    for _ in range(4):
        assert client.post(f"/documents/{doc}/make-private", json={"password": "0000"}).status_code == 400
    assert _add(client, doc, password="0").status_code == 200           # no PIN checked ...
    assert client.post(f"/documents/{doc}/rename", json={"name": "Passport 2", "password": "0"}).status_code == 200
    assert client.get(f"/documents/{doc}/download").status_code == 200   # ... nor here
    assert client.post(f"/documents/{doc}/make-private", json={"password": "0000"}).status_code == 400  # 5th wrong guess
    assert client.post(f"/documents/{doc}/make-private", json={"password": "1234"}).status_code == 429  # locked out


@pytest.mark.parametrize("body", ["[1, 2]", '"abc"', "42"])
def test_json_that_is_not_an_object_is_a_400_not_a_crash(vault, body):
    client = vault["client"]
    response = client.post("/api/alerts/reminders", data=body, content_type="application/json")
    assert response.status_code == 400
    alert = client.post("/api/alerts/reminders",
                        json={"document_id": vault["passport"]["document_id"], "title": "x", "date": _in(3)})
    alert_id = next(a["id"] for a in _open(client) if a["custom"])
    assert client.post(f"/api/alerts/{alert_id}/snooze", data=body, content_type="application/json").status_code == 200
    assert alert.status_code == 200


def test_a_reminder_marked_as_read_can_still_be_deleted(vault):
    client = vault["client"]
    _add(client, vault["passport"]["document_id"])
    reminder_id = _reminder_id(client)
    panel = client.post(f"/api/alerts/{reminder_id}/complete").get_json()["panel"]
    done_tab = panel.split('id="alTabDone"')[1]
    assert f'class="pg-ibtn al-delete-reminder-btn" data-id="{reminder_id}"' in done_tab
    assert client.delete(f"/api/alerts/reminders/{reminder_id}").status_code == 200
    assert client.get("/api/alerts/completed").get_json()["completed"] == []


def test_a_browser_a_day_behind_the_server_can_still_choose_its_today(vault):
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    assert _add(vault["client"], vault["passport"]["document_id"], "x", yesterday).status_code == 200
    two_days_ago = (date.today() - timedelta(days=2)).isoformat()
    assert _add(vault["client"], vault["passport"]["document_id"], "x", two_days_ago).status_code == 400
