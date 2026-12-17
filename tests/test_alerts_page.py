"""
The Alerts page and the password rules around it:

  - the bell opens /alerts; "Mark as read" moves an alert to Completed events
    (off the dashboard and the bell too) and "Move back" returns it;
  - completed events are per user, follow a deleted document, and a renewed
    document (a new date) brings its alert back;
  - the alerts of a Private (locked) document stay hidden — the page lists the
    document by name with a password box — until it is unlocked, they cannot be
    touched meanwhile, and leaving the page locks them again;
  - deleting a Private document needs its password, under the unlock lockout.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

import pytest

from alerts import alert_service, completion_store
from modules import document_manager
from tests import helpers

UNRENDERED_JINJA = re.compile(r"\{\{|\{%")


def _on(days: int) -> str:
    return (date.today() + timedelta(days=days)).strftime("%d-%b-%Y")


def _open_alerts(client) -> list[dict]:
    return client.get("/api/alerts").get_json()["alerts"]


def _completed(client) -> list[dict]:
    return client.get("/api/alerts/completed").get_json()["completed"]


def _done_tab(panel_html: str) -> str:
    return panel_html.split('id="alTabDone"')[1]


@pytest.fixture()
def vault(client):
    user = helpers.register(client, "reader")
    insurance = helpers.add_document(user, "Health_Insurance.pdf",
                                     f"Policy Number: HI-1\nExpiry Date: {_on(1)}", "Insurance")
    bill = helpers.add_document(user, "Electricity_Bill.pdf", f"Due Date: {_on(5)}", "Other")
    return {"client": client, "user": user, "insurance": insurance, "bill": bill}


def _alert_id(client, title: str) -> str:
    return next(a["id"] for a in _open_alerts(client) if a["title"] == title)


# --------------------------------------------------------------------------- #
# The page and the bell
# --------------------------------------------------------------------------- #

def test_the_alerts_page_lists_open_alerts_with_a_mark_as_read_button(vault):
    page = vault["client"].get("/alerts")
    html = page.get_data(as_text=True)
    assert page.status_code == 200 and not UNRENDERED_JINJA.search(html)
    assert "Health Insurance" in html and "Expires tomorrow" in html
    assert "Electricity Bill" in html and "Payment due in 5 days" in html
    assert html.count("Mark as read</span>") == 2
    assert "Completed events" in html and "Nothing completed yet" in html


def test_the_alerts_page_needs_a_login(client):
    resp = client.get("/alerts")
    assert resp.status_code == 302 and "/login" in resp.headers["Location"]
    assert client.get("/api/alerts/panel").status_code == 401
    assert client.post("/api/alerts/x/complete").status_code == 401
    assert client.post("/api/alerts/x/reopen").status_code == 401


def test_the_bell_and_the_dashboard_button_open_the_alerts_page(vault):
    html = vault["client"].get("/dashboard").get_data(as_text=True)
    bell = html.split('id="navAlerts"')[0].rsplit("<a", 1)[1]
    assert 'href="/alerts"' in bell
    hero = html.split('id="heroAlerts"')[0].rsplit("<a", 1)[1]
    assert 'href="/alerts"' in hero
    assert "Manage My Documents" in html.split('id="heroAlerts"')[0]       # the bell sits beside it
    assert ">2</span>" in html.split('id="heroAlerts"')[1].split("</a>")[0]   # two open alerts
    # On the Alerts page itself the bell is marked as the current page.
    on_page = vault["client"].get("/alerts").get_data(as_text=True)
    assert 'aria-current="page"' in on_page.split('id="navAlerts"')[1].split("</a>")[0]


# --------------------------------------------------------------------------- #
# Mark as read -> Completed events -> Move back
# --------------------------------------------------------------------------- #

def test_marking_an_alert_as_read_moves_it_to_completed_events(vault):
    client = vault["client"]
    alert_id = _alert_id(client, "Health Insurance")
    assert client.get("/api/alerts/count").get_json()["attention"] == 2

    resp = client.post(f"/api/alerts/{alert_id}/complete")
    data = resp.get_json()
    assert resp.status_code == 200 and data["success"]

    assert [a["title"] for a in _open_alerts(client)] == ["Electricity Bill"]
    done = _completed(client)
    assert [(a["title"], a["date_display"]) for a in done] == [("Health Insurance", _on(1))]
    assert done[0]["completed_display"] and done[0]["can_reopen"] is True

    # The answer carries the page body and the bell, already redrawn.
    assert "Health Insurance" in _done_tab(data["panel"]) and "Marked as read on" in data["panel"]
    assert "Health Insurance" not in data["panel"].split('id="alTabDone"')[0].split('id="alTabOpen"')[1]
    assert data["summary"]["count"] == 1
    assert 'id="navAlerts"' in data["bell"] and 'nav-bell-badge" aria-hidden="true">1<' in data["bell"]

    # ...and it is gone from the dashboard card and the bell everywhere.
    dashboard = client.get("/dashboard").get_data(as_text=True)
    assert ">1</span>" in dashboard.split('id="heroAlerts"')[1].split("</a>")[0]      # the button's count: one left
    assert 'nav-bell-badge" aria-hidden="true">1<' in dashboard
    assert client.get("/api/alerts/count").get_json()["attention"] == 1


def test_marking_an_unknown_or_already_completed_alert_is_a_404(vault):
    client = vault["client"]
    assert client.post("/api/alerts/does-not-exist/complete").status_code == 404
    alert_id = _alert_id(client, "Health Insurance")
    assert client.post(f"/api/alerts/{alert_id}/complete").status_code == 200
    again = client.post(f"/api/alerts/{alert_id}/complete")
    assert again.status_code == 404 and again.get_json()["success"] is False
    assert len(_completed(client)) == 1


def test_a_completed_event_can_be_moved_back(vault):
    client = vault["client"]
    alert_id = _alert_id(client, "Health Insurance")
    client.post(f"/api/alerts/{alert_id}/complete")
    assert [a["title"] for a in _open_alerts(client)] == ["Electricity Bill"]

    resp = client.post(f"/api/alerts/{alert_id}/reopen")
    assert resp.status_code == 200 and resp.get_json()["success"]
    assert [a["title"] for a in _open_alerts(client)] == ["Health Insurance", "Electricity Bill"]
    assert _completed(client) == []
    assert client.post(f"/api/alerts/{alert_id}/reopen").status_code == 404      # nothing left to move back


def test_an_event_that_no_longer_shows_cannot_be_moved_back(vault):
    """Its date has passed: moving it back would only make it vanish, so the
    page offers no button for it."""
    user = vault["user"]
    completion_store.mark(user, {
        "id": "old-event", "document_id": vault["bill"]["document_id"], "document_name": "Electricity_Bill.pdf",
        "title": "Electricity Bill", "subject": "", "action_label": "Event", "date": "2026-01-01",
        "date_display": "01-Jan-2026", "detail": "", "document_type": "Other"})
    (row,) = alert_service.get_completed(user)
    assert row["can_reopen"] is False
    panel = vault["client"].get("/api/alerts/panel").get_json()["panel"]
    assert "Event: 01-Jan-2026" in panel and "al-reopen-btn" not in panel


def test_completed_events_belong_to_one_user(vault):
    client = vault["client"]
    alert_id = _alert_id(client, "Health Insurance")
    client.get("/logout")
    helpers.register(client, "someone_else")
    assert client.post(f"/api/alerts/{alert_id}/complete").status_code == 404
    assert _completed(client) == []
    client.get("/logout")
    assert client.post("/login", json={"username": "reader", "password": "password123"}).status_code == 200
    assert "Health Insurance" in [a["title"] for a in _open_alerts(client)]        # untouched


def test_a_deleted_document_takes_its_completed_events_with_it(vault):
    client = vault["client"]
    client.post(f"/api/alerts/{_alert_id(client, 'Health Insurance')}/complete")
    assert len(_completed(client)) == 1
    assert client.delete(f"/documents/{vault['insurance']['document_id']}").status_code == 200
    assert _completed(client) == []
    assert "Health Insurance" not in client.get("/alerts").get_data(as_text=True)


def test_a_renewed_document_brings_its_alert_back(vault):
    client = vault["client"]
    client.post(f"/api/alerts/{_alert_id(client, 'Health Insurance')}/complete")
    assert [a["title"] for a in _open_alerts(client)] == ["Electricity Bill"]
    # The renewal: the same file, a new expiry date.
    helpers.add_document(vault["user"], "Health_Insurance.pdf", f"Policy Number: HI-1\nExpiry Date: {_on(30)}", "Insurance")
    assert [(a["title"], a["date_display"]) for a in _open_alerts(client)] == [
        ("Electricity Bill", _on(5)), ("Health Insurance", _on(30))]


# --------------------------------------------------------------------------- #
# Private documents: hidden until the password is entered
# --------------------------------------------------------------------------- #

@pytest.fixture()
def locked(vault):
    """Alice's insurance document is made Private (PIN 1234) — and locked."""
    helpers.lock_document(vault["user"], vault["insurance"]["document_id"], "1234")
    return vault


def test_a_private_documents_alerts_show_only_its_name_and_a_password_box(locked):
    client = locked["client"]
    for html in (client.get("/alerts").get_data(as_text=True),
                 client.get("/api/alerts/panel").get_json()["panel"]):
        assert "Health_Insurance.pdf" in html and "Unlock" in html and "1 alert" in html
        assert "Expires tomorrow" not in html and "Health Insurance" not in html and _on(1) not in html
        assert "Electricity Bill" in html                                       # the public one is there
    assert [a["title"] for a in _open_alerts(client)] == ["Electricity Bill"]
    assert client.get("/api/alerts/count").get_json()["count"] == 1


def test_a_private_documents_alerts_cannot_be_touched_while_it_is_locked(vault):
    client = vault["client"]
    alert_id = _alert_id(client, "Health Insurance")
    client.post(f"/api/alerts/{alert_id}/complete")
    helpers.lock_document(vault["user"], vault["insurance"]["document_id"], "1234")

    assert client.post(f"/api/alerts/{alert_id}/reopen").status_code == 404       # a completed one, locked
    assert client.get(f"/api/alerts/{alert_id}").status_code == 404
    assert _completed(client) == []
    panel = client.get("/api/alerts/panel").get_json()["panel"]
    assert "1 completed" in panel and "Marked as read" not in panel


def test_unlocking_shows_the_alerts_and_they_can_be_marked_as_read(locked):
    client = locked["client"]
    doc_id = locked["insurance"]["document_id"]

    wrong = client.post(f"/shared/{doc_id}/unlock", json={"password": "0000"})
    assert wrong.status_code == 401
    assert "Health Insurance" not in client.get("/api/alerts/panel").get_json()["panel"]

    assert client.post(f"/shared/{doc_id}/unlock", json={"password": "1234"}).status_code == 200
    panel = client.get("/api/alerts/panel").get_json()["panel"]                  # what alerts.js asks for
    assert "Health Insurance" in panel and "Expires tomorrow" in panel
    assert "Unlock" not in panel                                                 # nothing left locked
    assert len(_open_alerts(client)) == 2

    alert_id = _alert_id(client, "Health Insurance")
    assert client.post(f"/api/alerts/{alert_id}/complete").status_code == 200
    assert [a["title"] for a in _completed(client)] == ["Health Insurance"]


def test_leaving_the_alerts_page_locks_the_documents_again(locked):
    client = locked["client"]
    doc_id = locked["insurance"]["document_id"]
    client.post(f"/shared/{doc_id}/unlock", json={"password": "1234"})
    assert len(_open_alerts(client)) == 2

    client.get("/dashboard")                       # any other page
    assert [a["title"] for a in _open_alerts(client)] == ["Electricity Bill"]

    client.post(f"/shared/{doc_id}/unlock", json={"password": "1234"})
    assert len(_open_alerts(client)) == 2
    assert client.get("/alerts").status_code == 200   # reloading the page itself locks it, like any page
    assert len(_open_alerts(client)) == 1
    client.post(f"/shared/{doc_id}/unlock", json={"password": "1234"})
    client.post("/api/alerts/nothing/complete")        # actions are not pages: nothing relocks
    client.get("/api/alerts/panel")
    assert len(_open_alerts(client)) == 2


def test_completed_events_of_a_private_document_wait_for_the_password_too(vault):
    client = vault["client"]
    client.post(f"/api/alerts/{_alert_id(client, 'Health Insurance')}/complete")
    doc_id = vault["insurance"]["document_id"]
    helpers.lock_document(vault["user"], doc_id, "1234")

    html = client.get("/alerts").get_data(as_text=True)
    assert "Health_Insurance.pdf" in html and "1 completed" in html and "Health Insurance" not in html
    client.post(f"/shared/{doc_id}/unlock", json={"password": "1234"})
    assert "Health Insurance" in _done_tab(client.get("/api/alerts/panel").get_json()["panel"])


def test_a_private_document_with_nothing_to_show_is_not_listed(vault):
    helpers.lock_document(vault["user"], vault["bill"]["document_id"], "1234")
    other = helpers.add_document(vault["user"], "Passport.pdf", "Passport Number: Z1", "Identity")
    helpers.lock_document(vault["user"], other["document_id"], "1234")
    html = vault["client"].get("/alerts").get_data(as_text=True)
    assert "Electricity_Bill.pdf" in html and "Passport.pdf" not in html


def test_a_newer_private_upload_replaces_the_older_one(vault):
    """The renewal supersedes the old file even though it is locked: the old
    expiry must not linger in the open alerts."""
    renewal = helpers.add_document(vault["user"], "Health_Insurance.pdf",
                                   f"Policy Number: HI-1\nExpiry Date: {_on(300)}", "Insurance")
    helpers.lock_document(vault["user"], renewal["document_id"], "1234")
    client = vault["client"]
    assert [a["title"] for a in _open_alerts(client)] == ["Electricity Bill"]
    (row,) = alert_service.get_locked_documents(vault["user"])
    assert row["document_id"] == renewal["document_id"] and row["open"] == 1


def test_the_unlock_box_is_rate_limited(locked):
    client = locked["client"]
    doc_id = locked["insurance"]["document_id"]
    for _ in range(5):
        assert client.post(f"/shared/{doc_id}/unlock", json={"password": "9999"}).status_code == 401
    assert client.post(f"/shared/{doc_id}/unlock", json={"password": "1234"}).status_code == 429


# --------------------------------------------------------------------------- #
# Deleting a Private document asks for its password
# --------------------------------------------------------------------------- #

def _exists(user: str, doc: dict) -> bool:
    return document_manager.get_document(user, doc["document_id"]) is not None


def test_a_public_document_is_deleted_without_a_password(vault):
    resp = vault["client"].delete(f"/documents/{vault['bill']['document_id']}")
    assert resp.status_code == 200 and not _exists(vault["user"], vault["bill"])


def test_a_private_document_needs_its_password_to_be_deleted(locked):
    client, user, doc = locked["client"], locked["user"], locked["insurance"]
    url = f"/documents/{doc['document_id']}"

    for body in (None, {}, {"password": ""}, {"password": "12"}, {"password": "abcd"}):
        resp = client.delete(url, json=body) if body is not None else client.delete(url)
        assert resp.status_code == 400 and resp.get_json()["success"] is False
        assert "4-digit" in resp.get_json()["error"]
    wrong = client.delete(url, json={"password": "0000"})
    assert wrong.status_code == 400 and "Incorrect password" in wrong.get_json()["error"]
    assert _exists(user, doc)                                  # nothing was deleted

    done = client.delete(url, json={"password": "1234"})
    assert done.status_code == 200 and done.get_json()["success"]
    assert not _exists(user, doc)
    assert client.delete(url, json={"password": "1234"}).status_code == 404


def test_an_unlocked_private_document_still_needs_its_password_to_be_deleted(locked):
    client, user, doc = locked["client"], locked["user"], locked["insurance"]
    client.post(f"/shared/{doc['document_id']}/unlock", json={"password": "1234"})
    assert client.delete(f"/documents/{doc['document_id']}").status_code == 400
    assert _exists(user, doc)


def test_guessing_the_password_by_deleting_is_locked_out(locked):
    client, user, doc = locked["client"], locked["user"], locked["insurance"]
    url = f"/documents/{doc['document_id']}"
    for _ in range(5):
        assert client.delete(url, json={"password": "0000"}).status_code == 400
    refused = client.delete(url, json={"password": "1234"})                    # even the right one now
    assert refused.status_code == 429 and "Too many incorrect attempts" in refused.get_json()["error"]
    assert _exists(user, doc)


def test_nobody_deletes_someone_elses_document(locked):
    client, doc = locked["client"], locked["insurance"]
    client.get("/logout")
    helpers.register(client, "intruder")
    resp = client.delete(f"/documents/{doc['document_id']}", json={"password": "1234"})
    assert resp.status_code == 404
    assert _exists(locked["user"], doc)


def test_the_delete_panel_is_on_the_documents_page(locked):
    html = locked["client"].get("/documents").get_data(as_text=True)
    assert 'data-hint-delete="' in html and "lp-ico-trash" in html and "delete-btn" in html


# --------------------------------------------------------------------------- #
# The completed-events store
# --------------------------------------------------------------------------- #

def test_the_store_remembers_the_first_time_and_forgets_on_unmark(vault_dir):
    user = vault_dir
    alert = {"id": "a1", "document_id": "d1", "title": "T"}
    completion_store.mark(user, alert)
    first = completion_store.entries(user)[0]["completed_at"]
    completion_store.mark(user, alert)                        # marking twice changes nothing
    assert [e["id"] for e in completion_store.entries(user)] == ["a1"]
    assert completion_store.entries(user)[0]["completed_at"] == first
    assert completion_store.completed_ids(user) == {"a1"}
    assert completion_store.unmark(user, "a1")["alert"] == alert
    assert completion_store.unmark(user, "a1") is None
    assert completion_store.completed_ids(user) == set()


def test_the_store_drops_entries_of_documents_that_are_gone(vault_dir):
    user = vault_dir
    completion_store.mark(user, {"id": "a1", "document_id": "kept"})
    completion_store.mark(user, {"id": "a2", "document_id": "deleted"})
    completion_store.mark(user, {"id": "a3", "document_id": "kept"}, keep_documents={"kept"})
    assert completion_store.completed_ids(user) == {"a1", "a3"}


def test_a_damaged_store_file_is_treated_as_empty(vault_dir):
    from utils import file_utils
    import os
    user = vault_dir
    path = file_utils.user_completed_alerts_path(user)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("{ not json")
    assert completion_store.completed_ids(user) == set()
    completion_store.mark(user, {"id": "a1", "document_id": "d"})     # and it recovers
    assert completion_store.completed_ids(user) == {"a1"}


def test_the_users_files_never_mix(vault_dir):
    completion_store.mark("alice", {"id": "a1", "document_id": "d"})
    assert completion_store.completed_ids("bob") == set()
