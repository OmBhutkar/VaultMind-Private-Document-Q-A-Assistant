"""
"Add to Calendar" (alerts/calendar_export.py) and "Snooze for N days" (alerts/
snooze_store.py) on the Alerts page: the .ics is a valid all-day event on the exact
extracted date; a snoozed alert is hidden until its day (never past its own date) and
then back; everything is per user, and a locked document's alerts cannot be touched.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone

import pytest

from alerts import alert_service, calendar_export, snooze_store
from modules import document_manager
from tests import helpers


def _on(days: int) -> str:
    return (date.today() + timedelta(days=days)).strftime("%d-%b-%Y")


def _open(client) -> list[dict]:
    return client.get("/api/alerts").get_json()["alerts"]


def _id(client, title: str) -> str:
    return next(a["id"] for a in _open(client) if a["title"] == title)


@pytest.fixture()
def vault(client):
    user = helpers.register(client, "calendar_user")
    helpers.add_document(user, "Health_Insurance.pdf", f"Policy Number: HI-1\nExpiry Date: {_on(60)}", "Insurance")
    helpers.add_document(user, "Electricity_Bill.pdf", f"Due Date: {_on(5)}", "Other")
    return {"client": client, "user": user}


# --------------------------------------------------------------------------- #
# Add to Calendar
# --------------------------------------------------------------------------- #

def _unfold(ics: str) -> list[str]:
    return ics.replace("\r\n ", "").split("\r\n")


def test_the_calendar_file_is_an_all_day_event_on_the_exact_date(vault):
    client = vault["client"]
    alert = next(a for a in _open(client) if a["title"] == "Health Insurance")
    response = client.get(f"/api/alerts/{alert['id']}/calendar.ics")
    assert response.status_code == 200
    assert response.headers["Content-Type"] == "text/calendar; charset=utf-8"
    assert response.headers["Content-Disposition"].startswith('attachment; filename="health-insurance-')
    ics = response.get_data(as_text=True)
    lines = _unfold(ics)

    day = date.fromisoformat(alert["date"])
    assert lines[:2] == ["BEGIN:VCALENDAR", "VERSION:2.0"]
    assert f"DTSTART;VALUE=DATE:{day:%Y%m%d}" in lines
    assert f"DTEND;VALUE=DATE:{day + timedelta(days=1):%Y%m%d}" in lines
    assert f"UID:{alert['id']}@document-ai.local" in lines
    assert any(line.startswith("SUMMARY:Insurance expiry: Health Insurance") for line in lines)
    description = next(line for line in lines if line.startswith("DESCRIPTION:"))
    assert alert["date_display"] in description and "Health_Insurance.pdf" in description
    assert "/documents/" not in ics and "Read from" not in ics      # no link, no field/page line
    assert ics.count("BEGIN:VALARM") == 2 and "TRIGGER:-P1D" in lines
    assert lines[-2:] == ["END:VCALENDAR", ""]                  # CRLF after the last line too
    assert "\n" not in ics.replace("\r\n", "")                    # CRLF line endings only


def test_exporting_twice_gives_the_same_event(vault):
    client = vault["client"]
    alert_id = _id(client, "Electricity Bill")
    first = _unfold(client.get(f"/api/alerts/{alert_id}/calendar.ics").get_data(as_text=True))
    second = _unfold(client.get(f"/api/alerts/{alert_id}/calendar.ics").get_data(as_text=True))
    uid = [line for line in first if line.startswith("UID:")]
    assert uid == [line for line in second if line.startswith("UID:")]  # re-import updates, never duplicates


def test_text_is_escaped_and_long_lines_folded_without_breaking_characters():
    alert = {"id": "abc", "title": "தமிழ் ஆவணம்; பாலிசி, காப்பீடு " * 3, "subject": "PUC", "action_label": "Expiry",
             "date": "2026-10-15", "date_display": "15-Oct-2026", "document_name": "x.pdf",
             "document_type": "Insurance", "source_field": "Valid till", "page": 2, "detail": "line1\nline2"}
    ics = calendar_export.build_ics(alert, now=datetime(2026, 10, 6, 9, 0, tzinfo=timezone.utc))
    for physical in ics.split("\r\n"):
        assert len(physical.encode("utf-8")) <= 75
    lines = _unfold(ics)
    summary = next(line for line in lines if line.startswith("SUMMARY:"))
    assert "\\;" in summary and "\\," in summary
    assert "line1\\nline2" in next(line for line in lines if line.startswith("DESCRIPTION:"))
    assert "DTSTAMP:20261006T090000Z" in lines
    assert "DTSTART;VALUE=DATE:20261015" in lines
    assert calendar_export.filename(alert).endswith("-expiry-2026-10-15.ics")


def test_the_alerts_page_offers_add_to_calendar_on_every_alert(vault):
    html = vault["client"].get("/alerts").get_data(as_text=True)
    assert html.count("Add to Calendar</span>") == 2
    assert html.count('class="al-snooze-days" value="7" min="1" max="365"') == 2   # a days box, 7 to start
    assert html.count("Snooze</span>") == 2
    assert html.count("Mark as read</span>") == 2


def _calendar_links(html: str) -> list[str]:
    links = re.findall(r'<a class="btn sm ghost al-cal-btn" href="([^"]+)"([^>]*)>', html)
    return [(href.replace("&amp;", "&"), rest) for href, rest in links]


def test_add_to_calendar_opens_google_calendar_with_the_event_filled_in(vault):
    client = vault["client"]
    alert = next(a for a in _open(client) if a["title"] == "Health Insurance")
    links = _calendar_links(client.get("/alerts").get_data(as_text=True))
    assert len(links) == 2
    for href, rest in links:
        assert href.startswith("https://calendar.google.com/calendar/render?action=TEMPLATE&")
        assert 'target="_blank"' in rest and "noopener" in rest and "download" not in rest  # opens, never downloads

    from urllib.parse import parse_qs, urlparse
    params = next(parse_qs(urlparse(href).query) for href, _ in links if "Health" in href)
    day = date.fromisoformat(alert["date"])
    assert params["dates"] == [f"{day:%Y%m%d}/{day + timedelta(days=1):%Y%m%d}"]   # all-day, exact date
    assert params["text"] == ["Insurance expiry: Health Insurance"]
    details = params["details"][0]
    assert details.startswith(f"Insurance expiry on {alert['date_display']}.")
    assert "Health_Insurance.pdf" in details
    assert "http" not in details and "Read from" not in details    # no link, no field/page line


def test_a_snoozed_alert_can_be_added_to_the_calendar_too(vault):
    client = vault["client"]
    alert_id = _id(client, "Health Insurance")
    panel = _snooze(client, alert_id, 7).get_json()["panel"]
    snoozed_tab = panel.split('id="alTabSnoozed"')[1].split("</section>")[0]
    assert "calendar.google.com/calendar/render?action=TEMPLATE" in snoozed_tab


def test_the_google_link_keeps_any_language_and_special_characters():
    from urllib.parse import parse_qs, urlparse
    alert = {"id": "abc", "title": "தமிழ் காப்பீடு & பாலிசி #1", "subject": "", "action_label": "Expiry",
             "date": "2026-10-15", "date_display": "15-Oct-2026", "document_name": "x.pdf",
             "document_type": "Insurance", "source_field": "Valid till", "page": 1, "detail": ""}
    params = parse_qs(urlparse(calendar_export.google_calendar_url(alert)).query)
    assert params["text"] == ["Insurance expiry: தமிழ் காப்பீடு & பாலிசி #1"]
    assert params["dates"] == ["20261015/20261016"]


# --------------------------------------------------------------------------- #
# Snooze
# --------------------------------------------------------------------------- #

def _snooze(client, alert_id, days):
    return client.post(f"/api/alerts/{alert_id}/snooze", json={"days": days})


def test_snoozing_hides_an_alert_from_the_list_and_the_bell(vault):
    client = vault["client"]
    alert_id = _id(client, "Health Insurance")
    before = client.get("/api/alerts/count").get_json()["count"]
    response = _snooze(client, alert_id, 7)
    assert response.status_code == 200
    body = response.get_json()
    assert body["snooze_until"] == (date.today() + timedelta(days=7)).isoformat()
    assert "Snoozed until" in body["panel"]
    assert alert_id not in [a["id"] for a in _open(client)]
    assert client.get("/api/alerts/count").get_json()["count"] == before - 1
    snoozed_tab = body["panel"].split('id="alTabSnoozed"')[1].split("</section>")[0]
    assert "Health Insurance" in snoozed_tab and "Show now" in snoozed_tab


def test_a_snooze_never_hides_an_alert_past_its_own_date(vault):
    client = vault["client"]
    bill = next(a for a in _open(client) if a["title"] == "Electricity Bill")   # due in 5 days
    body = _snooze(client, bill["id"], 30).get_json()
    assert body["snooze_until"] == bill["date"]


def test_the_alert_comes_back_when_the_snooze_ends(vault):
    user, today = vault["user"], date.today()
    alert_id = _id(vault["client"], "Health Insurance")
    _alert, until = alert_service.snooze(user, alert_id, 7, today=today)
    assert until == today + timedelta(days=7)
    ids = lambda day: {a.id for a in alert_service.get_alerts(user, today=day)}  # noqa: E731
    assert alert_id not in ids(today + timedelta(days=6))
    assert alert_id in ids(today + timedelta(days=7))


def test_show_now_ends_a_snooze(vault):
    client = vault["client"]
    alert_id = _id(client, "Health Insurance")
    _snooze(client, alert_id, 30)
    assert client.post(f"/api/alerts/{alert_id}/unsnooze").status_code == 200
    assert alert_id in [a["id"] for a in _open(client)]
    assert client.post(f"/api/alerts/{alert_id}/unsnooze").status_code == 404


def test_mark_as_read_still_works_beside_snooze(vault):
    client = vault["client"]
    snoozed, read = _id(client, "Health Insurance"), _id(client, "Electricity Bill")
    _snooze(client, snoozed, 7)
    assert client.post(f"/api/alerts/{read}/complete").status_code == 200
    assert _open(client) == []
    assert [c["id"] for c in client.get("/api/alerts/completed").get_json()["completed"]] == [read]


@pytest.mark.parametrize("days", [1, 14, 45, 365])
def test_any_number_of_days_from_1_to_365(vault, days):
    client = vault["client"]
    alert_id = _id(client, "Health Insurance")                   # expires in 60 days
    body = _snooze(client, alert_id, days).get_json()
    expected = date.today() + timedelta(days=min(days, 60))      # never past its own date
    assert body["snooze_until"] == expected.isoformat()


def test_seven_days_when_none_are_given(vault):
    client = vault["client"]
    alert_id = _id(client, "Health Insurance")
    body = client.post(f"/api/alerts/{alert_id}/snooze", json={}).get_json()
    assert body["snooze_until"] == (date.today() + timedelta(days=7)).isoformat()


@pytest.mark.parametrize("days", [0, -7, 366, 1000, "7", None, 1.5, True, [7]])
def test_anything_else_is_refused(vault, days):
    alert_id = _id(vault["client"], "Health Insurance")
    response = _snooze(vault["client"], alert_id, days)
    assert response.status_code == 400 and "1 to 365" in response.get_json()["error"]
    assert alert_id in [a["id"] for a in _open(vault["client"])]   # nothing was snoozed


def test_a_snoozed_alert_cannot_be_snoozed_or_marked_again(vault):
    client = vault["client"]
    alert_id = _id(client, "Health Insurance")
    _snooze(client, alert_id, 7)
    assert _snooze(client, alert_id, 30).status_code == 404
    assert client.post(f"/api/alerts/{alert_id}/complete").status_code == 404


# --------------------------------------------------------------------------- #
# Security: only the signed-in user's own alerts, never a locked document's
# --------------------------------------------------------------------------- #

def test_another_users_alerts_cannot_be_exported_or_snoozed(vault):
    client = vault["client"]
    alert_id = _id(client, "Health Insurance")
    client.get("/logout")
    helpers.register(client, "calendar_stranger")
    assert client.get(f"/api/alerts/{alert_id}/calendar.ics").status_code == 404
    assert _snooze(client, alert_id, 7).status_code == 404
    assert client.post(f"/api/alerts/{alert_id}/unsnooze").status_code == 404


def test_snoozes_are_per_user(vault):
    alert_id = _id(vault["client"], "Health Insurance")
    _snooze(vault["client"], alert_id, 7)
    assert snooze_store.active(vault["user"], date.today()) == {alert_id: date.today() + timedelta(days=7)}
    assert snooze_store.active("someone_else", date.today()) == {}


def test_a_locked_documents_alerts_cannot_be_exported_or_snoozed(client):
    user = helpers.register(client, "calendar_locker")
    record = helpers.add_document(user, "Health_Insurance.pdf", f"Expiry Date: {_on(60)}", "Insurance")
    alert_id = _id(client, "Health Insurance")
    document_manager.make_private(user, record["document_id"], "1234")
    assert client.get(f"/api/alerts/{alert_id}/calendar.ics").status_code == 404
    assert _snooze(client, alert_id, 7).status_code == 404


def test_a_snoozed_alert_of_a_document_that_locks_stays_hidden(client):
    user = helpers.register(client, "calendar_locker2")
    record = helpers.add_document(user, "Health_Insurance.pdf", f"Expiry Date: {_on(60)}", "Insurance")
    alert_id = _id(client, "Health Insurance")
    _snooze(client, alert_id, 7)
    document_manager.make_private(user, record["document_id"], "1234")
    assert alert_service.get_snoozed(user) == []                       # nothing of it shows
    assert client.post(f"/api/alerts/{alert_id}/unsnooze").status_code == 404


def test_the_new_routes_need_a_login(client):
    assert client.get("/api/alerts/abc/calendar.ics").status_code == 401
    assert client.post("/api/alerts/abc/snooze", json={"days": 7}).status_code == 401
    assert client.post("/api/alerts/abc/unsnooze").status_code == 401


# --------------------------------------------------------------------------- #
# what type of expiry it is
# --------------------------------------------------------------------------- #

from alerts import action_detector  # noqa: E402


@pytest.mark.parametrize("sentence, keyword, expected", [
    ("The extended warranty on this vehicle (Hyundai Shield Plus, Policy No. HSP-2024-88213) "
     "expires on 15-Oct-2026 - renew before this date.", "expires", "extended warranty"),
    ("Please note that your PUC certificate expires on 15-Oct-2026.", "expires", "PUC certificate"),
    ("As per the agreement, the rental lease expires on 31-Mar-2027.", "expires", "rental lease"),
    ("Your Health Insurance policy is valid till 09-Feb-2027.", "valid till", "Health Insurance policy"),
    ("Expires on 15-Oct-2026.", "Expires", ""),                                   # nothing before it
    ("The thing that we bought last year from the big shop near the station expires on 1-Jan-2027.",
     "expires", ""),                                                              # unclear: no guess
])
def test_the_type_comes_from_the_documents_own_sentence(sentence, keyword, expected):
    assert calendar_export._kind_from_sentence(sentence, keyword) == expected


@pytest.mark.parametrize("alert, expected", [
    ({"subject": "PUC", "action_label": "Expiry", "document_type": "Insurance"}, "PUC expiry"),
    ({"subject": "registration", "action_label": "Deadline"}, "Registration deadline"),
    ({"context": "The extended warranty on this vehicle expires on 15-Oct-2026.", "source_field": "expires",
      "action_label": "Expiry", "document_type": "Warranty"}, "Extended warranty expiry"),
    ({"action_label": "Expiry", "document_type": "Insurance"}, "Insurance expiry"),
    ({"action_label": "Expiry", "document_type": "Other"}, "Expiry"),
])
def test_the_calendar_says_what_type_it_is(alert, expected):
    assert calendar_export.kind(alert) == expected


def test_a_sentence_wrapped_over_lines_is_found_whole():
    page = "\n".join([
        "Advisor's Recommendations",
        "Front brake pads are at 70% life. The extended warranty on",
        "this vehicle (Hyundai Shield Plus, Policy No. HSP-2024-88213) expires on 15-Oct-2026 - renew before",
        "this date to keep coverage active without a gap.",
        "Customer Signature",
    ])
    found = action_detector.detect_page(page, "Warranty", 3)
    assert len(found) == 1
    assert found[0].context == ("The extended warranty on this vehicle (Hyundai Shield Plus, Policy No. "
                                "HSP-2024-88213) expires on 15-Oct-2026 - renew before this date to keep "
                                "coverage active without a gap.")


def test_the_sentence_never_changes_an_alerts_identity(vault):
    """Marked-as-read and snoozed alerts must stay attached after this change."""
    before = {a["id"] for a in _open(vault["client"])}
    from alerts.models import Candidate
    plain = Candidate("expiry", date(2026, 10, 15), "expires")
    with_context = Candidate("expiry", date(2026, 10, 15), "expires", context="The warranty expires on ...")
    from alerts import alert_formatter
    assert alert_formatter.alert_id("d", plain) == alert_formatter.alert_id("d", with_context)
    assert before  # the vault's alerts are still there
