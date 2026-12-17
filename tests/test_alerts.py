"""
Document Alerts & Action Tracking (alerts/).

  * date parsing, messages, severity and the display windows — pure functions,
    with "today" fixed at 2026-10-01 like the examples in the feature's brief;
  * what is, and above all what is NOT, an alert (the feature is strictly
    extractive: no date written -> no alert);
  * the service with a fake document store (no OCR, no embeddings): ordering,
    locked documents, a newer upload replacing an older one, duplicates, a broken
    document, one user never seeing another's alerts, the cache;
  * the routes and the real dashboard template, on a minimal Flask app;
  * the whole thing through the real app and a real vault.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest
from flask import Flask, render_template, session

import config
from alerts import action_detector, alert_formatter, alert_rules, alert_routes, alert_service, date_parser
from modules import document_manager, retrieval
from tests import helpers

TODAY = date(2026, 10, 1)
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _fresh_alert_cache():
    """alert_service caches per user; a test's fake vault must never see another's."""
    alert_service._cache.clear()
    yield
    alert_service._cache.clear()


def on(offset: int) -> str:
    """A date `offset` days from TODAY, written the way documents write it."""
    return (TODAY + timedelta(days=offset)).strftime("%d-%b-%Y")


def record(doc_id="d1", filename="doc.pdf", category="Other", uploaded="2026-09-01T10:00:00"):
    return {"document_id": doc_id, "filename": filename, "category": category, "uploaded_at": uploaded}


def alerts_in(text, filename="Doc.pdf", category="Other", today=TODAY, rec=None):
    pages = [{"page_number": 1, "clean_text": text}]
    return alert_service.alerts_for_document(rec or record(filename=filename, category=category),
                                             pages, today, "now")


def one(text, **kw):
    found = alerts_in(text, **kw)
    assert len(found) == 1, found
    return found[0]


# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text", [
    "01-Oct-2026", "01/10/2026", "01-10-2026", "01.10.2026", "October 1, 2026",
    "1 October 2026", "1st Oct, 2026", "2026-10-01", "०१-१०-२०२६", "Expiry: 01-Oct-2026 (Thursday)",
])
def test_every_documented_format_gives_the_same_normalised_date(text):
    assert date_parser.parse_date(text) == "2026-10-01"


@pytest.mark.parametrize("text", [
    "November 2027",              # no day: never guessed
    "09/02/27",                   # two-digit year: which century?
    "31-Feb-2026", "13-13-2026",  # not real dates
    "12/25/2026",                 # day-first: month 25 does not exist, not re-read as Dec 25
    "MSI/MOT/2026/12/05", "REF 12-05-2026-001", "HIN-2026-3344",   # inside identifiers
    "Rs. 15,000", "valid for one year", "", "soon",
])
def test_nothing_is_guessed(text):
    assert date_parser.parse_date(text) is None


def test_month_first_order_is_configurable(monkeypatch):
    monkeypatch.setattr(alert_rules, "DATE_ORDER", "MDY")
    assert date_parser.parse_date("10/01/2026") == "2026-10-01"


def test_ranges():
    assert date_parser.date_range("10-Mar-2027 to 21-Mar-2027") == (date(2027, 3, 10), date(2027, 3, 21))
    assert date_parser.date_range("10-Feb-2026 - 09-Feb-2027") == (date(2026, 2, 10), date(2027, 2, 9))
    assert date_parser.date_range("09-Feb-2027 (renewed 10-Feb-2027)") is None


# --------------------------------------------------------------------------- #
# Messages and severity (the brief's examples, today = 2026-10-01)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("label,offset,message,severity,days", [
    ("Expiry Date", 1, "Expires tomorrow", "critical", 1),
    ("Expiry Date", 0, "Expires today", "critical", 0),
    ("Expiry Date", 5, "Expires in 5 days", "warning", 5),
    ("Expiry Date", 30, "Expires in 30 days", "upcoming", 30),
    ("Expiry Date", 31, "Expires in 31 days", "normal", 31),
    ("Expiry Date", -1, "Expired 1 day ago", "critical", -1),
    ("Expiry Date", -2, "Expired 2 days ago", "critical", -2),
    ("Expiry Date", -10, "Expired 10 days ago", "critical", -10),
    ("Due Date", 1, "Payment due tomorrow", "critical", 1),
    ("Due Date", 0, "Payment due today", "critical", 0),
    ("Due Date", 9, "Payment due in 9 days", "upcoming", 9),
    ("Due Date", -3, "Payment overdue by 3 days", "critical", -3),
    ("Renewal Date", 12, "Renews in 12 days", "upcoming", 12),
    ("Renewal Date", 1, "Renews tomorrow", "critical", 1),
    ("Renewal Date", -4, "Renewal was 4 days ago", "critical", -4),
    ("Deadline", 0, "Deadline is today", "critical", 0),
    ("Deadline", 1, "Deadline is tomorrow", "critical", 1),
    ("Deadline", 3, "Deadline in 3 days", "warning", 3),
    ("Deadline", -2, "Deadline passed 2 days ago", "critical", -2),
    ("Warranty Expiry", 14, "Expires in 14 days", "upcoming", 14),
    ("Appointment Date", 1, "Appointment tomorrow", "critical", 1),
    ("Next Service", 7, "Service due in 7 days", "warning", 7),
    ("Valid Upto", 2, "Expires in 2 days", "warning", 2),
])
def test_message_severity_and_days(label, offset, message, severity, days):
    alert = one(f"{label}: {on(offset)}")
    assert (alert.message, alert.severity, alert.days_remaining) == (message, severity, days)
    assert alert.date == (TODAY + timedelta(days=offset)).isoformat()


def test_a_message_never_shows_a_negative_number():
    for offset in range(-30, 2):
        for label in ("Expiry Date", "Due Date", "Renewal Date", "Deadline"):
            assert "-" not in one(f"{label}: {on(offset)}").message


@pytest.mark.parametrize("days,severity", [
    (-50, "critical"), (-1, "critical"), (0, "critical"), (1, "critical"),
    (2, "warning"), (7, "warning"), (8, "upcoming"), (30, "upcoming"), (31, "normal"), (300, "normal"),
])
def test_severity_bands(days, severity):
    assert alert_rules.severity_for(days) == severity


def test_acceptance_examples():
    health = one(f"Policy Number: HI-1\nExpiry Date: {on(1)}", filename="Health Insurance.pdf", category="Insurance")
    assert (health.title, health.message, health.date_display) == ("Health Insurance", "Expires tomorrow", on(1))
    bill = one(f"Consumer No: 170204589\nDue Date: {on(1)}", filename="Electricity_Bill.pdf")
    assert (bill.title, bill.message) == ("Electricity Bill", "Payment due tomorrow")
    laptop = one(f"Product: Laptop\nWarranty Expiry: {on(14)}", filename="Laptop_Warranty.pdf", category="Warranty")
    assert (laptop.title, laptop.message, laptop.action_type) == ("Laptop Warranty", "Expires in 14 days", "warranty_expiry")
    old = one(f"Expiry Date: {on(-6)}", filename="Old_Insurance.pdf", category="Insurance")
    assert (old.title, old.message, old.date_display) == ("Old Insurance", "Expired 6 days ago", on(-6))
    assert alerts_in("Premium: Rs. 15,000\nPolicy valid for one year\nHolder: Om Bhutkar") == []


def test_display_names():
    assert alert_formatter.display_name("Electricity_Bill.pdf") == "Electricity Bill"
    assert alert_formatter.display_name("car_insurance.pdf") == "Car Insurance"
    assert alert_formatter.display_name("Health Insurance.pdf") == "Health Insurance"
    assert alert_formatter.display_name("Bike-Policy-2026.pdf") == "Bike Policy 2026"


# --------------------------------------------------------------------------- #
# What is NOT an alert
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text", [
    "Insurance Premium: Rs. 15,000",                    # an amount, no due date
    "Amount Due: Rs. 2,310",                            # "due" but no date written
    "Policy valid for one year",                        # no expiry date; none is calculated
    f"Document Created: {on(-200)}",                    # not an action
    f"Date of Birth: {on(-9000)}",
    f"Issue Date: {on(-30)}",
    f"Policy Start Date: {on(-30)}",
    f"Statement Date: {on(-2)}",
    "Expiry Date: 31-Feb-2026",                         # invalid
    "Expiry Date: soon",                                # not a date
    "Due Date:",                                        # missing
    f"Policy Period: {on(-30)}",                        # one date of a period is its start
    "Registration Number: MH 12 QR 4488",
    "Reference: MSI/MOT/2026/12/05",                    # a date-looking identifier
])
def test_no_date_no_alert(text):
    assert alerts_in(text) == []


def test_unknown_labels_and_document_types_are_skipped():
    assert alerts_in(f"Favourite Colour: {on(3)}\nSomething Else: {on(4)}", category="Invented Type") == []


def test_missing_text_is_fine():
    assert action_detector.detect_document([], "Other") == []
    assert action_detector.detect_document([{"page_number": 1}], "Other") == []
    assert alert_service.alerts_for_document(record(), [], TODAY, "now") == []


def test_a_sentence_only_counts_when_the_keyword_is_next_to_the_date():
    text = ("This offer is valid until " + on(4) + " for all members.\n"
            "The amount due as per the statement dated " + on(-30) + " is Rs 500.")
    (alert,) = alerts_in(text)
    assert (alert.action_type, alert.message) == ("expiry", "Expires in 4 days")


def test_a_note_field_with_a_deadline_in_its_value():
    (alert,) = alerts_in(f"Note: payment due on {on(2)}")
    assert (alert.action_type, alert.message) == ("payment_due", "Payment due in 2 days")


def test_a_due_date_that_is_not_a_payment_says_due():
    medical = alerts_in(f"Dose due: {on(3)}", category="Medical")
    assert [(a.action_type, a.message) for a in medical] == [("due", "Due in 3 days")]


# --------------------------------------------------------------------------- #
# Several dates in one document, events and schedules
# --------------------------------------------------------------------------- #

def test_multiple_actionable_dates_in_one_document():
    text = (f"Policy Start Date: {on(-200)}\nPolicy Expiry Date: {on(131)}\n"
            f"PUC Expiry Date: {on(50)}\nService Date: {on(65)}\nDocument Created: {on(-300)}")
    found = alerts_in(text, filename="Vehicle_Insurance.pdf", category="Insurance")
    got = {(a.action_type, a.subject, a.days_remaining) for a in found}
    assert got == {("expiry", "", 131), ("expiry", "PUC", 50), ("service_due", "", 65)}


def test_a_period_written_as_a_range_expires_at_its_end():
    alert = one(f"Policy Period: {on(-200)} to {on(165)}", category="Insurance")
    assert (alert.action_type, alert.days_remaining) == ("expiry", 165)


SCHEDULE = ("Date | Time | Match | Ground\n"
            "{d1} — Time: 09:00 AM; Match: Pune Panthers vs Alandi Lions; Ground: Ground 1\n"
            "{d2} — Time: 02:00 PM; Match: Wai Warriors vs Satara Strikers; Ground: Ground 2\n"
            "{d3} — Time: 02:00 PM; Match: Far Away vs Later; Ground: Ground 2\n"
            "{d4} — Time: 02:00 PM; Match: Already Played; Ground: Ground 1")


def test_an_event_tomorrow_is_critical_and_keeps_its_time():
    text = SCHEDULE.format(d1=on(1), d2=on(20), d3=on(90), d4=on(-3))
    found = alerts_in(text, filename="Cricket_Schedule.pdf")
    # tomorrow and in 20 days; not 90 days away (events only within 30), not the past one
    assert [(a.message, a.severity, a.detail) for a in found] == [
        ("Event tomorrow", "critical", "09:00 AM"), ("Event in 20 days", "upcoming", "02:00 PM")]
    assert found[0].subject == "Pune Panthers vs Alandi Lions" and found[0].action_type == "event"


def test_a_bank_statement_is_never_a_schedule():
    text = (f"Date | Description | Debit | Credit | Balance\n"
            f"{on(1)} — Description: Salary Credit; Debit: -; Credit: 62,000; Balance: 1,10,200\n"
            f"{on(2)} — Description: Electricity Bill; Debit: 1,845; Credit: -; Balance: 1,08,355")
    assert alerts_in(text, category="Bank") == []


def test_a_milestone_that_spells_out_a_deadline_is_a_deadline():
    text = (f"Date | Milestone\n"
            f"{on(10)} — Milestone: Last date of registration and payment of the Rs. 5,000 fee\n"
            f"{on(4)} — Milestone: Technical meeting with team captains")
    found = {a.subject: (a.action_type, a.message) for a in alerts_in(text)}
    assert found == {
        "Last date of registration and payment of the Rs. 5,000 fee": ("deadline", "Deadline in 10 days"),
        "Technical meeting with team captains": ("event", "Event in 4 days")}


def test_hindi_labels():
    text = f"पॉलिसी संख्या: HIN-2026-3344\nसमाप्ति तिथि: {on(20)}\nअंतिम तारीख: {on(3)}\nदेय तारीख: {on(1)}"
    got = {(a.action_type, a.days_remaining) for a in alerts_in(text, filename="swasthya_bima.pdf")}
    assert got == {("expiry", 20), ("deadline", 3), ("payment_due", 1)}


def test_a_bill_in_hindi_is_not_a_due_date():
    assert alerts_in(f"विजेचे देयक दिनांक: {on(1)}") == []        # "देयक" = a bill, not "due"


# --------------------------------------------------------------------------- #
# What is shown
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("offset,shown", [
    (-90, True), (-91, False),            # an expired item stays 90 days
    (365, True), (366, False),            # nothing more than a year ahead
])
def test_display_window_for_expiry(offset, shown):
    assert bool(alerts_in(f"Expiry Date: {on(offset)}")) is shown


def test_a_past_appointment_is_not_shown_but_an_overdue_payment_is():
    assert alerts_in(f"Appointment Date: {on(-1)}") == []
    assert one(f"Due Date: {on(-1)}").message == "Payment overdue by 1 day"


def test_a_document_type_can_refine_an_action():
    assert one(f"Expiry Date: {on(5)}", category="Warranty").action_type == "warranty_expiry"
    assert one(f"Expiry Date: {on(5)}", category="Insurance").action_type == "expiry"


def test_a_qualifier_that_the_name_already_says_is_dropped():
    # "Insurance" is in the label ("Insurance Expiry") AND in the document's name: say it once.
    assert one(f"Insurance Expiry: {on(2)}", filename="Health_Insurance.pdf").subject == ""
    assert one(f"Insurance Expiry: {on(2)}", filename="Policy.pdf").subject == "Insurance"
    assert one(f"PUC Expiry Date: {on(2)}", filename="Vehicle_Insurance.pdf").subject == "PUC"


# --------------------------------------------------------------------------- #
# Identity: one alert per document + action + date + subject
# --------------------------------------------------------------------------- #

def test_the_same_document_processed_twice_gives_identical_alerts():
    first = alerts_in(f"Expiry Date: {on(5)}")
    second = alerts_in(f"Expiry Date: {on(5)}")
    assert [a.id for a in first] == [a.id for a in second] and len(first) == 1


def test_the_same_field_on_every_page_is_one_alert():
    pages = [{"page_number": n, "clean_text": f"Policy Expiry Date: {on(5)}"} for n in (1, 2, 3)]
    assert len(alert_service.alerts_for_document(record(), pages, TODAY, "now")) == 1


def test_a_new_date_is_a_new_alert_and_ids_are_per_document():
    assert one(f"Expiry Date: {on(5)}").id != one(f"Expiry Date: {on(6)}").id
    other = one(f"Expiry Date: {on(5)}", rec=record(doc_id="other"))
    assert other.id != one(f"Expiry Date: {on(5)}").id


def test_two_matches_on_the_same_day_are_two_alerts():
    text = SCHEDULE.format(d1=on(1), d2=on(1), d3=on(90), d4=on(90))
    assert len(alerts_in(text)) == 2


# --------------------------------------------------------------------------- #
# The service, with a fake document store
# --------------------------------------------------------------------------- #

@pytest.fixture()
def store(monkeypatch):
    """A fake vault: STORE.docs[user] -> records, STORE.pages[doc_id] -> pages."""
    class Store:
        docs: dict = {}
        pages: dict = {}
        locked: dict = {}
        broken: set = set()

    s = Store()
    s.docs, s.pages, s.locked, s.broken = {}, {}, {}, set()

    def add(user, doc_id, filename, text, category="Other", uploaded="2026-09-01T10:00:00"):
        s.docs.setdefault(user, []).append(record(doc_id, filename, category, uploaded))
        s.pages[doc_id] = [{"page_number": 1, "clean_text": text}]

    def get_text(user_id, document_id):
        if document_id in s.broken:
            raise OSError("unreadable")
        return s.pages.get(document_id)

    s.add = add
    monkeypatch.setattr(document_manager, "list_documents", lambda user_id, category=None: list(s.docs.get(user_id, [])))
    monkeypatch.setattr(document_manager, "get_document_text", get_text)
    monkeypatch.setattr(retrieval, "locked_document_ids", lambda user_id: set(s.locked.get(user_id, set())))
    return s


def test_alerts_are_sorted_critical_first_then_by_date(store):
    store.add("u", "a", "A.pdf", f"Expiry Date: {on(40)}")
    store.add("u", "b", "B.pdf", f"Expiry Date: {on(3)}")
    store.add("u", "c", "C.pdf", f"Expiry Date: {on(1)}")
    store.add("u", "d", "D.pdf", f"Expiry Date: {on(2)}")
    store.add("u", "e", "E.pdf", f"Expiry Date: {on(12)}")
    store.add("u", "f", "F.pdf", f"Due Date: {on(1)}")
    got = [(a.title, a.severity) for a in alert_service.get_alerts("u", TODAY)]
    assert got == [("C", "critical"), ("F", "critical"), ("D", "warning"), ("B", "warning"),
                   ("E", "upcoming"), ("A", "normal")]


def test_a_locked_document_contributes_nothing(store):
    store.add("u", "open", "Open.pdf", f"Expiry Date: {on(1)}")
    store.add("u", "secret", "Secret.pdf", f"Expiry Date: {on(1)}")
    store.locked["u"] = {"secret"}
    assert [a.title for a in alert_service.get_alerts("u", TODAY)] == ["Open"]


def test_a_newer_upload_of_the_same_file_replaces_the_old_alert(store):
    store.add("u", "old", "Health Insurance.pdf", f"Expiry Date: {on(1)}", uploaded="2025-10-01T09:00:00")
    assert [a.message for a in alert_service.get_alerts("u", TODAY)] == ["Expires tomorrow"]
    store.add("u", "new", "Health Insurance.pdf", f"Expiry Date: {on(366 - 1)}", uploaded="2026-09-30T09:00:00")
    got = alert_service.get_alerts("u", TODAY)
    assert [(a.document_id, a.days_remaining) for a in got] == [("new", 365)]


def test_copies_of_a_file_name_count_as_the_same_file(store):
    store.add("u", "1", "health_insurance.pdf", f"Expiry Date: {on(1)}", uploaded="2026-01-01T00:00:00")
    store.add("u", "2", "Health Insurance (1).pdf", f"Expiry Date: {on(100)}", uploaded="2026-06-01T00:00:00")
    assert [a.document_id for a in alert_service.get_alerts("u", TODAY)] == ["2"]


def test_different_files_both_alert(store):
    store.add("u", "1", "Health Insurance.pdf", f"Expiry Date: {on(1)}")
    store.add("u", "2", "Car Insurance.pdf", f"Expiry Date: {on(1)}")
    assert len(alert_service.get_alerts("u", TODAY)) == 2


def test_one_broken_document_does_not_stop_the_others(store, caplog):
    store.add("u", "bad", "Bad.pdf", f"Expiry Date: {on(1)}")
    store.add("u", "good", "Good.pdf", f"Expiry Date: {on(2)}")
    store.broken.add("bad")
    assert [a.title for a in alert_service.get_alerts("u", TODAY)] == ["Good"]
    assert "Could not read alerts" in caplog.text


def test_a_document_with_no_stored_text_is_fine(store):
    store.docs["u"] = [record("empty", "Empty.pdf")]
    assert alert_service.get_alerts("u", TODAY) == []


def test_text_stored_before_cleaning_existed_is_cleaned_on_the_fly(store):
    store.docs["u"] = [record("raw", "Raw.pdf")]
    store.pages["raw"] = [{"page_number": 1, "text": f"Expiry Date            {on(1)}"}]
    assert [a.message for a in alert_service.get_alerts("u", TODAY)] == ["Expires tomorrow"]


def test_users_never_see_each_others_alerts(store):
    store.add("alice", "a1", "Alice.pdf", f"Expiry Date: {on(1)}")
    store.add("bob", "b1", "Bob.pdf", f"Expiry Date: {on(2)}")
    assert [a.title for a in alert_service.get_alerts("alice", TODAY)] == ["Alice"]
    assert [a.title for a in alert_service.get_alerts("bob", TODAY)] == ["Bob"]
    assert alert_service.get_alerts("carol", TODAY) == []
    alice = alert_service.get_alerts("alice", TODAY)[0]
    assert alert_service.get_alert("bob", alice.id, TODAY) is None


def test_get_alert_finds_one_by_id(store):
    store.add("u", "a", "A.pdf", f"Expiry Date: {on(1)}")
    alert = alert_service.get_alerts("u", TODAY)[0]
    assert alert_service.get_alert("u", alert.id, TODAY) == alert
    assert alert_service.get_alert("u", "nope", TODAY) is None


def test_summary_counts(store):
    store.add("u", "a", "A.pdf", f"Expiry Date: {on(1)}")
    store.add("u", "b", "B.pdf", f"Expiry Date: {on(5)}")
    store.add("u", "c", "C.pdf", f"Expiry Date: {on(20)}")
    store.add("u", "d", "D.pdf", f"Expiry Date: {on(200)}")
    summary = alert_service.summarize(alert_service.get_alerts("u", TODAY))
    assert summary == {"count": 4, "critical": 1, "warning": 1, "upcoming": 1, "normal": 1,
                       "attention": 2, "highest": "critical"}
    assert alert_service.summarize([]) == {"count": 0, "critical": 0, "warning": 0, "upcoming": 0,
                                           "normal": 0, "attention": 0, "highest": None}


def test_alert_serialises_for_the_api(store):
    store.add("u", "a", "Health Insurance.pdf", f"Policy Expiry Date: {on(1)}", category="Insurance")
    data = alert_service.get_alerts("u", TODAY)[0].to_dict()
    assert data["document_name"] == "Health Insurance.pdf" and data["document_type"] == "Insurance"
    assert data["action_type"] == "expiry" and data["action_label"] == "Expiry"
    assert data["days_remaining"] == 1 and data["severity"] == "critical"
    assert data["message"] == "Expires tomorrow" and data["date"] == "2026-10-02"
    assert data["source_field"] == "Policy Expiry Date" and data["created_at"] == "2026-09-01T10:00:00"
    for key in ("id", "document_id", "title", "date_display", "subject", "detail", "page", "updated_at"):
        assert key in data


def test_the_cache_follows_the_documents_and_the_clock(store, monkeypatch):
    tomorrow = (date.today() + timedelta(days=1)).strftime("%d-%b-%Y")
    store.add("cached", "a", "A.pdf", f"Expiry Date: {tomorrow}")
    signature = ["v1"]
    monkeypatch.setattr(alert_service, "_signature", lambda user_id, today: (signature[0], today))
    alert_service._cache.clear()

    assert [a.title for a in alert_service.get_alerts("cached")] == ["A"]
    store.add("cached", "b", "B.pdf", f"Expiry Date: {tomorrow}")
    assert len(alert_service.get_alerts("cached")) == 1            # nothing changed: served from the cache
    signature[0] = "v2"                                            # the index file was rewritten
    assert len(alert_service.get_alerts("cached")) == 2
    alert_service._cache.clear()


# --------------------------------------------------------------------------- #
# Routes (a minimal Flask app: just the blueprint and a fake session)
# --------------------------------------------------------------------------- #

@pytest.fixture()
def mini_app(store):
    app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
    app.secret_key = "test"
    app.register_blueprint(alert_routes.bp)

    @app.route("/as/<user_id>")
    def login_as(user_id):
        session["user_id"], session["username"] = user_id, user_id
        return "ok"

    for name in ("dashboard", "documents", "chat_page", "ocr_tool", "logout", "login"):
        app.add_url_rule(f"/{name}", name, lambda: "x")
    app.add_url_rule("/documents/<document_id>", "document_view", lambda document_id: "x")
    return app


def _fill(store):
    today = date.today()
    fmt = lambda n: (today + timedelta(days=n)).strftime("%d-%b-%Y")   # noqa: E731
    store.add("alice", "h", "Health Insurance.pdf", f"Expiry Date: {fmt(1)}", "Insurance")
    store.add("alice", "e", "Electricity_Bill.pdf", f"Due Date: {fmt(5)}")
    store.add("alice", "w", "Laptop_Warranty.pdf", f"Warranty Expiry: {fmt(20)}", "Warranty")
    store.add("bob", "b", "Bob.pdf", f"Expiry Date: {fmt(2)}")


def test_the_api_needs_a_login(mini_app):
    client = mini_app.test_client()
    for url in ("/api/alerts", "/api/alerts/count", "/api/alerts/abc"):
        response = client.get(url)
        assert response.status_code == 401 and response.get_json()["success"] is False


def test_list_alerts(mini_app, store):
    _fill(store)
    alert_service._cache.clear()
    client = mini_app.test_client()
    client.get("/as/alice")
    data = client.get("/api/alerts").get_json()
    assert data["success"] and data["count"] == 3
    assert [a["message"] for a in data["alerts"]] == ["Expires tomorrow", "Payment due in 5 days", "Expires in 20 days"]
    assert data["summary"]["attention"] == 2
    assert [a["title"] for a in client.get("/api/alerts?severity=critical").get_json()["alerts"]] == ["Health Insurance"]
    assert len(client.get("/api/alerts?limit=2").get_json()["alerts"]) == 2
    assert client.get("/api/alerts?severity=nonsense").get_json()["count"] == 3


def test_count_and_detail(mini_app, store):
    _fill(store)
    alert_service._cache.clear()
    client = mini_app.test_client()
    client.get("/as/alice")
    count = client.get("/api/alerts/count").get_json()
    assert (count["count"], count["critical"], count["warning"], count["attention"]) == (3, 1, 1, 2)
    first = client.get("/api/alerts").get_json()["alerts"][0]
    detail = client.get(f"/api/alerts/{first['id']}").get_json()
    assert detail["success"] and detail["alert"]["document_id"] == "h"
    assert client.get("/api/alerts/does-not-exist").status_code == 404


def test_one_user_cannot_read_another_users_alerts_by_id(mini_app, store):
    _fill(store)
    alert_service._cache.clear()
    alice = mini_app.test_client()
    alice.get("/as/alice")
    alice_id = alice.get("/api/alerts").get_json()["alerts"][0]["id"]
    bob = mini_app.test_client()
    bob.get("/as/bob")
    assert bob.get(f"/api/alerts/{alice_id}").status_code == 404
    assert [a["title"] for a in bob.get("/api/alerts").get_json()["alerts"]] == ["Bob"]


def test_a_failure_in_alerts_does_not_break_the_page(mini_app, monkeypatch):
    monkeypatch.setattr(alert_service, "get_alerts", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert alert_routes.safe_alerts("alice") == []
    with mini_app.test_request_context():
        session["user_id"] = "alice"
        context: dict = {}
        mini_app.update_template_context(context)       # runs the context processors, in place
        assert context["alert_summary"]["count"] == 0


def test_signed_out_templates_get_no_summary(mini_app):
    with mini_app.test_request_context():
        context: dict = {}
        mini_app.update_template_context(context)
        assert "alert_summary" not in context


# --------------------------------------------------------------------------- #
# The real dashboard template and nav bell
# --------------------------------------------------------------------------- #

def _render_dashboard(mini_app, store, user="alice"):
    alert_service._cache.clear()
    with mini_app.test_request_context():
        session["user_id"] = user
        return render_template(
            "dashboard.html", username=user, active="dashboard", categories=["Insurance"],
            builtin_categories={"Insurance"}, category_counts={"Insurance": 1}, total_documents=1,
            private_documents=0, max_upload_mb=25, upload_formats=config.UPLOAD_FORMATS,
            legacy_formats=config.LEGACY_FORMAT_HINTS, alerts=alert_routes.safe_alerts(user))


def _hero_button(html: str) -> str:
    return html.split('id="heroAlerts"')[1].split("</a>")[0]


def test_dashboard_shows_only_the_alerts_button_not_the_list(mini_app, store):
    _fill(store)
    html = _render_dashboard(mini_app, store)
    button = _hero_button(html)
    assert 'href="/alerts"' in html.split('id="heroAlerts"')[0].rsplit("<a", 1)[1]      # it opens the Alerts page
    assert 'data-critical="1"' in button and 'data-first="Health Insurance: Expires tomorrow"' in button
    assert ">3</span>" in button and 'data-severity="critical"' in button                # three open, the worst critical
    # ...and that is all of it: no card, no rows, no messages, no document links.
    for leftover in ("alertsCard", "alert-list", "alertMore", "Payment due in 5 days", "Expires in 20 days",
                     "Electricity", "Laptop", 'href="/documents/h"', "Bob.pdf"):
        assert leftover not in html, leftover


def test_dashboard_button_without_alerts_has_no_count(mini_app, store):
    html = _render_dashboard(mini_app, store, user="nobody")
    button = _hero_button(html)
    assert "hero-alerts-n" not in button and 'data-critical="0"' in button and "data-first" not in button


def test_a_long_list_still_makes_only_a_button(mini_app, store):
    for n in range(8):
        store.add("alice", f"d{n}", f"Doc{n}.pdf", f"Expiry Date: {(date.today() + timedelta(days=n + 1)).strftime('%d-%b-%Y')}")
    html = _render_dashboard(mini_app, store)
    assert ">8</span>" in _hero_button(html) and "Doc3" not in html and "Show all" not in html


def test_the_alerts_page_escapes_file_names(mini_app, store):
    store.add("alice", "x", "<script>alert(1)</script>.pdf", f"Expiry Date: {(date.today() + timedelta(days=1)).strftime('%d-%b-%Y')}")
    alert_service._cache.clear()
    client = mini_app.test_client()
    client.get("/as/alice")
    html = client.get("/alerts").get_data(as_text=True).lower()      # display names are title-cased
    assert "<script>alert" not in html and "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_bell_shows_how_many_need_attention(mini_app, store):
    _fill(store)
    html = _render_dashboard(mini_app, store)
    assert 'id="navAlerts"' in html and 'class="nav-bell-badge" aria-hidden="true">2<' in html
    assert 'data-severity="critical"' in html.split('id="navAlerts"')[1][:200]


def test_bell_has_no_badge_when_nothing_needs_attention(mini_app, store):
    store.add("alice", "far", "Far.pdf", f"Expiry Date: {(date.today() + timedelta(days=200)).strftime('%d-%b-%Y')}")
    html = _render_dashboard(mini_app, store)
    assert 'id="navAlerts"' in html and "nav-bell-badge" not in html and "nothing needs attention" in html


def test_no_bell_when_signed_out(mini_app):
    with mini_app.test_request_context():
        html = render_template("_nav.html", username=None, active="ocr")
    assert "navAlerts" not in html


# --------------------------------------------------------------------------- #
# End to end: the real app, a real vault
# --------------------------------------------------------------------------- #

def _tomorrow():
    return (date.today() + timedelta(days=1)).strftime("%d-%b-%Y")


def test_a_documents_date_reaches_the_dashboard_the_api_and_the_bell(client):
    user = helpers.register(client, "alerty")
    helpers.add_document(user, "Health_Insurance.pdf", f"Policy Number: HI-1\nExpiry Date: {_tomorrow()}", "Insurance")

    data = client.get("/api/alerts").get_json()
    assert [(a["title"], a["message"], a["severity"]) for a in data["alerts"]] == [
        ("Health Insurance", "Expires tomorrow", "critical")]
    assert client.get("/api/alerts/count").get_json()["attention"] == 1

    page = client.get("/dashboard").get_data(as_text=True)
    assert 'data-first="Health Insurance: Expires tomorrow"' in page            # the dashboard only has the button
    assert "alertsCard" not in page and "Expires tomorrow</span>" not in page
    assert 'class="nav-bell-badge" aria-hidden="true">1<' in page
    listed = client.get("/alerts").get_data(as_text=True)                       # the list is on the Alerts page
    assert "Health Insurance" in listed and "Expires tomorrow" in listed
    assert 'nav-bell-badge' in client.get("/documents").get_data(as_text=True)   # on every page


def test_other_users_and_locked_documents_stay_out(client):
    alice = helpers.register(client, "alice_a")
    doc = helpers.add_document(alice, "Secret_Policy.pdf", f"Expiry Date: {_tomorrow()}", "Insurance")
    assert len(client.get("/api/alerts").get_json()["alerts"]) == 1

    helpers.lock_document(alice, doc["document_id"])
    assert client.get("/api/alerts").get_json()["alerts"] == []          # locked: not until unlocked
    assert "Secret Policy" not in client.get("/dashboard").get_data(as_text=True)

    helpers.register(client, "bob_b")
    assert client.get("/api/alerts").get_json()["alerts"] == []
    assert client.get("/api/alerts/count").get_json()["count"] == 0


def test_alerts_follow_a_deleted_document(client):
    user = helpers.register(client, "deleter")
    doc = helpers.add_document(user, "Gone.pdf", f"Expiry Date: {_tomorrow()}")
    assert len(client.get("/api/alerts").get_json()["alerts"]) == 1
    assert client.delete(f"/documents/{doc['document_id']}").status_code == 200
    assert client.get("/api/alerts").get_json()["alerts"] == []
