"""
Actions from chat (chat_actions/): the chat understands a command in everyday words,
asks for whatever is missing, shows a confirmation card, and only then does it — through
the same functions as the app's own buttons. Anything done to a password-protected
document needs its PIN, under the usual wrong-PIN lockout.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from alerts import custom_reminders
from chat_actions import intent, when
from modules import document_manager
from recycle_bin import store as recycle_bin
from tests.helpers import add_document, register

IN_90 = date.today() + timedelta(days=90)
POLICY = f"CAR INSURANCE POLICY\nPolicy Number: MSI-2026-1\nExpiry Date: {IN_90:%d-%b-%Y}"
BILL = "ELECTRICITY BILL\nConsumer Number: 1100223344\nAmount Due: Rs. 2,340"


def _chat(client, text, scope=None):
    body = {"question": text}
    if scope:
        body["scope"] = scope
    data = client.post("/api/chat", json=body).get_json()
    assert data["success"], data
    return data


def _doc_chat(client, document_id, text):
    data = client.post(f"/api/shared/{document_id}/chat", json={"question": text}).get_json()
    assert data["success"], data
    return data


def _confirm(client, data, password=None):
    body = {"password": password} if password is not None else {}
    return client.post(f"/api/chat/actions/{data['action']['token']}/confirm", json=body)


@pytest.fixture()
def vault(client):
    user = register(client, "actions_user")
    car = add_document(user, "car_insurance.pdf", POLICY, category="Insurance")
    bill = add_document(user, "electricity_bill.pdf", BILL, category="Other")
    return {"client": client, "user": user, "car": car, "bill": bill}


def _record(vault, name):
    return document_manager.get_document(vault["user"], vault[name]["document_id"])


# --------------------------------------------------------------------------- #
# rename / move
# --------------------------------------------------------------------------- #

def test_rename_by_file_name_asks_then_does_it(vault):
    data = _chat(vault["client"], "rename car_insurance.pdf to Car Policy 2026")
    assert data["action"] and data["answer"].startswith("Rename “car_insurance.pdf” to “Car Policy 2026.pdf”?")
    assert _record(vault, "car")["filename"] == "car_insurance.pdf"      # nothing yet
    done = _confirm(vault["client"], data).get_json()
    assert done["success"] and "Car Policy 2026.pdf" in done["message"]
    assert _record(vault, "car")["filename"] == "Car Policy 2026.pdf"


@pytest.mark.parametrize("text", ["renmae it to Car Policy", "please rename this to Car Policy",
                                  "can you change the name of this to Car Policy", "call it Car Policy"])
def test_it_in_a_document_chat_is_that_document(vault, text):
    data = _doc_chat(vault["client"], vault["car"]["document_id"], text)
    assert data["action"], data["answer"]
    assert _confirm(vault["client"], data).get_json()["success"]
    assert _record(vault, "car")["filename"] == "Car Policy.pdf"


def test_it_in_the_main_chat_is_the_document_just_talked_about(vault, no_llm):
    _chat(vault["client"], "What is the consumer number in electricity_bill.pdf?")
    data = _chat(vault["client"], "move it to Bank")
    assert data["action"] and "electricity_bill.pdf" in data["answer"]
    _confirm(vault["client"], data)
    assert _record(vault, "bill")["category"] == "Bank"


@pytest.mark.parametrize("text, kind", [("delete it", "Recycle bin"), ("download it", "links"),
                                        ("view it", "links"), ("lock it", "Private")])
def test_commands_ending_in_it_reach_the_document(vault, text, kind):
    """Through the whole chat: "it" at the end is never mistaken for small talk."""
    data = _doc_chat(vault["client"], vault["bill"]["document_id"], text)
    if kind == "links":
        assert data["links"] and not data["action"], data["answer"]
    else:
        assert data["action"] and kind in data["answer"], data["answer"]


def test_it_after_an_action_is_that_document(vault):
    client = vault["client"]
    _confirm(client, _chat(client, "rename electricity_bill.pdf to Power Bill"))
    data = _chat(client, "download it")
    assert data["links"] and "Power Bill.pdf" in data["links"][0]["label"]


def test_a_greeting_around_a_command(vault):
    data = _doc_chat(vault["client"], vault["bill"]["document_id"], "hi, please move it to Bank, thanks")
    assert data["action"] and "to Bank?" in data["answer"]


def test_a_missing_name_is_asked_for(vault):
    client, doc = vault["client"], vault["car"]["document_id"]
    asked = _doc_chat(client, doc, "rename it")
    assert asked["answer"] == "What should I rename “car_insurance.pdf” to?" and not asked["action"]
    data = _doc_chat(client, doc, "Vehicle Policy")
    assert data["action"] and "Vehicle Policy.pdf" in data["answer"]


def test_move_to_a_new_category_creates_it(vault):
    data = _doc_chat(vault["client"], vault["car"]["document_id"], "move it to the Vehicles category")
    assert "Create it and move" in data["answer"]
    _confirm(vault["client"], data)
    assert _record(vault, "car")["category"] == "Vehicles"


def test_move_with_a_category_typo(vault):
    data = _doc_chat(vault["client"], vault["bill"]["document_id"], "put it in medcal")
    assert "to Medical?" in data["answer"]


def test_a_missing_category_offers_them_all(vault):
    data = _doc_chat(vault["client"], vault["bill"]["document_id"], "move it")
    assert "Bank" in data["clarify"] and "Insurance" in data["clarify"]


# --------------------------------------------------------------------------- #
# which document
# --------------------------------------------------------------------------- #

def test_two_matching_documents_ask_which(vault):
    add_document(vault["user"], "health_insurance.pdf", "HEALTH POLICY\nPolicy Number: H-1", category="Insurance")
    asked = _chat(vault["client"], "delete my insurance")
    assert asked["answer"].startswith("Which document should I delete?")
    assert set(asked["clarify"]) >= {"car_insurance.pdf", "health_insurance.pdf"}
    data = _chat(vault["client"], "health_insurance.pdf")
    assert data["action"] and "health_insurance.pdf" in data["answer"]


def test_a_kind_of_document_with_several_of_that_kind_asks_which(vault):
    """Only one of them has "insurance" in its name — but both are insurance documents."""
    from modules import rename
    add_document(vault["user"], "health_insurance.pdf", "HEALTH POLICY\nPolicy Number: H-1", category="Insurance")
    rename.rename_document(vault["user"], vault["car"]["document_id"], "Car Policy 2026")
    asked = _chat(vault["client"], "delete my insurance")
    assert set(asked["clarify"]) == {"Car Policy 2026.pdf", "health_insurance.pdf"} and not asked["action"]


def test_found_by_what_it_is(vault):
    add_document(vault["user"], "scan_0042.pdf", "REPUBLIC OF INDIA\nPASSPORT\nPassport No: Z1234567",
                 category="Identity")
    data = _chat(vault["client"], "rename my passport to Passport 2026")
    assert data["action"] and "scan_0042.pdf" in data["answer"]


def test_an_unknown_document_is_asked_about(vault):
    data = _chat(vault["client"], "delete my rent agreement")
    assert data["answer"].startswith("I couldn't find a document matching “rent agreement”")
    assert not data["action"]


def test_cancel_while_asked(vault):
    client, doc = vault["client"], vault["car"]["document_id"]
    _doc_chat(client, doc, "rename it")
    assert _doc_chat(client, doc, "never mind")["answer"].startswith("Okay, cancelled.")


def test_a_question_is_still_a_question(vault, no_llm):
    for text in ("what is the policy number", "when does my car insurance expire", "how do I rename a document?"):
        data = _chat(vault["client"], text)
        assert not data["action"], text


# --------------------------------------------------------------------------- #
# private / public and the PIN
# --------------------------------------------------------------------------- #

def test_make_private_sets_the_pin_the_first_time(vault):
    data = _doc_chat(vault["client"], vault["car"]["document_id"], "make it private")
    assert data["action"]["needs_pin"] and data["action"]["new_pin"]
    assert _confirm(vault["client"], data, "12").status_code == 400
    assert _confirm(vault["client"], data, "4321").get_json()["success"]
    record = _record(vault, "car")
    assert record["visibility"] == "private" and record["auth_enabled"]


def _lock(vault, name="car"):
    document_manager.make_private(vault["user"], vault[name]["document_id"], "1234")


@pytest.mark.parametrize("command, check", [
    ("rename car_insurance.pdf to Locked Policy", lambda r: r["filename"] == "Locked Policy.pdf"),
    ("move car_insurance.pdf to Bank", lambda r: r["category"] == "Bank"),
    ("make car_insurance.pdf public", lambda r: r["visibility"] == "public"),
])
def test_anything_on_a_locked_document_needs_its_pin(vault, command, check):
    _lock(vault)
    data = _chat(vault["client"], command)
    assert data["action"]["needs_pin"] and "enter its 4-digit PIN" in data["answer"]
    assert _confirm(vault["client"], data).status_code == 400            # no PIN
    wrong = _confirm(vault["client"], data, "9999")
    assert wrong.status_code == 400 and wrong.get_json()["error"] == "Incorrect PIN."
    assert not check(_record(vault, "car"))                              # nothing changed
    assert _confirm(vault["client"], data, "1234").get_json()["success"]
    assert check(_record(vault, "car"))


def test_deleting_and_restoring_a_locked_document_need_its_pin(vault):
    _lock(vault)
    data = _chat(vault["client"], "delete car_insurance.pdf")
    assert data["action"]["needs_pin"] and data["action"]["danger"]
    assert _confirm(vault["client"], data, "1234").get_json()["success"]
    assert recycle_bin.get(vault["user"], vault["car"]["document_id"])
    data = _chat(vault["client"], "restore car insurance")
    assert data["action"]["needs_pin"]
    assert _confirm(vault["client"], data, "1234").get_json()["success"]
    assert _record(vault, "car") is not None


def test_wrong_pins_lock_it_out(vault):
    _lock(vault)
    data = _chat(vault["client"], "rename car_insurance.pdf to X")
    for _ in range(5):
        _confirm(vault["client"], data, "0000")
    blocked = _confirm(vault["client"], data, "1234")
    assert blocked.status_code == 429 and "Too many incorrect attempts" in blocked.get_json()["error"]


def test_opening_a_locked_document_asks_for_the_pin_first(vault):
    _lock(vault)
    data = _chat(vault["client"], "download car_insurance.pdf")
    assert data["action"]["needs_pin"] and not data["links"]
    done = _confirm(vault["client"], data, "1234").get_json()
    assert done["links"][0]["href"] == f"/documents/{vault['car']['document_id']}/download"
    assert vault["client"].get(done["links"][0]["href"]).status_code == 200   # unlocked for this session


def test_a_public_document_opens_straight_away(vault):
    data = _chat(vault["client"], "view electricity_bill.pdf")
    assert not data["action"] and data["links"][0]["href"] == f"/documents/{vault['bill']['document_id']}"
    data = _doc_chat(vault["client"], vault["bill"]["document_id"], "export the text as txt")
    assert data["links"][0]["href"].endswith("/export/txt")


# --------------------------------------------------------------------------- #
# delete / restore
# --------------------------------------------------------------------------- #

def test_delete_goes_to_the_recycle_bin_and_comes_back(vault):
    client = vault["client"]
    data = _chat(client, "get rid of the electricity bill")
    assert "Recycle bin" in data["answer"] and data["action"]["danger"]
    assert _confirm(client, data).get_json()["success"]
    assert _record(vault, "bill") is None
    data = _chat(client, "bring back the electricity bill")
    assert _confirm(client, data).get_json()["success"]
    assert _record(vault, "bill")["filename"] == "electricity_bill.pdf"


def test_cancel_changes_nothing(vault):
    data = _chat(vault["client"], "delete electricity_bill.pdf")
    assert vault["client"].post(f"/api/chat/actions/{data['action']['token']}/cancel").get_json()["success"]
    assert _record(vault, "bill") is not None
    assert _confirm(vault["client"], data).status_code == 404            # the card is spent


# --------------------------------------------------------------------------- #
# reminders
# --------------------------------------------------------------------------- #

def test_remind_me_30_days_before_it_expires(vault):
    data = _doc_chat(vault["client"], vault["car"]["document_id"], "Remind me 30 days before it expires")
    day = IN_90 - timedelta(days=30)
    assert f"on {day:%d %b %Y}" in data["answer"] and f"expires on {IN_90:%d %b %Y}" in data["answer"]
    assert _confirm(vault["client"], data).get_json()["success"]
    (entry,) = custom_reminders.entries(vault["user"])
    assert entry["date"] == day.isoformat() and entry["document_id"] == vault["car"]["document_id"]


def test_remind_me_by_document_name_with_a_task(vault):
    data = _chat(vault["client"], "can you remind me to pay the electricity bill on 5 Nov")
    assert data["action"] and "“Pay the electricity bill”" in data["answer"]
    _confirm(vault["client"], data)
    (entry,) = custom_reminders.entries(vault["user"])
    assert entry["date"].endswith("-11-05") and entry["document_id"] == vault["bill"]["document_id"]


def test_a_reminder_names_its_document_even_after_another_was_used(vault):
    """"…the expiry date of my health policy" is the health policy — not the document
    the previous command was about, and not the other insurance policy."""
    client = vault["client"]
    health = add_document(vault["user"], "health_policy.pdf",
                          f"HEALTH INSURANCE POLICY\nPolicy Number: H-1\nExpiry Date: {IN_90:%d-%b-%Y}", "Insurance")
    _chat(client, "rename car_insurance.pdf to Car Cover")       # the car policy is now "it"
    data = _chat(client, "Remind me on the expiry date of my health policy")
    assert data["action"] and "health_policy.pdf" in data["answer"], data["answer"]
    _confirm(client, data)
    (entry,) = custom_reminders.entries(vault["user"])
    assert entry["document_id"] == health["document_id"] and entry["date"] == IN_90.isoformat()


def test_a_reminder_on_one_of_several_asks_which(vault):
    add_document(vault["user"], "health_policy.pdf", "HEALTH POLICY\nPolicy Number: H-1", "Insurance")
    data = _chat(vault["client"], "Remind me 10 days before my insurance expires")
    assert data["answer"] == "Which document is this reminder for?" and not data["action"]
    assert set(data["clarify"]) == {"car_insurance.pdf", "health_policy.pdf"}


def test_a_reminder_without_a_date_asks_when(vault):
    client, doc = vault["client"], vault["car"]["document_id"]
    asked = _doc_chat(client, doc, "set a reminder for this")
    assert asked["answer"].startswith("When should I remind you") and "30 days before it expires" in asked["clarify"]
    data = _doc_chat(client, doc, "in a week")
    assert data["action"] and f"{date.today() + timedelta(days=7):%d %b %Y}" in data["answer"]


def test_a_locked_documents_reminder_keeps_its_dates_hidden_until_the_pin(vault):
    _lock(vault)
    data = _chat(vault["client"], "remind me a week before car_insurance.pdf expires")
    assert data["action"]["needs_pin"] and f"{IN_90:%d %b %Y}" not in data["answer"]
    done = _confirm(vault["client"], data, "1234").get_json()
    assert done["success"] and f"{IN_90 - timedelta(days=7):%d-%b-%Y}" in done["message"]


def test_list_and_delete_reminders(vault):
    client = vault["client"]
    _confirm(client, _chat(client, "remind me to pay the electricity bill tomorrow"))
    listed = _chat(client, "show my reminders")
    assert "Pay the electricity bill" in listed["answer"] and not listed["action"]
    data = _chat(client, "delete the electricity reminder")
    assert data["action"] and _confirm(client, data).get_json()["success"]
    assert custom_reminders.entries(vault["user"]) == []


# --------------------------------------------------------------------------- #
# who may do what
# --------------------------------------------------------------------------- #

def test_someone_elses_shared_document_cant_be_changed(vault):
    client = vault["client"]
    client.get("/logout")
    register(client, "actions_visitor")
    data = _doc_chat(client, vault["bill"]["document_id"], "rename it to Mine")
    assert data["answer"].startswith("I can only change your own documents") and not data["action"]


def test_a_card_works_only_for_who_asked(vault):
    data = _chat(vault["client"], "delete electricity_bill.pdf")
    vault["client"].get("/logout")
    register(vault["client"], "actions_thief")
    assert _confirm(vault["client"], data).status_code == 404
    assert _record(vault, "bill") is not None


def test_create_category(vault):
    data = _chat(vault["client"], "create a category called Vehicles")
    assert _confirm(vault["client"], data).get_json()["success"]
    from modules import document_categories
    assert "Vehicles" in document_categories.list_categories(vault["user"])


# --------------------------------------------------------------------------- #
# understanding (no app needed)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text, kind", [
    ("Remind me 30 days before my passport expires", "remind"), ("remnd me tomorrow", "remind"),
    ("delte it", "delete"), ("move it to the recycle bin", "delete"), ("lock my passport", "private"),
    ("remove the password from my passport", "public"), ("bring back the deleted bill", "restore"),
    ("export the text as pdf", "export"), ("what reminders do I have", "list_reminders"),
    ("delete my passport reminder", "delete_reminder"), ("I want to rename it to X", "rename"),
    ("what is my policy number", None), ("show me my policy number", None), ("same here", None),
    ("summarize this document", None), ("how do I delete a document?", None)])
def test_intents(text, kind):
    parsed = intent.parse(text)
    assert (parsed.kind if parsed else None) == kind


@pytest.mark.parametrize("text, expected", [
    ("on 5 November 2026", date(2026, 11, 5)), ("on 5 Nov", date(2026, 11, 5)), ("tomorrow", date(2026, 10, 8)),
    ("in 2 weeks", date(2026, 10, 21)), ("next month", date(2026, 11, 7)), ("on the 20th", date(2026, 10, 20)),
    ("on monday", date(2026, 10, 12)), ("end of the month", date(2026, 10, 31))])
def test_dates(text, expected):
    assert when.parse(text, date(2026, 10, 7)).date == expected


def test_before_expiry():
    parsed = when.parse("a week before the due date", date(2026, 10, 7))
    assert parsed.before == (1, "week") and parsed.event == "due"
