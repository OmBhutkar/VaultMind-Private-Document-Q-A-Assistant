"""
Teach the bot ("Add info", knowledge/): the user's own information — typed, spoken or a
file — is saved privately, indexed by the same pipeline as any upload, answered from in
both chats, editable and deletable, and its actionable dates become alerts with Add to
Calendar and an .ics file. Never visible to anyone else.
"""

from __future__ import annotations

import io
import time
from datetime import date, timedelta

import pytest

from alerts import custom_reminders
from modules import access_control, document_manager
from recycle_bin import store as recycle_bin
from tests.helpers import add_document, register

IN_60 = date.today() + timedelta(days=60)


def _add(client, text, document_id=None, source="typed", title=""):
    response = client.post("/api/info", json={"title": title, "text": text, "document_id": document_id,
                                              "source": source})
    return response, response.get_json()


def _ask(client, question):
    return client.post("/api/chat", json={"question": question}).get_json()


def _ask_document(client, document_id, question):
    return client.post(f"/api/shared/{document_id}/chat", json={"question": question}).get_json()


@pytest.fixture()
def vault(client, no_llm):
    user = register(client, "teacher")
    car = add_document(user, "car_insurance.pdf", "CAR INSURANCE POLICY\nPolicy Number: C-1", "Insurance")
    bill = add_document(user, "electricity_bill.pdf", "ELECTRICITY BILL\nConsumer Number: 1100", "Other")
    return {"client": client, "user": user, "car": car, "bill": bill}


# --------------------------------------------------------------------------- #
# teach, then ask
# --------------------------------------------------------------------------- #

def test_a_typed_fact_is_answered_later(vault):
    response, data = _add(vault["client"], "My insurance agent is Rahul, phone 9876543210.")
    assert response.status_code == 200 and data["item"]["title"] == "My insurance agent is Rahul, phone 9876543210"
    answer = _ask(vault["client"], "Who is my agent?")["answer"]
    assert "Rahul" in answer and "9876543210" in answer


def test_it_is_stored_like_any_document_in_notes(vault):
    _, data = _add(vault["client"], "Bike serviced today, cost Rs 2,400.", source="voice")
    record = document_manager.get_document(vault["user"], data["item"]["document_id"])
    assert record["category"] == "Notes" and record["kind"] == "note" and record["owner_only"]
    assert record["source"] == "voice" and record["indexed"]
    assert record["filename"] == "Bike serviced today, cost Rs 2,400.txt"
    assert data["item"]["source"] == "voice"


@pytest.mark.parametrize("text, question, expected", [
    ("मेरे बीमा एजेंट का नाम राहुल शर्मा है", "मेरा बीमा एजेंट कौन है", "राहुल"),
    ("माझ्या गाडीचा विमा एजंट सुनील आहे", "विमा एजंट कोण आहे", "सुनील"),
    ("என் காப்பீட்டு முகவர் ரமேஷ்", "காப்பீட்டு முகவர் யார்", "ரமேஷ்")])
def test_other_languages(vault, text, question, expected):
    _, data = _add(vault["client"], text)
    assert data["success"]
    assert expected in _ask(vault["client"], question)["answer"]


def test_added_in_a_document_chat_it_answers_there(vault):
    client, car = vault["client"], vault["car"]["document_id"]
    _, data = _add(client, "The claim helpline for this policy is 1800-200-300.", document_id=car)
    assert data["item"]["linked_document_id"] == car
    assert "1800-200-300" in _ask_document(client, car, "what is the claim helpline?")["answer"]
    assert "1800-200-300" not in _ask_document(client, vault["bill"]["document_id"], "what is the claim helpline?")["answer"]
    assert "1800-200-300" in _ask(client, "what is the claim helpline?")["answer"]        # the main chat too


def test_listed_per_chat(vault):
    client, car = vault["client"], vault["car"]["document_id"]
    _add(client, "Agent is Rahul.")
    _add(client, "Helpline is 1800-200-300.", document_id=car)
    everything = [i["title"] for i in client.get("/api/info").get_json()["items"]]
    just_car = [i["title"] for i in client.get(f"/api/info?document_id={car}").get_json()["items"]]
    assert set(everything) == {"Agent is Rahul", "Helpline is 1800-200-300"}
    assert just_car == ["Helpline is 1800-200-300"]


# --------------------------------------------------------------------------- #
# edit and delete
# --------------------------------------------------------------------------- #

def test_edit_replaces_what_the_bot_knows(vault):
    client = vault["client"]
    _, data = _add(client, "My insurance agent is Rahul.")
    note = data["item"]["document_id"]
    response = client.put(f"/api/info/{note}", json={"text": "My insurance agent is Priya, phone 9000011111."})
    assert response.status_code == 200 and response.get_json()["item"]["title"].startswith("My insurance agent is Priya")
    answer = _ask(client, "Who is my agent?")["answer"]
    assert "Priya" in answer and "Rahul" not in answer
    item = next(i for i in client.get("/api/info").get_json()["items"] if i["document_id"] == note)
    assert item["text"] == "My insurance agent is Priya, phone 9000011111."


def test_delete_moves_it_to_the_recycle_bin_and_the_bot_forgets(vault):
    client = vault["client"]
    _, data = _add(client, "My insurance agent is Rahul.")
    note = data["item"]["document_id"]
    assert client.delete(f"/api/info/{note}", json={}).get_json()["success"]
    assert recycle_bin.get(vault["user"], note) and client.get("/api/info").get_json()["items"] == []
    assert "Rahul" not in _ask(client, "Who is my agent?")["answer"]


def test_only_notes_can_be_edited(vault):
    response = vault["client"].put(f"/api/info/{vault['car']['document_id']}", json={"text": "x"})
    assert response.status_code == 400


@pytest.mark.parametrize("text, message", [("", "Type or say"), ("x" * 5001, "too long")])
def test_bad_text(vault, text, message):
    response, data = _add(vault["client"], text)
    assert response.status_code == 400 and message in data["error"]


# --------------------------------------------------------------------------- #
# dates -> alerts, Add to Calendar, .ics
# --------------------------------------------------------------------------- #

def test_an_exact_date_becomes_an_alert_with_a_calendar_file(vault):
    client = vault["client"]
    _, data = _add(client, f"PUC expires on {IN_60:%d %b %Y}.")
    (event,) = data["events"]
    assert event["date"] == IN_60.isoformat() and event["label"] == "Expiry"
    assert event["title"].startswith("PUC expires on")
    assert event["google_url"].startswith("https://calendar.google.com/")
    ics = client.get(event["ics_url"])
    assert ics.status_code == 200 and ics.mimetype == "text/calendar"
    assert f"DTSTART;VALUE=DATE:{IN_60:%Y%m%d}" in ics.get_data(as_text=True)
    assert any(a["date"] == IN_60.isoformat() for a in client.get("/api/alerts").get_json()["alerts"])


def test_words_like_tomorrow_become_a_reminder(vault):
    _, data = _add(vault["client"], "Dentist appointment tomorrow at 5 pm.")
    (event,) = data["events"]
    assert event["date"] == (date.today() + timedelta(days=1)).isoformat() and event["custom"]
    assert event["title"] == "Dentist appointment at 5 pm"


@pytest.mark.parametrize("text", [
    "Bike serviced today, cost Rs 2,400.",                     # done, nothing to act on
    "My insurance agent is Rahul.",                            # no date
    "PUC expired on 01 Jan 2020.",                             # in the past
    "Bought the fridge on 5 Nov.",                             # a date, but nothing to act on
])
def test_no_date_is_ever_invented(vault, text):
    assert _add(vault["client"], text)[1]["events"] == []


def test_editing_a_note_replaces_its_reminders(vault):
    client = vault["client"]
    _, data = _add(client, "Dentist appointment tomorrow.")
    note = data["item"]["document_id"]
    assert len(custom_reminders.entries(vault["user"])) == 1
    edited = client.put(f"/api/info/{note}", json={"text": "Dentist appointment in 3 days."}).get_json()
    (entry,) = custom_reminders.entries(vault["user"])
    assert entry["date"] == (date.today() + timedelta(days=3)).isoformat()
    assert edited["events"][0]["date"] == entry["date"]


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #

def _wait(client, job_id):
    for _ in range(200):
        snapshot = client.get(f"/api/upload/{job_id}").get_json()
        if snapshot["status"] in {"done", "error"}:
            return snapshot
        time.sleep(0.1)
    raise AssertionError("upload did not finish")


def test_a_file_added_in_a_document_chat(vault):
    client, car = vault["client"], vault["car"]["document_id"]
    text = f"Roadside assistance number 1800-555-0101.\nPolicy renewal date: {IN_60:%d-%b-%Y}"
    response = client.post("/api/info/upload", data={"file": (io.BytesIO(text.encode()), "rsa_card.txt"),
                                                     "document_id": car}, content_type="multipart/form-data")
    assert response.status_code == 202
    snapshot = _wait(client, response.get_json()["job_id"])
    assert snapshot["status"] == "done", snapshot
    record = snapshot["document"]
    assert record["added_via"] == "chat" and record["owner_only"] and record["linked_document_id"] == car
    events = client.get(f"/api/info/{record['document_id']}/events").get_json()["events"]
    assert any(e["date"] == IN_60.isoformat() for e in events)
    assert "1800-555-0101" in _ask_document(client, car, "what is the roadside assistance number?")["answer"]
    item = next(i for i in client.get(f"/api/info?document_id={car}").get_json()["items"])
    assert item["kind"] == "file"


def test_a_file_of_an_unsupported_type_is_refused(vault):
    response = vault["client"].post("/api/info/upload", data={"file": (io.BytesIO(b"x"), "virus.exe")},
                                    content_type="multipart/form-data")
    assert response.status_code == 400


# --------------------------------------------------------------------------- #
# privacy and ownership
# --------------------------------------------------------------------------- #

def test_nobody_else_can_see_or_change_it(vault):
    client = vault["client"]
    _, data = _add(client, "My insurance agent is Rahul.")
    note = data["item"]["document_id"]
    client.get("/logout")
    register(client, "stranger")
    assert client.get(f"/shared/{note}").status_code == 404
    assert client.get("/api/info").get_json()["items"] == []
    assert client.put(f"/api/info/{note}", json={"text": "mine now"}).status_code == 404
    assert client.delete(f"/api/info/{note}", json={}).status_code == 404
    assert client.get(f"/api/info/{note}/events").status_code == 404
    assert "Rahul" not in _ask(client, "Who is the insurance agent?")["answer"]


def test_owner_only_even_when_public():
    record = {"document_id": "n1", "visibility": "public", "auth_enabled": False, "owner_only": True}
    assert access_control.can_view("owner", "owner", record) is True
    assert access_control.can_view("someone", "owner", record) is False


def test_a_shared_documents_visitor_never_reads_the_owners_notes(vault):
    client, car = vault["client"], vault["car"]["document_id"]
    _add(client, "The claim helpline for this policy is 1800-200-300.", document_id=car)
    client.get("/logout")
    register(client, "visitor")
    answer = _ask_document(client, car, "what is the claim helpline?")["answer"]
    assert "1800-200-300" not in answer


def test_information_can_only_be_linked_to_your_own_documents(vault):
    client = vault["client"]
    client.get("/logout")
    register(client, "linker")
    response, data = _add(client, "This is mine.", document_id=vault["car"]["document_id"])
    assert response.status_code == 400 and "your own documents" in data["error"]


# --------------------------------------------------------------------------- #
# the pages
# --------------------------------------------------------------------------- #

def test_add_info_is_in_both_chats_for_the_owner_only(vault):
    client, car = vault["client"], vault["car"]["document_id"]
    main = client.get("/chat").get_data(as_text=True)
    assert 'id="addInfoBtn"' in main and 'data-document=""' in main and "js/add_info.js" in main
    own = client.get(f"/shared/{car}/chat").get_data(as_text=True)
    assert f'data-document="{car}"' in own and 'data-accept=".' in own
    client.get("/logout")
    register(client, "visitor2")
    assert 'id="addInfoBtn"' not in client.get(f"/shared/{car}/chat").get_data(as_text=True)


# --------------------------------------------------------------------------- #
# title and details, kept apart
# --------------------------------------------------------------------------- #

def test_a_title_and_details_are_kept_separately(vault):
    client = vault["client"]
    _, data = _add(client, "My insurance agent is Mr. Dinesh Kumar. I have deposited Rs. 25,000 with him.",
                   title="Insurance agent")
    item = data["item"]
    assert item["title"] == "Insurance agent"
    assert item["details"] == "My insurance agent is Mr. Dinesh Kumar. I have deposited Rs. 25,000 with him."
    record = document_manager.get_document(vault["user"], item["document_id"])
    assert record["filename"] == "Insurance agent.txt" and record["note_title"] == "Insurance agent"
    assert "Dinesh Kumar" in _ask(client, "who is my insurance agent?")["answer"]


@pytest.mark.parametrize("details, title", [
    ("My insurance agent is Mr. Dinesh Kumar. The next payment is due soon.", "My insurance agent is Mr. Dinesh Kumar"),
    ("Paid Rs. 2,400 to A. Kumar for the service. Receipt kept.", "Paid Rs. 2,400 to A. Kumar for the…"),
    ("PUC expires on 12 Dec 2026.", "PUC expires on 12 Dec 2026")])
def test_without_a_title_one_is_made_without_cutting_at_mr_or_rs(vault, details, title):
    assert _add(vault["client"], details)[1]["item"]["title"] == title


def test_a_title_alone_is_enough(vault):
    response, data = _add(vault["client"], "", title="Car key is in the second drawer")
    assert response.status_code == 200 and data["item"]["title"] == "Car key is in the second drawer"


def test_too_long_a_title(vault):
    response, data = _add(vault["client"], "details", title="x" * 81)
    assert response.status_code == 400 and "title" in data["error"]


def test_editing_the_title_and_details(vault):
    client = vault["client"]
    _, data = _add(client, "Agent is Rahul.", title="Agent")
    note = data["item"]["document_id"]
    updated = client.put(f"/api/info/{note}", json={"title": "Insurance agent", "text": "Agent is Priya now."}).get_json()
    assert updated["item"]["title"] == "Insurance agent" and updated["item"]["details"] == "Agent is Priya now."
    assert document_manager.get_document(vault["user"], note)["filename"] == "Insurance agent.txt"


def test_a_file_with_its_own_title_and_note(vault):
    client, car = vault["client"], vault["car"]["document_id"]
    response = client.post("/api/info/upload", data={
        "file": (io.BytesIO("PUC CERTIFICATE. Vehicle: MH 12 AB 1234".encode()), "scan_0042.txt"),
        "title": "Bike PUC certificate", "details": "Renew it at Sharma Auto Care, near the station.",
        "document_id": car}, content_type="multipart/form-data")
    snapshot = _wait(client, response.get_json()["job_id"])
    assert snapshot["status"] == "done", snapshot
    record = snapshot["document"]
    assert record["filename"] == "Bike PUC certificate.txt" and record["description"].startswith("Renew it at")
    pages = document_manager.get_document_text(vault["user"], record["document_id"])
    assert pages[-1]["note"] and pages[-1]["text"] == "Renew it at Sharma Auto Care, near the station."
    assert "Sharma Auto Care" in _ask_document(client, car, "where do I renew the PUC?")["answer"]
    item = next(i for i in client.get("/api/info").get_json()["items"] if i["document_id"] == record["document_id"])
    assert item["title"] == "Bike PUC certificate" and item["kind"] == "file"
    page = client.get(f"/documents/{record['document_id']}").get_data(as_text=True)
    assert "Your note" in page


def test_editing_a_files_title_and_note(vault):
    client = vault["client"]
    response = client.post("/api/info/upload", data={"file": (io.BytesIO("WARRANTY CARD. Serial: W-1".encode()), "w.txt")},
                           content_type="multipart/form-data")
    record = _wait(client, response.get_json()["job_id"])["document"]
    updated = client.put(f"/api/info/{record['document_id']}", json={"title": "Fridge warranty",
                                                                    "text": "Bought from Croma."}).get_json()
    assert updated["success"] and updated["item"]["title"] == "Fridge warranty"
    assert updated["item"]["details"] == "Bought from Croma."
    again = client.put(f"/api/info/{record['document_id']}", json={"title": "Fridge warranty", "text": ""}).get_json()
    pages = document_manager.get_document_text(vault["user"], record["document_id"])
    assert again["item"]["details"] == "" and not any(p.get("note") for p in pages)


# --------------------------------------------------------------------------- #
# the main chat: choose the category and document first
# --------------------------------------------------------------------------- #

def test_the_choices_are_the_users_documents_by_category(vault):
    client = vault["client"]
    _add(client, "Agent is Rahul.", title="Agent")                      # added info is not a choice itself
    groups = client.get("/api/info/targets").get_json()["categories"]
    by_label = {g["label"]: [d["filename"] for d in g["documents"]] for g in groups}
    assert by_label == {"Insurance": ["car_insurance.pdf"], "Other": ["electricity_bill.pdf"]}


def test_a_locked_document_takes_its_pin_before_anything_is_added(vault):
    client, car_id = vault["client"], vault["car"]["document_id"]
    document_manager.make_private(vault["user"], car_id, "1234")
    locked = lambda: next(g for g in client.get("/api/info/targets").get_json()["categories"]
                          if g["label"] == "Insurance")["documents"][0]["locked"]
    assert locked() is True
    response, data = _add(client, "Helpline is 1800-200-300.", document_id=car_id)
    assert response.status_code == 400 and "is locked" in data["error"]
    assert client.post(f"/shared/{car_id}/unlock", json={"password": "0000"}).status_code == 401
    assert locked() is True
    assert client.post(f"/shared/{car_id}/unlock", json={"password": "1234"}).status_code == 200
    assert locked() is False
    response, data = _add(client, "Helpline is 1800-200-300.", document_id=car_id)
    assert response.status_code == 200 and data["item"]["linked_name"] == "car_insurance.pdf"


def test_added_from_the_main_chat_to_a_chosen_document(vault):
    client, bill = vault["client"], vault["bill"]["document_id"]
    _, data = _add(client, "Paid online through the BESCOM app.", title="How I pay", document_id=bill)
    assert data["item"]["linked_document_id"] == bill and data["item"]["linked_name"] == "electricity_bill.pdf"
    assert "BESCOM" in _ask_document(client, bill, "paid online through which app?")["answer"]
    listed = next(i for i in client.get("/api/info").get_json()["items"] if i["title"] == "How I pay")
    assert listed["linked_name"] == "electricity_bill.pdf"
