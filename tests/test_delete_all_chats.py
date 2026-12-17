"""
"Delete all chats" in the profile menu (chat_history/routes.py): every chat at once,
after the LOGIN password — except the chats of password-protected documents, which
the user deletes from inside each document.
"""

from __future__ import annotations

import os

import pytest

from answer_cache import store as answer_cache
from chat_history import store
from chat_history.models import Message
from modules import document_manager
from tests.helpers import add_document, register

PASSWORD = "password123"


def _delete(client, password=PASSWORD):
    response = client.post("/api/chat/delete-all", json={"password": password})
    return response, response.get_json()


@pytest.fixture()
def chats(client, no_llm):
    user = register(client, "chatter", PASSWORD)
    car = add_document(user, "car_insurance.pdf", "CAR INSURANCE POLICY\nPolicy Number: C-1", "Insurance")
    bill = add_document(user, "electricity_bill.pdf", "ELECTRICITY BILL\nConsumer Number: 1100", "Other")
    secret = add_document(user, "medical_report.pdf", "MEDICAL REPORT\nBlood group: B+", "Medical")
    document_manager.make_private(user, secret["document_id"], "1234")
    ids = {"car": car["document_id"], "bill": bill["document_id"], "secret": secret["document_id"]}
    # the main chat: an ordinary answer, and one from the password-protected report
    store.append(user, Message("user", "what is my policy number"), Message("assistant", "C-1"))
    store.append(user, Message("user", "what is my blood group"),
                 Message("assistant", "B+", locked_by=[ids["secret"]]))
    store.append(user, Message("user", "consumer number?"), Message("assistant", "1100"))
    # each document's own chat
    for key in ("car", "bill", "secret"):
        store.append(user, Message("user", "hi"), Message("assistant", "hello"), document_id=ids[key])
    # a chat left behind by a document that no longer exists
    store.append(user, Message("user", "old"), Message("assistant", "chat"), document_id="gone0123456789")
    for chat in ("main", f"document:{ids['car']}", f"document:{ids['secret']}"):
        answer_cache.put(user, f"slot-{chat}", "fingerprint", chat, {"answer": "cached"})
    return {"client": client, "user": user, **ids}


def test_the_login_password_is_needed(chats):
    response, data = _delete(chats["client"], "wrong-password")
    assert response.status_code == 400 and data["error"] == "Incorrect password."
    response, data = _delete(chats["client"], "")
    assert response.status_code == 400 and data["error"] == "Enter your login password."
    assert len(store.load(chats["user"])) == 6                                  # nothing was deleted
    assert store.load(chats["user"], chats["car"])


def test_too_many_wrong_passwords_wait_a_minute(chats):
    for _ in range(5):
        _delete(chats["client"], "wrong-password")
    response, data = _delete(chats["client"])                              # even the right one, for now
    assert response.status_code == 429 and "Too many incorrect attempts" in data["error"]
    assert store.load(chats["user"], chats["car"])


def test_every_chat_goes_except_those_of_password_protected_documents(chats):
    user = chats["user"]
    response, data = _delete(chats["client"])
    assert response.status_code == 200 and data["success"]
    # the main chat keeps only the question and answer from the protected report
    assert [m["text"] for m in store.load(user)] == ["what is my blood group", "B+"]
    assert store.load(user, chats["car"]) == [] and store.load(user, chats["bill"]) == []
    assert not os.path.exists(store.history_path(user, "gone0123456789"))
    assert [m["text"] for m in store.load(user, chats["secret"])] == ["hi", "hello"]   # the user deletes it
    assert data["deleted"] == 4 and data["kept"] == ["medical_report.pdf"] and data["kept_main"] == 1
    assert data["message"] == ("Deleted 4 chats. Kept the chats of 1 password-protected document "
                               "(medical_report.pdf) — open each one to delete its chat.")
    # the cached copies of the deleted answers go too
    assert answer_cache.count(user) == 1


def test_a_document_that_is_no_longer_protected_loses_its_chat_too(chats):
    document_manager.make_public(chats["user"], chats["secret"], "1234")
    _, data = _delete(chats["client"])
    assert data["kept"] == [] and store.load(chats["user"]) == [] and store.load(chats["user"], chats["secret"]) == []
    assert data["message"] == "Deleted 5 chats."


def test_nothing_to_delete_says_so(client, no_llm):
    register(client, "quiet", PASSWORD)
    _, data = _delete(client)
    assert data["deleted"] == 0 and data["message"] == "There were no chats to delete."


def test_signed_out_it_does_nothing(client):
    assert client.post("/api/chat/delete-all", json={"password": PASSWORD}).status_code == 401


def test_the_profile_menu_has_it_right_below_the_recycle_bin(chats):
    html = chats["client"].get("/dashboard").get_data(as_text=True)
    menu = html[html.index('id="userMenu"'):]
    assert menu.index("Recycle bin") < menu.index('id="deleteAllChatsBtn"') < menu.index("</div>", menu.index("deleteAllChatsBtn"))
    assert 'data-url="/api/chat/delete-all"' in menu
    assert "Chats of password-protected documents are kept" in menu
