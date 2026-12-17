"""
The Recycle bin (recycle_bin/): deleting moves a document there for 30 days, out of
reach of everything else; it can be viewed (a Private one with its password),
restored exactly as it was, or erased for good — by hand or when its days are up.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pytest

from modules import document_manager, vector_store
from recycle_bin import store as recycle_bin
from tests.helpers import add_document, register
from utils import file_utils

TEXT = "Policy Number: HSP-2024-88213\nExpiry Date: 12-Mar-2027"


def _original(user_id, record):
    return os.path.join(file_utils.user_category_dir(user_id, record["category"]), record["stored_name"])


@pytest.fixture()
def binned(client):
    """A signed-in user with one document just deleted."""
    user_id = register(client, "bin_user")
    record = add_document(user_id, "Health_Policy.pdf", TEXT, category="Insurance")
    assert document_manager.delete_document(user_id, record["document_id"])
    return {"client": client, "user": user_id, "record": record, "id": record["document_id"]}


def _age(user_id, document_id, days):
    """Pretend the document was deleted `days` days ago."""
    items = recycle_bin._read(user_id)
    for item in items:
        if item["document_id"] == document_id:
            item["deleted_at"] = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    recycle_bin._write(user_id, items)


# --------------------------------------------------------------------------- #
# deleting moves it in
# --------------------------------------------------------------------------- #

def test_a_deleted_document_is_out_of_everything(binned):
    user, doc_id, record, client = binned["user"], binned["id"], binned["record"], binned["client"]
    assert document_manager.get_document(user, doc_id) is None
    assert document_manager.get_any_document(doc_id) is None
    assert vector_store.count_document_chunks(user, doc_id) == 0
    assert not os.path.exists(_original(user, record))
    assert not os.path.exists(file_utils.document_ocr_path(user, doc_id))
    assert client.get(f"/documents/{doc_id}").status_code == 404
    assert client.get(f"/documents/{doc_id}/export/txt").status_code == 404
    assert "Health_Policy.pdf" not in client.get("/documents").get_data(as_text=True)


def test_it_waits_in_the_bin_with_30_days_left(binned):
    (entry,) = recycle_bin.entries(binned["user"])
    assert entry["document_id"] == binned["id"] and entry["filename"] == "Health_Policy.pdf"
    assert recycle_bin.days_left(entry) == 30
    assert recycle_bin.count(binned["user"]) == 1
    kept_file, kept_text = recycle_bin.kept_paths(binned["user"], entry)
    assert open(kept_file, "rb").read() == b"test document"                        # the original, kept
    assert os.path.exists(kept_text)                                                # and its text
    # Never a longer path than the document's own (Windows refuses paths over 260 characters).
    assert len(kept_file) <= len(_original(binned["user"], binned["record"]))


def test_days_left_count_down():
    now = datetime(2026, 10, 6, 12, 0, tzinfo=timezone.utc)
    entry = {"deleted_at": now.isoformat()}
    assert recycle_bin.days_left(entry, now) == 30
    assert recycle_bin.days_left(entry, now + timedelta(days=1)) == 29
    assert recycle_bin.days_left(entry, now + timedelta(days=29, hours=23)) == 1
    assert recycle_bin.days_left(entry, now + timedelta(days=30)) == 0


# --------------------------------------------------------------------------- #
# the page and the username menu
# --------------------------------------------------------------------------- #

def test_the_username_opens_a_menu_with_the_recycle_bin(binned):
    html = binned["client"].get("/dashboard").get_data(as_text=True)
    assert 'id="userMenuBtn"' in html and 'id="userMenu"' in html
    assert 'href="/recycle-bin"' in html and "Recycle bin" in html
    assert 'id="recycleBinCount">1<' in html            # one document in it
    assert "js/user_menu.js" in html


def test_the_page_lists_it_with_its_days_left(binned):
    html = binned["client"].get("/recycle-bin").get_data(as_text=True)
    assert "Health_Policy.pdf" in html and "30 days left" in html and "Erased on " in html
    assert f'data-id="{binned["id"]}"' in html and "Restore" in html and "Delete forever" in html
    assert "HSP-2024-88213" not in html   # names only — the text is fetched on demand


def test_an_empty_bin_says_so(client):
    register(client, "bin_empty_page")
    html = client.get("/recycle-bin").get_data(as_text=True)
    assert "The Recycle bin is empty" in html
    assert 'id="recycleBinCount" hidden' in html


def test_the_page_needs_a_login(client):
    assert client.get("/recycle-bin").status_code == 302
    assert client.post("/api/recycle-bin/x/restore").status_code == 401


# --------------------------------------------------------------------------- #
# viewing, restoring, erasing
# --------------------------------------------------------------------------- #

def test_its_text_can_be_viewed(binned):
    data = binned["client"].post(f"/api/recycle-bin/{binned['id']}/text", json={}).get_json()
    assert data["success"] and data["days_left"] == 30 and data["days_label"] == "30 days left"
    assert "HSP-2024-88213" in data["pages"][0]["text"]


def test_restore_puts_it_back_as_it_was(binned):
    client, user, doc_id = binned["client"], binned["user"], binned["id"]
    response = client.post(f"/api/recycle-bin/{doc_id}/restore")
    data = response.get_json()
    assert response.status_code == 200 and data["success"] and data["count"] == 0
    assert data["view_url"] == f"/documents/{doc_id}"
    restored = document_manager.get_document(user, doc_id)
    assert restored["filename"] == "Health_Policy.pdf" and restored["category"] == "Insurance"
    assert os.path.exists(_original(user, restored))
    assert document_manager.get_document_text(user, doc_id)[0]["text"].startswith("Policy Number")
    assert vector_store.count_document_chunks(user, doc_id) > 0        # searchable in chat again
    assert document_manager.find_owner(doc_id) == user
    assert recycle_bin.entries(user) == []
    assert not any(os.path.exists(p) for p in recycle_bin.kept_paths(user, restored))
    assert client.get(f"/documents/{doc_id}").status_code == 200


def test_erasing_removes_it_for_good(binned):
    client, user, doc_id = binned["client"], binned["user"], binned["id"]
    kept = recycle_bin.kept_paths(user, recycle_bin.get(user, doc_id))
    assert client.post(f"/api/recycle-bin/{doc_id}/erase", json={}).get_json()["count"] == 0
    assert recycle_bin.entries(user) == []
    assert not any(os.path.exists(p) for p in kept)
    assert client.post(f"/api/recycle-bin/{doc_id}/restore").status_code == 404


def test_empty_erases_everything(client):
    user = register(client, "bin_emptier")
    for name in ("a.pdf", "b.pdf"):
        document_manager.delete_document(user, add_document(user, name, TEXT, category="Other")["document_id"])
    data = client.post("/api/recycle-bin/empty", json={}).get_json()
    assert data["success"] and data["erased"] == 2 and recycle_bin.entries(user) == []


def test_after_30_days_it_is_erased_by_itself(binned):
    user, doc_id = binned["user"], binned["id"]
    kept = recycle_bin.kept_paths(user, recycle_bin.get(user, doc_id))
    _age(user, doc_id, 29)
    assert recycle_bin.days_left(recycle_bin.entries(user)[0]) == 1
    _age(user, doc_id, 30)
    assert recycle_bin.count(user) == 0
    assert recycle_bin.get(user, doc_id) is None
    assert binned["client"].post(f"/api/recycle-bin/{doc_id}/restore").status_code == 404
    assert recycle_bin.erase_expired_everywhere() == 1
    assert not any(os.path.exists(p) for p in kept)


def test_restoring_into_a_category_that_is_gone_uses_other(client):
    from modules import document_categories

    user = register(client, "bin_category")
    document_categories.add_category(user, "Bike papers")
    record = add_document(user, "rc.pdf", TEXT, category="Bike papers")
    document_manager.delete_document(user, record["document_id"])
    document_categories.remove_category(user, "Bike papers")
    assert recycle_bin.restore(user, record["document_id"])["category"] == "Other"


def test_another_user_cannot_touch_my_bin(binned):
    client, doc_id = binned["client"], binned["id"]
    client.get("/logout")
    register(client, "bin_stranger")
    for action in ("restore", "text", "erase"):
        assert client.post(f"/api/recycle-bin/{doc_id}/{action}", json={}).status_code == 404
    assert recycle_bin.count(binned["user"]) == 1
    assert "Health_Policy.pdf" not in client.get("/recycle-bin").get_data(as_text=True)


def test_bad_ids_are_refused(binned):
    client = binned["client"]
    assert client.post("/api/recycle-bin/..%2F..%2Fetc/text", json={}).status_code == 404
    assert client.post("/api/recycle-bin/no-such-doc/erase", json={}).status_code == 404


# --------------------------------------------------------------------------- #
# locked (Private) documents
# --------------------------------------------------------------------------- #

@pytest.fixture()
def locked(client):
    user = register(client, "bin_locked")
    record = add_document(user, "Passport.pdf", "Passport No: Z1234567", category="Identity")
    document_manager.make_private(user, record["document_id"], "1234")
    assert document_manager.delete_document(user, record["document_id"], "1234")
    return {"client": client, "user": user, "id": record["document_id"]}


def test_a_locked_document_is_listed_as_locked(locked):
    html = locked["client"].get("/recycle-bin").get_data(as_text=True)
    assert "Passport.pdf" in html and 'data-locked="true"' in html and "Z1234567" not in html


def test_reading_a_locked_one_needs_the_password(locked):
    client, doc_id = locked["client"], locked["id"]
    for body in ({}, {"password": "12"}):
        response = client.post(f"/api/recycle-bin/{doc_id}/text", json=body)
        assert response.status_code == 400 and response.get_json()["needs_password"]
        assert b"Z1234567" not in response.data
    wrong = client.post(f"/api/recycle-bin/{doc_id}/text", json={"password": "9999"})
    assert wrong.status_code == 400 and wrong.get_json()["error"] == "Incorrect password."
    right = client.post(f"/api/recycle-bin/{doc_id}/text", json={"password": "1234"}).get_json()
    assert "Z1234567" in right["pages"][0]["text"]


def test_wrong_passwords_lock_it_out(locked):
    client, doc_id = locked["client"], locked["id"]
    for _ in range(5):
        client.post(f"/api/recycle-bin/{doc_id}/text", json={"password": "0000"})
    blocked = client.post(f"/api/recycle-bin/{doc_id}/text", json={"password": "1234"})
    assert blocked.status_code == 429 and "Too many incorrect attempts" in blocked.get_json()["error"]


def test_erasing_a_locked_one_needs_the_password(locked):
    client, doc_id = locked["client"], locked["id"]
    assert client.post(f"/api/recycle-bin/{doc_id}/erase", json={}).status_code == 400
    assert client.post(f"/api/recycle-bin/{doc_id}/erase", json={"password": "9999"}).status_code == 400
    assert recycle_bin.count(locked["user"]) == 1
    assert client.post(f"/api/recycle-bin/{doc_id}/erase", json={"password": "1234"}).status_code == 200
    assert recycle_bin.count(locked["user"]) == 0


def test_emptying_with_a_locked_one_needs_the_password(locked):
    client, user = locked["client"], locked["user"]
    document_manager.delete_document(user, add_document(user, "open.pdf", TEXT, category="Other")["document_id"])
    assert client.post("/api/recycle-bin/empty", json={}).status_code == 400
    assert recycle_bin.count(user) == 2
    assert client.post("/api/recycle-bin/empty", json={"password": "1234"}).get_json()["erased"] == 2


def test_restoring_a_locked_one_brings_it_back_still_locked(locked):
    client, user, doc_id = locked["client"], locked["user"], locked["id"]
    assert client.post(f"/api/recycle-bin/{doc_id}/restore").status_code == 200
    record = document_manager.get_document(user, doc_id)
    assert record["visibility"] == "private" and record["auth_enabled"]
    page = client.get(f"/documents/{doc_id}").get_data(as_text=True)
    assert "Z1234567" not in page and "4-digit document password" in page


# --------------------------------------------------------------------------- #
# My Documents
# --------------------------------------------------------------------------- #

def test_my_documents_says_deleting_moves_to_the_bin(client):
    user = register(client, "bin_wording")
    add_document(user, "bill.pdf", TEXT, category="Warranty")
    html = client.get("/documents").get_data(as_text=True)
    assert "move it to the Recycle bin" in html and 'data-bin-days="30"' in html
    assert "this cannot be undone" not in html
