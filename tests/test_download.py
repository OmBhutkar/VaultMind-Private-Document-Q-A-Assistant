"""
Downloading the original uploaded file (modules/download): the owner only, the exact
bytes, under the document's current name; a locked document needs its password (which
unlocks nothing else), under the usual wrong-PIN lockout.
"""

from __future__ import annotations

import os

from modules import document_manager, rename
from tests.helpers import add_document, register
from utils import file_utils

TEXT = "Policy Number: HSP-2024-88213"


def _get(client, document_id):
    return client.get(f"/documents/{document_id}/download")


def _post(client, document_id, password):
    return client.post(f"/documents/{document_id}/download", json={"password": password})


def test_a_public_document_downloads_its_original_bytes(client):
    user_id = register(client, "dl_public")
    record = add_document(user_id, "Car_Insurance_2026.pdf", TEXT, category="Insurance")
    response = _get(client, record["document_id"])
    assert response.status_code == 200
    assert response.data == b"test document"  # what tests.helpers stores as the upload
    assert response.mimetype == "application/pdf"
    assert response.headers["Content-Disposition"].startswith("attachment;")
    assert "Car_Insurance_2026.pdf" in response.headers["Content-Disposition"]
    assert response.headers["Cache-Control"] == "no-store"


def test_it_downloads_under_its_current_name(client):
    user_id = register(client, "dl_renamed")
    record = add_document(user_id, "scan_0042.pdf", TEXT, category="Insurance")
    rename.rename_document(user_id, record["document_id"], "Car policy 2026")
    assert "Car policy 2026.pdf" in _get(client, record["document_id"]).headers["Content-Disposition"]


def test_a_name_in_any_language_survives_the_download(client):
    user_id = register(client, "dl_tamil")
    record = add_document(user_id, "தமிழ் ஆவணம்.pdf", TEXT, category="Other")
    disposition = _get(client, record["document_id"]).headers["Content-Disposition"]
    assert "filename*=UTF-8''" in disposition  # RFC 5987: the browser gets the Tamil name back


def test_only_the_owner_can_download(client):
    owner = register(client, "dl_owner")
    record = add_document(owner, "bill.pdf", TEXT, category="Warranty")
    client.get("/logout")
    register(client, "dl_stranger")
    assert _get(client, record["document_id"]).status_code == 404
    assert _get(client, "no-such-document").status_code == 404


def test_downloading_needs_a_login(client):
    assert client.get("/documents/whatever/download").status_code == 401


def test_a_missing_original_is_reported_not_crashed_on(client):
    user_id = register(client, "dl_missing")
    record = add_document(user_id, "bill.pdf", TEXT, category="Warranty")
    os.remove(os.path.join(file_utils.user_category_dir(user_id, record["category"]), record["stored_name"]))
    response = _get(client, record["document_id"])
    assert response.status_code == 400 and "missing" in response.get_json()["error"]


# --------------------------------------------------------------------------- #
# locked (Private) documents
# --------------------------------------------------------------------------- #

def _private(client, name):
    user_id = register(client, name)
    record = add_document(user_id, "secret.pdf", TEXT, category="Insurance")
    document_manager.make_private(user_id, record["document_id"], "1234")
    return user_id, record["document_id"]


def test_a_locked_document_asks_for_its_password(client):
    _user, doc_id = _private(client, "dl_locked")
    response = _get(client, doc_id)
    assert response.status_code == 403 and response.get_json()["locked"] is True
    assert _post(client, doc_id, "").status_code == 403


def test_the_right_password_downloads_it(client):
    _user, doc_id = _private(client, "dl_right")
    wrong = _post(client, doc_id, "9999")
    assert wrong.status_code == 400 and wrong.get_json()["error"] == "Incorrect password."
    bad = _post(client, doc_id, "12")
    assert bad.status_code == 400 and "4 digits" in bad.get_json()["error"]
    right = _post(client, doc_id, "1234")
    assert right.status_code == 200 and right.data == b"test document"


def test_the_password_unlocks_the_download_only(client):
    _user, doc_id = _private(client, "dl_only")
    assert _post(client, doc_id, "1234").status_code == 200
    assert client.get(f"/documents/{doc_id}/ocr").status_code == 403  # still locked for viewing
    assert _get(client, doc_id).status_code == 403                    # and for the next download


def test_a_document_unlocked_in_this_session_downloads_without_asking(client):
    _user, doc_id = _private(client, "dl_unlocked")
    assert client.post(f"/shared/{doc_id}/unlock", json={"password": "1234"}).status_code == 200
    assert _get(client, doc_id).status_code == 200
    client.get("/documents")  # leaving its pages locks it again
    assert _get(client, doc_id).status_code == 403


def test_wrong_passwords_lock_downloading_out(client):
    _user, doc_id = _private(client, "dl_lockout")
    for _ in range(5):
        _post(client, doc_id, "0000")
    blocked = _post(client, doc_id, "1234")
    assert blocked.status_code == 429 and "Too many incorrect attempts" in blocked.get_json()["error"]


# --------------------------------------------------------------------------- #
# the page
# --------------------------------------------------------------------------- #

def test_my_documents_offers_the_download(client):
    user_id = register(client, "dl_page")
    add_document(user_id, "bill.pdf", TEXT, category="Warranty")
    html = client.get("/documents").get_data(as_text=True)
    assert 'class="dl-pop-item download-btn"' in html and "Download original" in html
    assert 'class="lock-panel download-panel"' in html
