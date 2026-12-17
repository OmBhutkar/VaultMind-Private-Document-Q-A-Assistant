"""
Uploading the exact same file again is caught BEFORE any OCR runs (modules/
duplicate_detect): the upload answers 409 with the original's name and date, and goes
through only when the user says "upload it anyway". Only the user's own documents count.
"""

from __future__ import annotations

import io
import os

from modules import document_manager, duplicate_detect
from tests.helpers import add_document, register

NOTE = ("Sharma Auto Care service note\nInvoice No.: SAC/2026-27/0742\n"
        "Grand Total: 6,231.00\nNext service due on 28-Mar-2027.\n").encode()


def _upload(client, data=NOTE, name="service_note.txt", **fields):
    form = {"file": (io.BytesIO(data), name), **fields}
    return client.post("/upload", data=form, content_type="multipart/form-data")


# --------------------------------------------------------------------------- #
# hashing
# --------------------------------------------------------------------------- #

def test_a_file_and_its_upload_stream_hash_the_same(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(b"x" * 3_000_000)  # more than one read block
    stream = io.BytesIO(b"x" * 3_000_000)
    assert duplicate_detect.file_hash(str(path)) == duplicate_detect.stream_hash(stream)
    assert stream.tell() == 0  # rewound, so it can still be saved


def test_different_bytes_hash_differently(tmp_path):
    one, two = tmp_path / "1", tmp_path / "2"
    one.write_bytes(b"policy 1")
    two.write_bytes(b"policy 2")
    assert duplicate_detect.file_hash(str(one)) != duplicate_detect.file_hash(str(two))


# --------------------------------------------------------------------------- #
# the upload route
# --------------------------------------------------------------------------- #

def test_the_same_file_twice_is_refused_with_the_originals_name_and_date(client):
    user_id = register(client, "dup_user")
    first = _upload(client)
    assert first.status_code == 200, first.get_json()
    original = first.get_json()["document"]
    assert original["file_hash"] == duplicate_detect.stream_hash(io.BytesIO(NOTE))

    again = _upload(client, name="renamed copy.txt")  # same bytes, other name: still the same file
    assert again.status_code == 409
    body = again.get_json()
    assert body["success"] is False
    assert body["duplicate"]["document_id"] == original["document_id"]
    assert body["duplicate"]["filename"] == "service_note.txt"
    message = body["duplicate"]["message"]
    assert message.startswith("You already uploaded this file on ") and '"service_note.txt"' in message
    assert body["error"] == message
    assert len(document_manager.list_documents(user_id)) == 1  # nothing stored, nothing OCR'd


def test_upload_anyway_stores_a_second_copy(client):
    user_id = register(client, "dup_anyway")
    assert _upload(client).status_code == 200
    again = _upload(client, allow_duplicate="1")
    assert again.status_code == 200, again.get_json()
    assert len(document_manager.list_documents(user_id)) == 2


def test_a_different_file_is_not_a_duplicate(client):
    register(client, "dup_other")
    assert _upload(client).status_code == 200
    assert _upload(client, data=NOTE + b"Paid in full.\n").status_code == 200


def test_the_background_upload_is_refused_too(client):
    user_id = register(client, "dup_async")
    assert _upload(client).status_code == 200
    again = _upload(client, **{"async": "1"})
    assert again.status_code == 409 and "job_id" not in again.get_json()
    assert len(document_manager.list_documents(user_id)) == 1


def test_another_users_identical_file_is_none_of_their_business(client):
    register(client, "dup_alice")
    assert _upload(client).status_code == 200
    client.get("/logout")
    register(client, "dup_bob")
    assert _upload(client).status_code == 200


def test_a_private_document_counts_too(client):
    user_id = register(client, "dup_private")
    original = _upload(client).get_json()["document"]
    document_manager.make_private(user_id, original["document_id"], "1234")
    assert _upload(client).status_code == 409


def test_deleting_the_original_allows_the_upload_again(client):
    user_id = register(client, "dup_deleted")
    original = _upload(client).get_json()["document"]
    assert document_manager.delete_document(user_id, original["document_id"])
    assert _upload(client).status_code == 200


# --------------------------------------------------------------------------- #
# documents uploaded before hashes were kept
# --------------------------------------------------------------------------- #

def test_an_older_document_is_hashed_from_its_stored_file_once(client):
    user_id = register(client, "dup_backfill")
    record = add_document(user_id, "old_scan.pdf", "Policy Number: HSP-2024-88213")  # stores b"test document"
    assert "file_hash" not in record

    found = duplicate_detect.check(user_id, duplicate_detect.stream_hash(io.BytesIO(b"test document")))
    assert found["document_id"] == record["document_id"]
    assert document_manager.get_document(user_id, record["document_id"])["file_hash"]  # saved for next time


def test_an_older_document_whose_file_is_gone_is_skipped(client):
    user_id = register(client, "dup_gone")
    record = add_document(user_id, "old_scan.pdf", "Policy Number: HSP-2024-88213")
    from utils import file_utils
    os.remove(os.path.join(file_utils.user_category_dir(user_id, record["category"]), record["stored_name"]))
    assert duplicate_detect.check(user_id, duplicate_detect.stream_hash(io.BytesIO(b"test document"))) is None


def test_the_earliest_copy_is_the_one_named(client):
    user_id = register(client, "dup_earliest")
    first = add_document(user_id, "first.pdf", "one")
    add_document(user_id, "second.pdf", "two")  # the helper stores the same bytes for both
    document_manager._update_record(user_id, first["document_id"], uploaded_at="2026-10-03T04:30:00+00:00")
    found = duplicate_detect.check(user_id, duplicate_detect.stream_hash(io.BytesIO(b"test document")))
    assert found["filename"] == "first.pdf"
    assert "on 3 Oct 2026" in found["message"]
