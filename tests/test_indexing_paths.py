"""
The paths that (re-)index a document from its stored OCR text — startup's reindex_all,
_index_document (Recycle-bin restore, note re-index, index_missing_documents), a
category change and a rename — and what they must leave alone:

  - a document's "needs_review" OCR status survives every reindex; only
    "indexing_failed" is cleared, and only when indexing now succeeds;
  - reindex_all with no usable embedding model touches nothing (the old vectors keep
    answering) and the rebuild is retried at the next start;
  - a category change re-embeds the chunks under the new category (it is in every
    chunk's embedded header), with the metadata-only fallback when that fails;
  - creating a note embeds it no more times than before.

The embedding model is a tiny fake that records what it is asked to embed — these
tests are about which texts reach it and when, not about the vectors.
"""

from __future__ import annotations

import hashlib
import json
import os

import pytest

import config
from knowledge import notes
from modules import document_categories, document_manager, embeddings, rename, vector_store
from tests.helpers import add_document
from utils import file_utils

POLICY = "CAR INSURANCE POLICY\nPolicy Number: C-1\nInsured: Rahul Sharma"
SCHEDULE = "SCHEDULE OF PREMIUM\nTotal Premium: Rs 12,400\nValid till 09-Feb-2027"


class _FakeEncoder:
    """Deterministic 8-dimensional vectors; remembers every text it embedded."""

    dimension = 8

    def __init__(self):
        self.texts: list[str] = []
        self.fail = False

    @staticmethod
    def _vector(text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [1.0 + b / 255 for b in digest[:8]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("encoder broken")
        self.texts.extend(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@pytest.fixture()
def vault(vault_dir, monkeypatch):
    encoder = _FakeEncoder()
    monkeypatch.setattr(vector_store, "get_embedding_model", lambda: encoder)
    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: encoder)
    vector_store.reset_cache()                    # this test's own throw-away Chroma
    yield vault_dir, encoder
    vector_store.reset_cache()


def _chunks(user_id: str, document_id: str) -> list[dict]:
    return vector_store.get_document_chunks(user_id, document_id)


def _store_pages(user_id: str, document_id: str, texts: list[str]) -> None:
    """Replaces the document's stored OCR text (as if it had been read differently)."""
    pages = [{"page_number": i, "text": t, "confidence": 0.99} for i, t in enumerate(texts, start=1)]
    with open(file_utils.document_ocr_path(user_id, document_id), "w", encoding="utf-8") as f:
        json.dump({"pages": pages}, f)


# --------------------------------------------------------------------------- #
# ocr_status across reindexing
# --------------------------------------------------------------------------- #

def test_needs_review_survives_indexing_one_document(vault):
    user_id, _ = vault
    record = add_document(user_id, "scan.pdf", POLICY, category="Insurance")
    record = document_manager._update_record(user_id, record["document_id"], ocr_status="needs_review")

    assert document_manager._index_document(user_id, record) > 0
    after = document_manager.get_document(user_id, record["document_id"])
    assert after["ocr_status"] == "needs_review"
    assert after["indexed"] and after["chunk_count"] == len(_chunks(user_id, record["document_id"]))


def test_needs_review_survives_reindex_all(vault):
    user_id, encoder = vault
    record = add_document(user_id, "scan.pdf", POLICY, category="Insurance")
    document_manager._update_record(user_id, record["document_id"], ocr_status="needs_review")
    encoder.texts.clear()

    result = document_manager.reindex_all()
    assert result == {"users": 1, "documents": 1, "chunks": len(encoder.texts)}
    assert document_manager.get_document(user_id, record["document_id"])["ocr_status"] == "needs_review"
    assert vector_store.needs_rebuild() is None


@pytest.mark.parametrize("ocr, expected", [
    (None, "success"),
    ({"status": "ok"}, "success"),
    ({"status": "unreliable"}, "needs_review"),       # what upload would have set, had indexing worked
])
def test_indexing_failed_is_cleared_once_indexing_succeeds(vault, ocr, expected):
    user_id, _ = vault
    record = add_document(user_id, "scan.pdf", POLICY, category="Insurance")
    vector_store.delete_document(user_id, record["document_id"])
    fields = {"ocr_status": "indexing_failed", "indexed": False, "chunk_count": 0} | ({"ocr": ocr} if ocr else {})
    record = document_manager._update_record(user_id, record["document_id"], **fields)

    assert document_manager.index_missing_documents()["documents"] == 1
    after = document_manager.get_document(user_id, record["document_id"])
    assert after["ocr_status"] == expected and after["indexed"] and after["chunk_count"] > 0


def test_indexing_failed_stays_while_indexing_still_fails(vault):
    user_id, encoder = vault
    record = add_document(user_id, "scan.pdf", POLICY, category="Insurance")
    record = document_manager._update_record(user_id, record["document_id"], ocr_status="indexing_failed")
    encoder.fail = True
    assert document_manager._index_document(user_id, record) == 0
    assert document_manager.get_document(user_id, record["document_id"])["ocr_status"] == "indexing_failed"


# --------------------------------------------------------------------------- #
# reindex_all without a usable embedding model
# --------------------------------------------------------------------------- #

def test_reindex_all_without_a_model_touches_nothing_and_is_retried(vault, monkeypatch):
    user_id, _ = vault
    record = add_document(user_id, "scan.pdf", POLICY, category="Insurance", pages=[POLICY, SCHEDULE])
    before = sorted(c["chunk_id"] for c in _chunks(user_id, record["document_id"]))
    monkeypatch.setattr(config, "INDEX_VERSION", config.INDEX_VERSION + 1)       # a rebuild is due
    assert "index version changed" in vector_store.needs_rebuild()

    def broken():
        raise embeddings.EmbeddingUnavailable("BAAI/bge-m3 could not be loaded")
    monkeypatch.setattr(embeddings, "get_embedding_model", broken)
    reset = []
    monkeypatch.setattr(vector_store, "reset_collection", lambda **kw: reset.append(kw))

    result = document_manager.reindex_all()
    assert result == {"users": 0, "documents": 0, "chunks": 0, "error": "BAAI/bge-m3 could not be loaded"}
    assert reset == []
    assert sorted(c["chunk_id"] for c in _chunks(user_id, record["document_id"])) == before
    assert "index version changed" in vector_store.needs_rebuild()             # the next start retries


def test_reindex_all_still_skips_one_bad_document(vault):
    user_id, _ = vault
    good = add_document(user_id, "policy.pdf", POLICY, category="Insurance")
    bad = add_document(user_id, "broken.pdf", SCHEDULE, category="Insurance")
    with open(file_utils.document_ocr_path(user_id, bad["document_id"]), "w", encoding="utf-8") as f:
        f.write("{not json")

    result = document_manager.reindex_all()
    assert result["documents"] == 1 and "error" not in result
    assert _chunks(user_id, good["document_id"]) and not _chunks(user_id, bad["document_id"])
    assert vector_store.needs_rebuild() is None


# --------------------------------------------------------------------------- #
# category change
# --------------------------------------------------------------------------- #

def test_a_category_change_re_embeds_under_the_new_category(vault):
    user_id, encoder = vault
    record = add_document(user_id, "car.pdf", POLICY, category="Insurance", pages=[POLICY, SCHEDULE])
    assert len(_chunks(user_id, record["document_id"])) == 2
    _store_pages(user_id, record["document_id"], [POLICY])         # now re-chunks into fewer chunks
    encoder.texts.clear()

    updated = document_manager.change_category(user_id, record["document_id"], "Warranty")
    assert updated["category"] == "Warranty"
    assert encoder.texts and all(t.startswith("Document: car.pdf | Category: Warranty |") for t in encoder.texts)
    chunks = _chunks(user_id, record["document_id"])
    assert len(chunks) == 1 and {c["category"] for c in chunks} == {"Warranty"}     # no stale chunk left


def test_a_category_change_falls_back_to_the_metadata_when_embedding_fails(vault):
    user_id, encoder = vault
    record = add_document(user_id, "car.pdf", POLICY, category="Insurance", pages=[POLICY, SCHEDULE])
    encoder.fail = True

    updated = document_manager.change_category(user_id, record["document_id"], "Warranty")
    assert updated["category"] == "Warranty"
    chunks = _chunks(user_id, record["document_id"])
    assert len(chunks) == 2 and {c["category"] for c in chunks} == {"Warranty"}


def test_reembed_false_only_rewrites_the_metadata(vault):
    user_id, encoder = vault
    record = add_document(user_id, "car.pdf", POLICY, category="Insurance")
    encoder.texts.clear()

    document_manager.change_category(user_id, record["document_id"], "Warranty", reembed=False)
    assert encoder.texts == []
    assert {c["category"] for c in _chunks(user_id, record["document_id"])} == {"Warranty"}


def test_a_document_that_is_not_indexed_is_not_embedded_on_a_category_change(vault):
    user_id, encoder = vault
    record = add_document(user_id, "car.pdf", POLICY, category="Insurance")
    document_manager._update_record(user_id, record["document_id"], indexed=False)
    encoder.texts.clear()

    assert document_manager.change_category(user_id, record["document_id"], "Warranty")["category"] == "Warranty"
    assert encoder.texts == []


# --------------------------------------------------------------------------- #
# rename and notes
# --------------------------------------------------------------------------- #

def test_rename_still_re_embeds_under_the_new_name(vault):
    user_id, encoder = vault
    record = add_document(user_id, "scan_0042.pdf", POLICY, category="Insurance", pages=[POLICY, SCHEDULE])
    _store_pages(user_id, record["document_id"], [POLICY])
    encoder.texts.clear()

    rename.rename_document(user_id, record["document_id"], "Car policy")
    assert encoder.texts and all(t.startswith("Document: Car policy.pdf | Category: Insurance |")
                                 for t in encoder.texts)
    chunks = _chunks(user_id, record["document_id"])
    assert len(chunks) == 1 and {c["filename"] for c in chunks} == {"Car policy.pdf"}


def test_rename_falls_back_to_the_metadata_when_embedding_fails(vault):
    user_id, encoder = vault
    record = add_document(user_id, "scan_0042.pdf", POLICY, category="Insurance")
    encoder.fail = True

    assert rename.rename_document(user_id, record["document_id"], "Car policy")["filename"] == "Car policy.pdf"
    assert {c["filename"] for c in _chunks(user_id, record["document_id"])} == {"Car policy.pdf"}


def test_a_new_note_is_embedded_as_often_as_before(vault, monkeypatch):
    """Upload embeds it once, then it's re-embedded once under its title in Notes — the
    move into Notes in between must not add a third embedding."""
    user_id, encoder = vault
    calls, moves = [], []
    real_add, real_move = vector_store.add_document_chunks, document_manager.change_category

    def counting_add(*args, **kwargs):
        calls.append(args[3])                      # the category it was embedded under
        return real_add(*args, **kwargs)

    def recording_move(*args, **kwargs):
        moves.append(kwargs)
        return real_move(*args, **kwargs)

    monkeypatch.setattr(vector_store, "add_document_chunks", counting_add)
    monkeypatch.setattr(document_manager, "change_category", recording_move)

    record = notes.create_note(user_id, "My insurance agent is Rahul, phone 9876543210.")
    assert moves == [{"reembed": False}]
    assert len(calls) == 2 and calls[-1] == notes.NOTES_CATEGORY
    assert encoder.texts[-1].startswith(f"Document: {record['filename']} | Category: {notes.NOTES_CATEGORY} |")
    assert {c["category"] for c in _chunks(user_id, record["document_id"])} == {notes.NOTES_CATEGORY}


# --------------------------------------------------------------------------- #
# uploading under a category the user picked
# --------------------------------------------------------------------------- #

class _Upload:
    """What the upload routes hand upload_document: a .filename and a .save()."""

    def __init__(self, text: str, filename: str):
        self.text, self.filename = text, filename

    def save(self, destination: str) -> None:
        with open(destination, "w", encoding="utf-8") as f:
            f.write(self.text)


@pytest.mark.parametrize("picked", ["Warranty", "Tax papers"])        # built-in and custom
def test_an_upload_under_a_picked_category_is_embedded_once_under_it(vault, picked):
    user_id, encoder = vault
    if picked not in document_categories.list_categories(user_id):
        document_categories.add_category(user_id, picked)
    record = document_manager.upload_document(user_id, _Upload(POLICY, "car.txt"), category=picked)

    assert record["category"] == picked and record["indexed"]
    assert len(encoder.texts) == record["chunk_count"]                  # once — no second embedding
    assert all(f"| Category: {picked} |" in text for text in encoder.texts)
    assert {c["category"] for c in _chunks(user_id, record["document_id"])} == {picked}
    stored = os.path.join(file_utils.user_category_dir(user_id, picked), record["stored_name"])
    assert os.path.isfile(stored)


def test_an_unknown_picked_category_is_left_to_the_classifier(vault):
    user_id, encoder = vault
    record = document_manager.upload_document(user_id, _Upload(POLICY, "car.txt"), category="No such category")
    assert record["category"] in document_categories.list_categories(user_id)
    assert record["category"] != "No such category"
    assert all(f"| Category: {record['category']} |" in text for text in encoder.texts)
