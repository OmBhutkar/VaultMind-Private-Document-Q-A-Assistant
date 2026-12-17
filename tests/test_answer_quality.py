"""
Answer-quality safeguards and indexing robustness.

  - the extractive fallback quotes a prose line verbatim when there's no
    structured field to answer from — and still says "not found" when the
    text only half-matches the question
  - a generated summary loses any line with a number/date that isn't in the
    document; the verbatim fallback summary only ever uses the document's
    own words
  - legacy records normalise to Public unless actually password-protected
  - index_missing_documents() re-indexes a document missing from the vector
    store (e.g. its indexing failed at upload)

Most of these are pure functions and run in milliseconds; the last one uses
the real upload/OCR/embedding pipeline with config's storage paths
monkeypatched to a temp directory, like tests/test_isolation.py.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw, ImageFont

import config
from modules import document_manager, extractive, rag


def _chunk(text: str, category: str = "Other", filename: str = "doc.pdf") -> dict:
    return {"text": text, "category": category, "filename": filename, "page_number": 1,
            "document_id": "doc1", "chunk_id": "doc1_001"}


# --------------------------------------------------------------------------- #
# Verbatim-quote fallback
# --------------------------------------------------------------------------- #

def test_fallback_quotes_the_matching_prose_line_verbatim():
    chunk = _chunk("Dear customer,\n"
                   "Refunds are processed within 7 working days as per our refund policy.\n"
                   "Thank you for shopping with us.")
    answer, used = extractive.fallback_answer("What is the refund policy?", [chunk])
    assert "Refunds are processed within 7 working days as per our refund policy." in answer
    assert used == [chunk]


def test_fallback_does_not_quote_a_line_that_only_half_matches():
    chunk = _chunk("Vehicle: Maruti Suzuki Baleno Zeta 1.2\nPolicy Number: MSI/MOT/2026/220987",
                   category="Insurance")
    answer, used = extractive.fallback_answer("What is my vehicle color?", [chunk])
    assert answer == extractive.NOT_FOUND_MESSAGE
    assert used == []


# --------------------------------------------------------------------------- #
# Choosing between two documents with the same field
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("question,health,car", [
    ("What is my health insurance policy number?",
     "Health Insurance Policy\nPolicy Number: HI-2026-7788", "Car Insurance Policy\nPolicy Number: VH-2025-4411"),
    ("मेरी स्वास्थ्य बीमा पॉलिसी संख्या क्या है?",
     "स्वास्थ्य बीमा पॉलिसी\nपॉलिसी संख्या: HI-2026-7788", "वाहन बीमा पॉलिसी\nपॉलिसी संख्या: VH-2025-4411"),
])
def test_a_word_only_one_document_contains_picks_that_document(question, health, car):
    """Both policies have a "Policy Number" field; only the health policy's
    text says "health" — so that one is the answer, not a list of both."""
    chunks = [dict(_chunk(car, category="Insurance"), document_id="car", filename="car.pdf"),
              dict(_chunk(health, category="Insurance"), document_id="health", filename="health.pdf")]
    answer, used = extractive.direct_answer(question, chunks)
    assert "HI-2026-7788" in answer and "VH-2025-4411" not in answer
    assert used[0]["document_id"] == "health"


def test_same_field_in_two_documents_with_nothing_to_tell_them_apart_lists_both():
    chunks = [dict(_chunk("Policy Number: HI-2026-7788", category="Insurance"), document_id="a", filename="a.pdf"),
              dict(_chunk("Policy Number: VH-2025-4411", category="Insurance"), document_id="b", filename="b.pdf")]
    answer, _ = extractive.direct_answer("What is my policy number?", chunks)
    assert "HI-2026-7788" in answer and "VH-2025-4411" in answer


# --------------------------------------------------------------------------- #
# Summary safeguards
# --------------------------------------------------------------------------- #

def test_summary_drops_lines_with_invented_numbers_or_dates():
    chunk = _chunk("Premium: Rs. 14,780\nPolicy Holder: Om Bhutkar\nExpiry Date: 09-Feb-2027",
                   category="Insurance", filename="policy.pdf")
    summary = ("policy.pdf (Insurance):\n"
               "- Premium is Rs. 15,000\n"                 # wrong amount
               "- Policy holder is Om Bhutkar\n"
               "- Expires on February 9, 2027")            # reformatted date
    kept = rag._drop_unsupported_lines(summary, [chunk])
    assert "15,000" not in kept
    assert "February" not in kept
    assert "Om Bhutkar" in kept


def test_extractive_summary_uses_only_the_documents_own_words():
    chunk = _chunk("Premium: Rs. 14,780\nPolicy Holder: Om Bhutkar",
                   category="Insurance", filename="policy.pdf")
    summary, used = rag._extractive_summary({"doc1": [chunk]}, ["doc1"])
    assert summary.startswith("policy.pdf (Insurance):")
    assert "- Premium: Rs. 14,780" in summary
    assert "- Policy Holder: Om Bhutkar" in summary
    assert used == [chunk]


# --------------------------------------------------------------------------- #
# Record normalisation
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("record,expected", [
    ({}, ("public", False)),
    ({"visibility": "private", "auth_enabled": False}, ("public", False)),
    ({"visibility": "private", "auth_enabled": True}, ("private", True)),
    ({"visibility": "public", "auth_enabled": False}, ("public", False)),
])
def test_records_are_public_unless_password_protected(record, expected):
    normalized = document_manager._normalize(dict(record))
    assert (normalized["visibility"], normalized["auth_enabled"]) == expected


# --------------------------------------------------------------------------- #
# Indexing robustness
# --------------------------------------------------------------------------- #

def _sample_image_bytes(lines: list[str]) -> bytes:
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 30)
    except Exception:
        font = ImageFont.load_default()
    image = Image.new("RGB", (900, 80 + 50 * len(lines)), "white")
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.text((30, 30 + i * 50), line, fill="black", font=font)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr(config, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(config, "USERS_DIR", str(data_dir / "users"))
    monkeypatch.setattr(config, "CHROMA_DIR", str(data_dir / "chroma"))
    monkeypatch.setattr(config, "USERS_XLSX", str(tmp_path / "users.xlsx"))
    monkeypatch.setattr(config, "DOCUMENT_OWNERS_PATH", str(data_dir / "document_owners.json"))
    config.ensure_directories()

    from modules import vector_store
    vector_store.reset_cache()

    import app as app_module
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as test_client:
        yield test_client


def test_index_missing_documents_reindexes_a_document_missing_from_the_index(client):
    from modules import vector_store

    client.post("/register", json={"username": "gina", "password": "password123",
                                   "confirm_password": "password123"})
    data = {"file": (io.BytesIO(_sample_image_bytes(["Policy Number: HEAL001"])), "heal.png")}
    doc = client.post("/upload", data=data, content_type="multipart/form-data").get_json()["document"]
    owner_id = document_manager.find_owner(doc["document_id"])

    vector_store.delete_document(owner_id, doc["document_id"])  # e.g. indexing failed at upload
    assert vector_store.count_document_chunks(owner_id, doc["document_id"]) == 0

    result = document_manager.index_missing_documents()
    assert result["documents"] == 1
    assert vector_store.count_document_chunks(owner_id, doc["document_id"]) > 0

    resp = client.post("/api/chat", json={"question": "What is my policy number?"})
    assert "HEAL001" in resp.get_json()["answer"]
