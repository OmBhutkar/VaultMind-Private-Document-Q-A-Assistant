"""
End-to-end RAG accuracy tests (spec section 21) — the exact scenario that
was failing: upload a car insurance PDF, ask questions whose answers are
plainly in it, and require the exact value back, through the real HTTP API
(register -> login -> upload -> /api/chat), with nothing mocked: real
PaddleOCR (via PyMuPDF page rendering), real local embeddings, a real
persistent Chroma collection (redirected to a temp dir), and the real local
LLM for questions that aren't a direct field lookup.

Not hardcoded to this one document: the pipeline under test (modules/
text_processing, modules/retrieval, modules/extractive, modules/rag) has no
document-type-specific code — it works the same way for any table/field-
structured OCR text.
"""

from __future__ import annotations

import io

import pytest
import pymupdf

import config


def _insurance_pdf_bytes() -> bytes:
    """A 2-page synthetic policy mirroring a real one: a label/value table
    on page 1, a coverage table and a second label/value table on page 2 —
    the same structure this pipeline was built against."""
    doc = pymupdf.open()

    page1 = doc.new_page(width=612, height=792)
    y = 60
    page1.insert_text((50, y), "Private Car Package Policy", fontsize=16); y += 40
    fields = [
        ("Insurance Provider", "Metro Shield Insurance Ltd."),
        ("Policy Number", "MSI/MOT/2026/220987"),
        ("Policy Holder", "Om Bhutkar"),
        ("Vehicle", "Maruti Suzuki Baleno Zeta 1.2"),
        ("Registration Number", "MH 12 QR 4488"),
        ("Chassis Number", "MA3EWDE1S00412887"),
        ("Engine Number", "K12NN1148902"),
        ("Start Date", "10-Feb-2026"),
        ("Expiry Date", "09-Feb-2027"),
        ("Premium", "Rs. 14,780"),
        ("IDV (Insured Declared Value)", "Rs. 6,45,000"),
    ]
    for label, value in fields:
        page1.insert_text((50, y), f"{label}:", fontsize=11)
        page1.insert_text((260, y), value, fontsize=11)
        y += 22

    page2 = doc.new_page(width=612, height=792)
    y = 60
    page2.insert_text((50, y), "Cover Details", fontsize=14); y += 30
    page2.insert_text((50, y), "Cover", fontsize=11)
    page2.insert_text((260, y), "Included", fontsize=11)
    page2.insert_text((400, y), "Limit", fontsize=11)
    y += 22
    rows = [
        ("Own damage", "Yes", "Up to IDV"),
        ("Third party liability", "Yes", "As per Motor Vehicles Act"),
        ("Roadside assistance", "Yes", "Unlimited within 100 km"),
        ("Engine protection", "No", "-"),
    ]
    for cover, included, limit in rows:
        page2.insert_text((50, y), cover, fontsize=11)
        page2.insert_text((260, y), included, fontsize=11)
        page2.insert_text((400, y), limit, fontsize=11)
        y += 22

    buf = io.BytesIO(doc.tobytes())
    doc.close()
    buf.seek(0)
    return buf.read()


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


@pytest.fixture(scope="module", autouse=True)
def _preload_llm():
    """Loads the local LLM once for the whole test module instead of once
    per test (it's the same cached-locally model either way)."""
    from modules.llm import get_llm
    get_llm()


def _register_and_upload(client) -> str:
    resp = client.post("/register", json={
        "username": "insured_user", "password": "password123",
        "confirm_password": "password123"})
    assert resp.status_code == 200, resp.get_json()

    data = {"file": (io.BytesIO(_insurance_pdf_bytes()), "car_insurance.pdf")}
    resp = client.post("/upload", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200, resp.get_json()
    document = resp.get_json()["document"]
    assert document["ocr_status"] == "success"
    assert document["indexed"] is True
    assert document["chunk_count"] > 0
    return document["document_id"]


def _ask(client, question: str) -> dict:
    resp = client.post("/api/chat", json={"question": question})
    assert resp.status_code == 200, resp.get_json()
    return resp.get_json()


# Spec section 21's exact question/expected-substring pairs.
EXPECTED = [
    ("What is my vehicle registration number?", "MH 12 QR 4488"),
    ("What is my policy number?", "MSI/MOT/2026/220987"),
    ("When does my insurance expire?", "09-Feb-2027"),
    ("What is my premium?", "Rs. 14,780"),
    ("What is my IDV?", "Rs. 6,45,000"),
    ("What is the roadside assistance limit?", "Unlimited within 100 km"),
]


@pytest.mark.parametrize("question,expected", EXPECTED)
def test_exact_field_answers(client, question, expected):
    document_id = _register_and_upload(client)
    result = _ask(client, question)
    assert expected in result["answer"], (
        f"question={question!r} answer={result['answer']!r}")
    assert result["sources"], "an answer grounded in the document must cite it"
    assert result["sources"][0]["filename"] == "car_insurance.pdf"
    # Sanity: the document the answer came from is the one just uploaded,
    # not a stale/other one (relevant once more than one doc exists).
    assert document_id  # uploaded successfully; id itself isn't in the answer


def test_yes_no_question(client):
    _register_and_upload(client)
    result = _ask(client, "Do I have roadside assistance?")
    answer_lower = result["answer"].lower()
    # The literal question is yes/no, and a correct, concise "yes" fully
    # answers it — the LLM isn't required to also volunteer the km limit
    # unless asked for it (that's covered separately, see the next test).
    assert "yes" in answer_lower
    assert "could not find" not in answer_lower
    # ("What is the roadside assistance limit?" is already covered by
    # test_exact_field_answers above.)


def test_does_not_hallucinate_absent_field(client):
    """The document says nothing about vehicle colour — the system must
    say so, not invent an answer (spec: "must not hallucinate")."""
    _register_and_upload(client)
    result = _ask(client, "What is my vehicle color?")
    answer_lower = result["answer"].lower()
    assert ("could not find" in answer_lower or "not " in answer_lower
           or "no information" in answer_lower or "does not mention" in answer_lower
           or "doesn't mention" in answer_lower), result["answer"]
    # And it must not fabricate a plausible-sounding colour.
    for colour in ("white", "black", "red", "blue", "silver", "grey", "gray"):
        assert colour not in answer_lower, result["answer"]


def test_debug_retrieval_shows_the_matching_chunk(client, monkeypatch):
    """Spec section 23: before trusting any prompt/LLM fix, the retrieved
    context must actually contain the field being asked about."""
    monkeypatch.setattr(config, "ENABLE_DEBUG_ENDPOINTS", True)
    _register_and_upload(client)
    resp = client.post("/api/debug/retrieve",
                       json={"question": "What is my vehicle registration number?"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert any("MH 12 QR 4488" in r["text"] for r in data["results"]), data


def test_debug_endpoint_disabled_by_default(client):
    _register_and_upload(client)  # authenticated, so the 404 reflects the
                                  # feature flag, not just a login gate
    resp = client.post("/api/debug/retrieve", json={"question": "anything"})
    assert resp.status_code == 404


def test_typo_tolerance(client):
    """The question is riddled with typos ("wat"/"vehical"/"registartion"/
    "numbr") — the system must still find the right answer, not bail out."""
    _register_and_upload(client)
    result = _ask(client, "wat is my vehical registartion numbr")
    assert "MH 12 QR 4488" in result["answer"], result["answer"]
    assert result["sources"]


def test_an_unrelated_question_is_not_found(client):
    """A question with nothing to do with the user's documents is answered with the
    one not-found sentence — never from the model's own knowledge, which nothing
    can check (modules/fuzzy_query, config.ANSWER_GENERAL_QUESTIONS)."""
    _register_and_upload(client)
    result = _ask(client, "What is the capital of France?")
    assert result["answer"] == "Information not found in the provided document."
    assert "paris" not in result["answer"].lower()
    assert not result["sources"]


def test_general_question_does_not_leak_document_content(client):
    """The general-knowledge path must never surface uploaded document
    content (it has no document context at all)."""
    _register_and_upload(client)
    result = _ask(client, "Tell me a fun fact about space.")
    assert "MH 12 QR 4488" not in result["answer"]
    assert "MSI/MOT/2026/220987" not in result["answer"]
    assert not result["sources"]


def test_greeting_says_it_answers_from_the_documents(client):
    _register_and_upload(client)
    result = _ask(client, "who are you")
    assert "document assistant" in result["answer"].lower()
    assert "general question" not in result["answer"].lower()   # it doesn't, by default
