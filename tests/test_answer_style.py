"""
Structured, scannable answers: every model prompt asks for bullets / numbered steps /
tables instead of long paragraphs, with **bold** around key values; "**bold**" survives
cleaning (modules/rag._strip_markdown), is drawn bold in the chat PDF
(pdf_export/chat_pdf._markup), and never reaches the translator as markers.
"""

from __future__ import annotations

import pytest

from modules import dual_llm, rag, translation
from pdf_export import chat_pdf


@pytest.mark.parametrize("prompt", [rag.SYSTEM_PROMPT, rag.GENERAL_SYSTEM_PROMPT, dual_llm.VERIFY_SYSTEM_PROMPT])
def test_every_answer_prompt_asks_for_a_structured_answer(prompt):
    assert "never one long paragraph" in prompt
    assert '"- " bullet points' in prompt and "numbered points" in prompt
    assert "**bold**" in prompt
    assert "Plain text only" not in prompt


def test_the_summary_prompt_keeps_bullets_and_allows_bold():
    assert "point-wise bulleted list" in rag.SUMMARY_SYSTEM_PROMPT
    assert "**bold**" in rag.SUMMARY_SYSTEM_PROMPT
    assert "Do not use **bold**" not in rag.SUMMARY_SYSTEM_PROMPT


def test_the_grounding_rules_are_unchanged():
    """Only the FORMAT rule changed — every accuracy rule is still there."""
    for rule in ("using ONLY the DOCUMENT CONTEXT", "Copy identifiers, numbers, names, amounts and dates exactly",
                 "I could not find this information in your uploaded documents.", "Never guess or use outside knowledge"):
        assert rule in rag.SYSTEM_PROMPT


@pytest.mark.parametrize("raw, expected", [
    ("- **Policy No.**: 4521\n- **Premium**: Rs. 12,500", "- **Policy No.**: 4521\n- **Premium**: Rs. 12,500"),
    ("### Key points\n* **Due**: 09-Feb-2027", "Key points\n- **Due**: 09-Feb-2027"),
    ("1. Pay the premium.\n2. Renew by **09-Feb-2027**.", "1. Pay the premium.\n2. Renew by **09-Feb-2027**."),
])
def test_cleaning_keeps_structure_and_bold(raw, expected):
    assert rag._clean_llm_answer(raw) == expected


def test_the_chat_pdf_draws_bold_and_escapes_the_rest():
    assert chat_pdf._markup("Total: **Rs. 6,231** & <tax>") == "Total: <b>Rs. 6,231</b> &amp; &lt;tax&gt;"
    assert chat_pdf._markup("cut **mid span") == "cut mid span"


def test_the_chat_pdf_builds_with_bold_answers(vault_dir):
    pdf = chat_pdf.build(vault_dir, [
        {"role": "user", "text": "What is due?", "timestamp": "2026-10-15T10:00:00"},
        {"role": "assistant", "text": "- **Premium**: Rs. 12,500\n- **Due**: 09-Feb-2027",
         "timestamp": "2026-10-15T10:00:05"},
    ])
    assert pdf.getvalue().startswith(b"%PDF")


CLAIM_CHUNKS = [{"filename": "star_health.pdf", "category": "Insurance", "text":
                 "Claim process: Inform the insurer within 24 hours of hospitalisation, "
                 "submit the claim form and bills within 30 days."}]


def test_a_correct_numbered_answer_is_grounded():
    """The real model's answer that was wrongly rejected: its "2." was taken for a
    number the document doesn't have, "follow these steps" for invented words."""
    from modules import grounding
    answer = ("To make a claim, follow these steps:\n\n1. Inform the insurer within **24 hours** of "
              "hospitalisation.\n2. Submit the claim form and bills within **30 days**.")
    grounded, details = grounding.check(answer, "How do I make a claim?", CLAIM_CHUNKS)
    assert grounded, details


def test_an_invented_number_inside_a_list_is_still_caught():
    from modules import grounding
    answer = "1. Inform the insurer within 48 hours.\n2. Submit the bills within 30 days."
    grounded, details = grounding.check(answer, "How do I make a claim?", CLAIM_CHUNKS)
    assert not grounded and details["missing_numbers"] == [48]


def test_list_numbering_is_not_a_fact_when_two_models_are_compared():
    a = "1. Inform the insurer within 24 hours.\n2. Submit within 30 days."
    b = "- Inform the insurer within 24 hours.\n- Submit within 30 days."
    assert dual_llm.conflicts(a, b, "How do I make a claim?", CLAIM_CHUNKS) == []


def test_the_translator_never_sees_bold_markers(monkeypatch):
    seen = []

    def fake_from_english(text, language):
        seen.append(text)
        return "हिंदी: " + text
    monkeypatch.setattr(translation, "from_english", fake_from_english)
    monkeypatch.setattr(translation, "indian_language", lambda text: "Hindi")
    result = {"answer": "- **Premium**: Rs. 12,500", "method": "llm", "sources": []}
    out = rag._localise(result, "प्रीमियम कितना है?", {"indian": True})
    assert seen == ["- Premium: Rs. 12,500"]
    assert out["answer"] == "हिंदी: - Premium: Rs. 12,500"
    assert out["answer_en"] == "- **Premium**: Rs. 12,500"     # the English original keeps its bold
