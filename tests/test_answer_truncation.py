"""
An answer the model was still writing when it hit the token limit must not be shown
as a fragment — and a COMPLETE answer must never lose its last line to the same rule
(modules/llm.Generated.truncated, modules/rag._trim_incomplete_tail).
"""

from __future__ import annotations

import pytest

from modules import llm, rag
from tests.helpers import add_document, register

RESUME = """Om Bhutkar - AI/ML Engineer
Education: MIT Academy of Engineering, Alandi, Pune (2022-2026)
Certifications:
Oracle Certified Generative AI Certified Professional
AWS Certified Cloud Practitioner
NPTEL Cloud Computing - Silver Medalist"""


class FakeLLM:
    """Returns exactly what it is told to, with the truncation flag of a real backend."""

    name = "fake"

    def __init__(self, text: str, truncated: bool = False):
        self.generated = llm.Generated(text, truncated=truncated)

    def generate(self, system_prompt, user_prompt, max_new_tokens=None):
        return self.generated


# --------------------------------------------------------------------------- #
# Generated: a str that also knows it was cut off
# --------------------------------------------------------------------------- #

def test_generated_is_an_ordinary_string():
    generated = llm.Generated("The fee is Rs. 5,000.", truncated=True)
    assert isinstance(generated, str)
    assert generated == "The fee is Rs. 5,000."
    assert generated.split()[-1] == "5,000."
    assert generated.truncated is True


def test_generated_defaults_to_finished():
    assert llm.Generated("done.").truncated is False
    assert getattr("a plain string", "truncated", False) is False


# --------------------------------------------------------------------------- #
# _trim_incomplete_tail
# --------------------------------------------------------------------------- #

def test_a_cut_off_last_bullet_is_dropped():
    answer = ("- Invoice No.: SAC/2026-27/0742\n"
              "- Invoice Date: 28-Sep-2026\n"
              "- Grand Tot")
    assert rag._trim_incomplete_tail(answer) == ("- Invoice No.: SAC/2026-27/0742\n"
                                                 "- Invoice Date: 28-Sep-2026")


def test_a_cut_off_sentence_is_dropped():
    answer = ("The service was carried out on 28-Sep-2026.\n"
              "The customer complained of a rattling noise from the front left")
    assert rag._trim_incomplete_tail(answer) == "The service was carried out on 28-Sep-2026."


@pytest.mark.parametrize("ending", [
    "- The vehicle was delivered the same day.",      # full stop
    "- Is the policy still active?",                   # question mark
    "- Loyalty Discount (2nd service)",                # closing bracket
    "- Brake pads: 70%",                               # percentage
    '- Amount in words: "Six Thousand"',               # closing quote
])
def test_a_line_that_ends_like_a_finished_one_is_kept(ending):
    answer = f"- Invoice No.: SAC/2026-27/0742\n{ending}"
    assert rag._trim_incomplete_tail(answer) == answer


def test_a_heading_with_nothing_under_it_is_dropped():
    """A trailing "Certifications:" is a heading whose list never got written."""
    answer = "- Om Bhutkar is an AI/ML Engineer.\n- Certifications:"
    assert rag._trim_incomplete_tail(answer) == "- Om Bhutkar is an AI/ML Engineer."


def test_half_a_sentence_beats_no_answer_at_all():
    """Nothing is dropped when the fragment is the whole answer."""
    assert rag._trim_incomplete_tail("The registration number is MH 12") == "The registration number is MH 12"
    assert rag._trim_incomplete_tail("") == ""


# --------------------------------------------------------------------------- #
# _clean_llm_answer: only a truncated generation is trimmed
# --------------------------------------------------------------------------- #

def test_a_finished_answer_keeps_its_last_line_without_punctuation():
    """THE regression this guards: a complete answer often ends on a bare value."""
    raw = llm.Generated("Policy number: HSP-2024-88213\nRegistration No.: MH 12 GT 7734")
    assert rag._clean_llm_answer(raw) == "Policy number: HSP-2024-88213\nRegistration No.: MH 12 GT 7734"


def test_the_same_text_is_trimmed_when_it_was_cut_off():
    text = "Policy number: HSP-2024-88213\nRegistration No.: MH 12 GT"
    assert rag._clean_llm_answer(llm.Generated(text, truncated=True)) == "Policy number: HSP-2024-88213"


def test_a_plain_string_is_never_trimmed():
    """Whatever else calls the cleaner (tests, other backends) keeps its behaviour."""
    assert rag._clean_llm_answer("Line one\nLine two") == "Line one\nLine two"


def test_markdown_is_normalised_before_the_tail_is_judged():
    """"**bold**" survives (the chat UI renders it, static/js/chat.js inlineNodes) —
    only headings/"*"-or-"•" bullets/italics/an unmatched trailing "**" are touched."""
    raw = llm.Generated("### Summary\n* Engine oil replaced.\n* Air filter inspect", truncated=True)
    assert rag._clean_llm_answer(raw) == "Summary\n- Engine oil replaced."


def test_bold_spans_are_kept_not_stripped():
    assert rag._clean_llm_answer("**Grand Total**: Rs. 6,231.00") == "**Grand Total**: Rs. 6,231.00"
    assert rag._clean_llm_answer("__Grand Total__: Rs. 6,231.00") == "**Grand Total**: Rs. 6,231.00"


def test_an_unmatched_trailing_bold_marker_from_truncation_is_dropped():
    """The model opened a bold span right before running into the token limit — the
    marker itself (never closed, so the UI could never render it as bold anyway) is
    dropped; the value after it is real content and is kept, same as any other
    one-line answer with no complete sentence in it (see the test below)."""
    raw = llm.Generated("The policy number is **4521", truncated=True)
    assert rag._clean_llm_answer(raw) == "The policy number is 4521"


# --------------------------------------------------------------------------- #
# through the real answering pipeline
# --------------------------------------------------------------------------- #

def test_a_truncated_summary_ends_on_a_complete_bullet(client, monkeypatch):
    user_id = register(client, "trunc_summary")
    add_document(user_id, "Om_Bhutkar_Resume_1.pdf", RESUME, category="Education")
    monkeypatch.setattr(rag, "get_llm", lambda: FakeLLM(
        "- Om Bhutkar is an AI/ML Engineer.\n"
        "- Education: MIT Academy of Engineering, Alandi, Pune (2022-2026)\n"
        "- Certifications: Oracle Certified Generative AI Cert",
        truncated=True))

    result = rag.answer_question(user_id, "summarize Om_Bhutkar_Resume_1.pdf")

    assert result["method"] == "summary"
    assert result["answer"].endswith("(2022-2026)")
    assert "Generative AI Cert" not in result["answer"]


def test_a_complete_summary_is_left_alone(client, monkeypatch):
    user_id = register(client, "whole_summary")
    add_document(user_id, "Om_Bhutkar_Resume_1.pdf", RESUME, category="Education")
    whole = ("- Om Bhutkar is an AI/ML Engineer.\n"
             "- Education: MIT Academy of Engineering, Alandi, Pune (2022-2026)\n"
             "- Certifications: AWS Certified Cloud Practitioner")
    monkeypatch.setattr(rag, "get_llm", lambda: FakeLLM(whole))

    result = rag.answer_question(user_id, "summarize Om_Bhutkar_Resume_1.pdf")

    # Nothing trimmed — every line is there; only the bullets are drawn as "•" now
    # (modules/answer_format).
    assert result["answer"] == whole.replace("- ", "• ")


def test_a_truncated_field_answer_is_trimmed_too(client, monkeypatch):
    """Not just summaries: every LLM path goes through _clean_llm_answer."""
    user_id = register(client, "trunc_field")
    add_document(user_id, "service_bill.pdf",
                 "Sharma Auto Care\nInvoice No.: SAC/2026-27/0742\n"
                 "The front brake pads are at 70% life and should be inspected again.",
                 category="Warranty")
    monkeypatch.setattr(rag, "get_llm", lambda: FakeLLM(
        "The invoice number is SAC/2026-27/0742.\nThe front brake pads are at 70% life and should be ins",
        truncated=True))

    result = rag.answer_question(user_id, "what does the bill say about the brake pads")

    assert not result["answer"].endswith("ins")


# --- no answer ends on an empty heading or half a sentence ---------------------------

def test_a_heading_left_at_the_end_is_dropped_even_when_not_cut_off():
    raw = llm.Generated("• Key Priorities:\n  • Education & Training.\n\nICAO's Global Aviation Education Plan (GAEP):",
                        truncated=False)
    assert rag._clean_llm_answer(raw) == "- Key Priorities:\n  - Education & Training."   # "•" -> "-" as always


def test_a_cut_off_bullet_and_the_heading_above_it_are_both_dropped():
    raw = llm.Generated("- Fee: Rs 5,000.\nNext steps:\n- Submit the form befo", truncated=True)
    assert rag._clean_llm_answer(raw) == "- Fee: Rs 5,000."


def test_one_cut_off_paragraph_ends_on_its_last_complete_sentence():
    raw = llm.Generated("The policy No. 4521 covers fire. The premium is Rs. 500 and it is paid by", truncated=True)
    assert rag._clean_llm_answer(raw) == "The policy No. 4521 covers fire."


@pytest.mark.parametrize("text", ["Registration No.: MH 12 GT 7734", "The premium is paid by", "Name:"])
def test_a_one_line_answer_without_a_complete_sentence_is_kept(text):
    assert rag._clean_llm_answer(llm.Generated(text, truncated=True)) == text


@pytest.mark.parametrize("question, long", [
    ("Describe the proposed actions under Draft Conclusion 2025/2", True),
    ("Explain the four key focus areas of the NGAP programme", True),
    ("List all the deadlines", True),
    ("what is my policy number", False),
    ("who is the policy holder", False),
])
def test_long_form_questions_get_room_for_a_long_answer(question, long):
    class Model:
        name = "m"

        def generate(self, system_prompt, user_prompt, max_new_tokens=None):
            return max_new_tokens

    answering = rag._with_answer_budget(Model(), question)
    assert answering.name == "m"
    assert answering.generate("s", "u") == (rag.config.LLM_LONG_MAX_NEW_TOKENS if long else None)
