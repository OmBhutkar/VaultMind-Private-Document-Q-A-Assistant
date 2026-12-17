"""
Answer layout (modules/answer_format): numbered points for steps / actions / reasons /
an order, bullets for facts, a plain paragraph for a short answer — and never a word,
name, date or number added, dropped or changed.
"""

from __future__ import annotations

import re
from collections import Counter

import pytest

from modules import rag
from modules.answer_format import format_answer
from tests.helpers import add_document, register


def _words(text: str) -> Counter:
    """The words of a text, ignoring list markers, the punctuation around list items
    and the case of a first letter — what formatting may change."""
    text = re.sub(r"(?m)^\s*(?:[-*•–]|\d{1,2}[.)]|\(\d{1,2}\))\s+", " ", text)
    text = re.sub(r"\(\d{1,2}\)", " ", text)
    return Counter(word.strip(",;:.").lower() for word in text.split() if word.strip(",;:."))


# --------------------------------------------------------------------------- #
# the three shapes
# --------------------------------------------------------------------------- #

def test_an_order_written_in_a_sentence_becomes_numbered_points():
    answer = ("If two or more teams have equal points, the tie is broken in this order: (1) most wins, "
              "(2) higher net run rate, (3) result of the match between the tied teams, "
              "(4) toss of a coin by the tournament director.")
    assert format_answer(answer, "what is the tie-break order") == (
        "If two or more teams have equal points, the tie is broken in this order:\n"
        "1. Most wins\n2. Higher net run rate\n3. Result of the match between the tied teams\n"
        "4. Toss of a coin by the tournament director")


def test_facts_become_bullets():
    answer = ("The service included:\n- Engine oil and oil filter replacement (5W-30 fully synthetic, 4.5 L)\n"
              "- Air filter inspection and cleaning\n- Cabin (AC) filter replacement")
    assert format_answer(answer, "what was done in the service") == (
        "The service included:\n• Engine oil and oil filter replacement (5W-30 fully synthetic, 4.5 L)\n"
        "• Air filter inspection and cleaning\n• Cabin (AC) filter replacement")


@pytest.mark.parametrize("question", ["how do I file a claim", "what are the steps to claim", "why was it rejected"])
def test_steps_and_reasons_are_numbered(question):
    answer = "- Fill the claim form\n- Attach the bill\n- Submit it at the branch"
    assert format_answer(answer, question) == "1. Fill the claim form\n2. Attach the bill\n3. Submit it at the branch"


def test_a_list_of_actions_is_numbered_even_for_a_plain_question():
    answer = "- Renew the policy before 15-Oct-2026\n- Call 1800-212-3434\n- Visit the service centre"
    assert format_answer(answer, "what does it say").startswith("1. Renew the policy before 15-Oct-2026\n2. Call")


def test_the_models_own_numbering_is_kept_and_tidied():
    answer = "The order is:\n\n1) Most wins\n2) Higher net run rate"
    assert format_answer(answer, "x") == "The order is:\n1. Most wins\n2. Higher net run rate"


def test_a_short_answer_stays_a_paragraph():
    for answer in ("The registration number is MH 12 GT 7734.",
                   "The warranty on parts is for 6 months or 5,000 km, whichever comes first.",
                   "He visited Pune, Mumbai and Delhi in March 2026."):
        assert format_answer(answer, "q") == answer


def test_a_one_item_list_is_not_forced_into_a_bullet():
    assert format_answer("- Grand Total: 6,231.00 Rs.", "total") == "Grand Total: 6,231.00 Rs."


def test_three_items_after_a_colon_become_a_list():
    answer = "Parts used: engine oil, oil filter, cabin filter (OEM, 580.00 Rs.) and coolant."
    assert format_answer(answer, "which parts were used") == (
        "Parts used:\n• Engine oil\n• Oil filter\n• Cabin filter (OEM, 580.00 Rs.)\n• Coolant")


def test_a_colon_followed_by_a_sentence_is_left_alone():
    answer = "Note: the policy, which started in 2025, expires on 15-Oct-2026. Renew it soon."
    assert format_answer(answer, "q") == answer


def test_summaries_keep_their_nesting_and_headings():
    answer = ("- Invoice Summary:\n  - Invoice No.: SAC/2026-27/0742\n  - Invoice Date: 28-Sep-2026\n"
              "- Bill Summary:\n  - Grand Total: 6,231.00 Rs.")
    assert format_answer(answer, "summarize the bill") == (
        "• Invoice Summary:\n  • Invoice No.: SAC/2026-27/0742\n  • Invoice Date: 28-Sep-2026\n"
        "• Bill Summary:\n  • Grand Total: 6,231.00 Rs.")


def test_paragraphs_and_lists_are_spaced_cleanly():
    answer = "Here is the cover.\n- Fire\n- Theft\n\n\n\nAsk me about exclusions."
    assert format_answer(answer, "what is covered") == "Here is the cover.\n\n• Fire\n• Theft\n\nAsk me about exclusions."


# --------------------------------------------------------------------------- #
# nothing but layout changes
# --------------------------------------------------------------------------- #

SAMPLES = [
    ("If two or more teams have equal points in the cricket cup, the tiebreaker is determined in this order: "
     "(1) most wins, (2) higher net run rate, (3) result of the match between the tied teams, (4) toss of a coin."),
    ("Jobs carried out:\n1. Engine oil and oil filter replacement (5W-30 fully synthetic, 4.5 L)\n2. Air filter inspection\n"
     "3. Brake pad inspection - front and rear (OK, 70% life remaining)"),
    "Parts used: engine oil, oil filter, cabin filter (OEM, 580.00 Rs.) and coolant.",
    "- Policy No.: HSP-2024-88213\n- Expires on 15-Oct-2026\n- Grand Total: 6,231.00 Rs.",
    "भारताच्या उत्तरेला हिमालय आहे.\n- हिमालय\n- समुद्रकिनारा",
    "வில்லிசைக் கலைஞர்:\n* சுப்பு ஆறுமுகம்\n* திருமதி பாரதி திருமகன்",
    "I could not find this information in your uploaded documents.",
    "Customer: Om Bhutkar; Mobile: 98XXXXXX45; Email: omb@perscitussln.com",
]


@pytest.mark.parametrize("answer", SAMPLES)
@pytest.mark.parametrize("question", ["", "how do I renew", "what is it"])
def test_every_word_name_date_and_number_is_kept(answer, question):
    formatted = format_answer(answer, question)
    assert not _words(formatted) - _words(answer)                          # nothing added
    assert set(_words(answer) - _words(formatted)) <= {"and", "or"}        # only "a, b and c"'s joining word goes
    for value in re.findall(r"\d[\d,./-]*\d|[A-Z]{2,}-\d+[\d-]*|[\w.]+@[\w.]+", answer):
        assert value in formatted                              # exactly as written


@pytest.mark.parametrize("answer", SAMPLES)
def test_formatting_twice_changes_nothing(answer):
    once = format_answer(answer, "how")
    assert format_answer(once, "how") == once


def test_other_scripts_are_never_recased():
    assert format_answer("- पॉलिसी\n- बीमा", "x") == "• पॉलिसी\n• बीमा"
    assert format_answer("- iPhone 15 receipt\n- eKYC form", "x") == "• iPhone 15 receipt\n• eKYC form"


def test_empty_answers_pass_through():
    assert format_answer("", "q") == "" and format_answer("   ", "q") == "   "


# --------------------------------------------------------------------------- #
# in the real chat
# --------------------------------------------------------------------------- #

class FakeLLM:
    name = "fake"

    def __init__(self, answer):
        self.answer = answer

    def generate(self, system_prompt, user_prompt, max_new_tokens=None):
        return self.answer


PLAN = """Pune Premier Cricket Cup 2027
Teams are ranked by points. If two or more teams have equal points the tie is broken in this order:
(1) most wins, (2) higher net run rate, (3) result of the match between the tied teams,
(4) toss of a coin by the tournament director."""


def test_the_chat_returns_the_laid_out_answer_and_still_checks_it(client, monkeypatch):
    user_id = register(client, "format_user")
    add_document(user_id, "cricket_plan.pdf", PLAN, category="Other")
    monkeypatch.setattr(rag, "get_llm", lambda: FakeLLM(
        "The tie is broken in this order: (1) most wins, (2) higher net run rate, "
        "(3) result of the match between the tied teams, (4) toss of a coin by the tournament director."))
    reply = client.post("/api/chat", json={"question": "what is the tie-break order if teams have equal points"}).get_json()
    assert reply["pipeline"]["answered_by"].startswith("local LLM")   # grounded as before
    assert reply["answer"] == ("The tie is broken in this order:\n1. Most wins\n2. Higher net run rate\n"
                               "3. Result of the match between the tied teams\n4. Toss of a coin by the tournament director")


# --------------------------------------------------------------------------- #
# tables: a row written over and over is kept once
# --------------------------------------------------------------------------- #

def test_a_table_row_repeated_word_for_word_is_kept_once():
    rows = ["|To address workforce challenges|To develop a global education plan|",
            "|Focuses on attraction, training and retention|Focuses on aligning academic programmes|"]
    answer = "|NGAP|GAEP|\n|---|---|\n" + "\n".join(rows + rows * 6 + [" | to ADDRESS   workforce challenges | To develop a global education plan |"])
    laid_out = format_answer(answer, "difference between NGAP and GAEP in tabular format")
    assert laid_out.splitlines() == ["|NGAP|GAEP|", "|---|---|", *rows]


def test_different_rows_and_a_second_table_are_all_kept():
    answer = ("| Date | What |\n|---|---|\n| 1 Jan | Fee |\n| 2 Jan | Fee |\n\nAnd also:\n"
              "| Date | What |\n|---|---|\n| 1 Jan | Fee |")
    laid_out = format_answer(answer, "plan")
    assert laid_out.count("| 1 Jan | Fee |") == 2 and "| 2 Jan | Fee |" in laid_out
