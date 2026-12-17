"""
Two local models on one document question (modules/dual_llm): the main model always
works alone, the second one is optional, every answer is checked against the document,
and two supported answers that contradict each other are never shown.
"""

from __future__ import annotations

import pytest

import config
from answer_cache import keys as cache_keys
from modules import dual_llm, rag
from modules import llm as llm_module
from modules.extractive import NOT_FOUND_MESSAGE
from modules.llm import Generated, LLMError
from tests.helpers import add_document, register

SERVICE = ("The car was serviced at Sharma Motors on 12-Mar-2026. The next service is due on 12-Sep-2026 "
           "and will cost about Rs. 4,500. The work was done by the mechanic Ramesh Patil, and the car "
           "passed the brake test.")
CHUNKS = [{"text": SERVICE, "filename": "car_service.pdf", "category": "Other", "page_number": 1,
           "chunk_id": 0, "document_id": "d1"}]


class Model:
    def __init__(self, name, text="", error=None):
        self.name, self.text, self.error, self.calls = name, text, error, []

    def generate(self, system_prompt, user_prompt, max_new_tokens=None):
        self.calls.append((system_prompt, user_prompt))
        if self.error:
            raise self.error
        return Generated(self.text)


@pytest.fixture()
def models(monkeypatch):
    """A main model and a verifier the test fills in; dual mode on, one after the other."""
    main, verifier = Model("Qwen/Qwen2.5-1.5B-Instruct"), Model("meta-llama/Llama-3.2-3B-Instruct")
    monkeypatch.setattr(config, "LLM_DUAL_MODE", True)
    monkeypatch.setattr(config, "LLM_DUAL_CONCURRENT", "0")
    monkeypatch.setattr(config, "LLM_DUAL_QUESTIONS", "facts")       # every fact question is checked here
    monkeypatch.setattr(llm_module, "get_verifier_llm", lambda: verifier)
    return main, verifier


def _answer(main, question="when is my next car service due?"):
    return dual_llm.answer(main, rag.SYSTEM_PROMPT, f"USER QUESTION:\n{question}\n\nDOCUMENT CONTEXT:\n{SERVICE}",
                           question, CHUNKS, rag._clean_llm_answer)


# --------------------------------------------------------------------------- #
# the rules
# --------------------------------------------------------------------------- #

def test_dual_mode_off_runs_the_main_model_alone(models, monkeypatch):
    main, verifier = models
    monkeypatch.setattr(config, "LLM_DUAL_MODE", False)
    main.text = "The next service is due on 12-Sep-2026."
    verdict = _answer(main)
    assert verdict.kind == "answer" and verdict.method == "llm" and verifier.calls == []


def test_both_models_get_the_same_prompt_and_an_agreed_answer_is_the_main_models(models):
    main, verifier = models
    main.text = "The next service is due on 12-Sep-2026."
    verifier.text = "Your next service is due on 12-Sep-2026 at Sharma Motors."
    verdict = _answer(main)
    assert (verdict.kind, verdict.method, verdict.answer) == ("answer", "llm_verified", main.text)
    assert [u for _, u in main.calls] == [u for _, u in verifier.calls]   # same question and context
    assert verifier.calls[0][0] == dual_llm.VERIFY_SYSTEM_PROMPT         # its own instruction


def test_two_supported_answers_that_conflict_show_neither(models):
    main, verifier = models
    main.text = "The next service is due on 12-Sep-2026."
    verifier.text = "The car was serviced on 12-Mar-2026."        # supported too, but a different date
    verdict = _answer(main)
    assert verdict.kind == "fallback" and "dates" in verdict.note


def test_an_unsupported_answer_is_rejected_even_when_the_other_agrees_in_part(models):
    main, verifier = models
    main.text = "The next service is due on 12-Sep-2026."
    verifier.text = "The next service is due on 12-Sep-2026 and costs Rs. 9,999."   # 9,999 is invented
    verdict = _answer(main)
    assert verdict.method == "llm" and verdict.answer == main.text
    assert [c.state for c in verdict.candidates] == ["supported", "unsupported"]


def test_the_second_models_supported_answer_is_used_when_the_main_one_invented(models):
    main, verifier = models
    main.text = "The next service is due on 15-Oct-2026."             # not in the document
    verifier.text = "The next service is due on 12-Sep-2026."
    verdict = _answer(main)
    assert (verdict.kind, verdict.method, verdict.answer) == ("answer", "llm_verifier", verifier.text)


def test_neither_supported_falls_back_to_the_documents_own_words(models):
    main, verifier = models
    main.text = "The next service is due on 15-Oct-2026."
    verifier.text = "It costs Rs. 7,000."
    assert _answer(main).kind == "fallback"


def test_both_not_found_is_not_found(models):
    main, verifier = models
    main.text = verifier.text = "I could not find this information in your uploaded documents."
    assert _answer(main, "who is my insurance agent?").kind == "not_found"


def test_main_says_not_found_and_the_second_model_invents_stays_not_found(models):
    main, verifier = models
    main.text = "I could not find this information in your uploaded documents."
    verifier.text = "Your insurance agent is Suresh Iyer."
    assert _answer(main, "who is my insurance agent?").kind == "not_found"


def test_opposite_yes_no_is_a_conflict(models):
    main, verifier = models
    main.text = "Yes, the car passed the brake test."
    verifier.text = "No, the car did not pass the brake test."
    assert _answer(main, "did the car pass the brake test?").kind == "fallback"


def test_a_failing_second_model_never_breaks_the_answer(models):
    main, verifier = models
    main.text = "The next service is due on 12-Sep-2026."
    verifier.error = LLMError("out of memory")
    verdict = _answer(main)
    assert verdict.kind == "answer" and verdict.answer == main.text


def test_without_the_second_model_the_main_one_answers_alone(models, monkeypatch):
    main, _ = models
    monkeypatch.setattr(llm_module, "get_verifier_llm", lambda: None)
    main.text = "The next service is due on 12-Sep-2026."
    verdict = _answer(main)
    assert verdict.method == "llm" and verdict.answer == main.text


def test_a_question_asking_for_no_fact_is_answered_by_the_main_model_alone(models):
    main, verifier = models
    main.text = "The car was serviced at Sharma Motors."
    _answer(main, "tell me about the service")
    assert main.calls and verifier.calls == []


def test_the_models_can_run_at_the_same_time(models, monkeypatch):
    main, verifier = models
    monkeypatch.setattr(config, "LLM_DUAL_CONCURRENT", "1")
    main.text = verifier.text = "The next service is due on 12-Sep-2026."
    assert _answer(main).method == "llm_verified" and len(verifier.calls) == 1


@pytest.mark.parametrize("question, checked", [
    ("when is my next car service due?", False),                       # one plain fact: main model only
    ("when is my next service due and how much will it cost?", True),  # several facts
    ("is my car covered for brake repairs?", True),                    # a yes/no conclusion
    ("compare the last service and the next one", True),
    ("list everything that was done", True),
    ("did the car pass the brake test?", True),                        # yes/no: grounding is weakest here
])
def test_by_default_only_complex_questions_get_the_second_model(monkeypatch, question, checked):
    monkeypatch.setattr(config, "LLM_DUAL_QUESTIONS", "complex")
    assert dual_llm.needs_verification(question, CHUNKS) is checked


def test_a_context_from_several_documents_is_checked(monkeypatch):
    monkeypatch.setattr(config, "LLM_DUAL_QUESTIONS", "complex")
    two = CHUNKS + [{**CHUNKS[0], "document_id": "d2", "filename": "insurance.pdf"}]
    assert dual_llm.needs_verification("when is my next car service due?", two)


# --------------------------------------------------------------------------- #
# comparing two answers
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("a, b, clash", [
    ("Due on 12-Sep-2026.", "Due on 12-Sep-2026; it costs Rs. 4,500.", []),            # saying more is fine
    ("It costs Rs. 4,500.", "It costs 4500 rupees.", []),                              # same amount
    ("It costs Rs. 4,500.", "It costs Rs. 4,200.", ["amounts/numbers"]),
    ("The mechanic was Ramesh Patil.", "Sharma Motors did the work.", ["names"]),
    ("Due on 12-Sep-2026.", "Due on 12-Mar-2026.", ["dates"]),
])
def test_conflicts(a, b, clash):
    assert dual_llm.conflicts(a, b, "when is it due and what does it cost?", CHUNKS) == clash


POLICY = [{"text": "STAR HEALTH AND ALLIED INSURANCE CO. LTD.\nInsured: Ramesh Kulkarni and family (3 members)\n"
                    "Annual Premium: Rs. 18,450 (due on or before 09-Feb-2027 for renewal)\nNominee: Sunita Kulkarni\n"
                    "Claims helpline: 1800-425-2255", "filename": "policy.pdf", "category": "Insurance",
           "page_number": 1, "chunk_id": 0, "document_id": "p1"}]


@pytest.mark.parametrize("a, b, question", [
    # both seen in a real run with both models, wrongly called conflicts before field labels were left out
    ("The health insurance premium for Ramesh Kulkarni and family is due on or before 09-Feb-2027 for renewal.",
     "Annual Premium: Rs. 18,450 (due on or before 09-Feb-2027 for renewal)", "when is my health insurance premium due?"),
    ("The nominee is Sunita Kulkarni. The claims helpline number is 1800-425-2255.",
     "Nominee: Sunita Kulkarni\nClaims helpline number: 1800-425-2255",
     "who is the nominee and what is the claims helpline number?"),
])
def test_repeating_a_field_label_is_not_naming_someone_else(a, b, question):
    assert dual_llm.conflicts(a, b, question, POLICY) == []


def test_two_different_people_with_one_surname_are_still_a_conflict():
    assert dual_llm.conflicts("The nominee is Sunita Kulkarni.", "The nominee is Ramesh Kulkarni.",
                              "who is the nominee?", POLICY) == ["names"]


# --------------------------------------------------------------------------- #
# loading the second model
# --------------------------------------------------------------------------- #

def test_the_second_model_is_not_loaded_when_dual_mode_is_off(monkeypatch):
    monkeypatch.setattr(config, "LLM_DUAL_MODE", False)
    assert llm_module.get_verifier_llm() is None


def test_a_second_model_that_is_not_converted_is_reported_not_raised(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LLM_DUAL_MODE", True)
    monkeypatch.setattr(config, "LLM_PROVIDER", "ctranslate2")
    monkeypatch.setattr(config, "LLM_VERIFY_CT2_MODEL_DIR", str(tmp_path / "missing"))
    monkeypatch.setattr(llm_module, "_verifier", None)
    monkeypatch.setattr(llm_module, "_verifier_error", None)
    assert llm_module.get_verifier_llm() is None
    assert "download-verifier" in llm_module.verifier_status()["error"]


def test_too_little_free_ram_keeps_the_second_model_unloaded(monkeypatch, tmp_path):
    folder = tmp_path / "llama"
    folder.mkdir()
    (folder / "model.bin").write_bytes(b"0" * 1024)
    monkeypatch.setattr(config, "LLM_DUAL_MODE", True)
    monkeypatch.setattr(config, "LLM_PROVIDER", "ctranslate2")
    monkeypatch.setattr(config, "LLM_VERIFY_CT2_MODEL_DIR", str(folder))
    monkeypatch.setattr(config, "LLM_VERIFY_MIN_FREE_RAM_GB", 10_000.0)
    monkeypatch.setattr(llm_module, "_verifier", None)
    monkeypatch.setattr(llm_module, "_verifier_error", None)
    assert llm_module.get_verifier_llm() is None
    assert "Not enough free RAM" in llm_module.verifier_status()["error"]


def test_too_little_ram_is_tried_again_later_but_a_missing_model_is_not(monkeypatch, tmp_path):
    folder = tmp_path / "llama"
    folder.mkdir()
    (folder / "model.bin").write_bytes(b"0" * 1024)
    monkeypatch.setattr(config, "LLM_DUAL_MODE", True)
    monkeypatch.setattr(config, "LLM_PROVIDER", "ctranslate2")
    monkeypatch.setattr(config, "LLM_VERIFY_CT2_MODEL_DIR", str(folder))
    monkeypatch.setattr(config, "LLM_VERIFY_MIN_FREE_RAM_GB", 10_000.0)
    monkeypatch.setattr(llm_module, "_verifier", None)
    monkeypatch.setattr(llm_module, "_verifier_error", None)
    monkeypatch.setattr(llm_module, "_verifier_retry_at", 0.0)
    attempts = []
    real_hardware = llm_module.hardware
    monkeypatch.setattr(llm_module, "hardware", lambda: attempts.append(1) or real_hardware())
    assert llm_module.get_verifier_llm() is None and len(attempts) == 1
    assert llm_module.get_verifier_llm() is None and len(attempts) == 1       # not again straight away
    monkeypatch.setattr(llm_module, "_verifier_retry_at", 1.0)               # ... but once the wait is over
    assert llm_module.get_verifier_llm() is None and len(attempts) == 2
    monkeypatch.setattr(config, "LLM_VERIFY_CT2_MODEL_DIR", str(tmp_path / "missing"))
    monkeypatch.setattr(llm_module, "_verifier_retry_at", 1.0)
    llm_module.get_verifier_llm()
    assert llm_module._verifier_retry_at == 0.0                               # a missing model: no retries


def test_dual_mode_is_part_of_the_answer_cache_key(monkeypatch):
    monkeypatch.setattr(config, "LLM_DUAL_MODE", False)
    single = cache_keys.pipeline_version()
    monkeypatch.setattr(config, "LLM_DUAL_MODE", True)
    assert cache_keys.pipeline_version() != single


# --------------------------------------------------------------------------- #
# in the chat
# --------------------------------------------------------------------------- #

@pytest.fixture()
def chat(client, no_llm, models, monkeypatch):
    main, verifier = models
    monkeypatch.setattr(rag, "get_llm", lambda: main)
    user = register(client, "dualuser")
    doc = add_document(user, "car_service.pdf", SERVICE, "Other")
    return client, doc["document_id"], main, verifier


def _ask(client, document_id, question):
    return client.post(f"/api/shared/{document_id}/chat", json={"question": question}).get_json()


def test_in_the_chat_an_agreed_answer_says_two_models_checked_it(chat):
    client, doc, main, verifier = chat
    main.text = "The next service is due on 12-Sep-2026."
    verifier.text = "It is due on 12-Sep-2026."
    data = _ask(client, doc, "when is my next car service due?")
    assert data["answer"] == main.text
    assert data["pipeline"]["answered_by"] == rag._ANSWERED_BY["llm_verified"]


def test_in_the_chat_a_conflict_shows_the_documents_own_words_and_says_why(chat):
    client, doc, main, verifier = chat
    main.text = "The next service is due on 12-Sep-2026."
    verifier.text = "The car was serviced on 12-Mar-2026."
    data = _ask(client, doc, "when is my next car service due?")
    assert data["answer"] not in (main.text, verifier.text)
    assert "disagreed on dates" in data["pipeline"]["models"]


def test_in_the_chat_a_missing_answer_is_exactly_not_found(chat):
    client, doc, main, verifier = chat
    main.text = verifier.text = "I could not find this information in your uploaded documents."
    assert _ask(client, doc, "who is my insurance agent?")["answer"] == NOT_FOUND_MESSAGE


def test_calculations_never_reach_either_model(chat):
    client, doc, main, verifier = chat
    _ask(client, doc, "how much do I need to pay?")
    assert main.calls == [] and verifier.calls == []
