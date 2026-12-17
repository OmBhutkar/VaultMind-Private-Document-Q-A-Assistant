"""
Fuzzy questions (modules/fuzzy_query + modules/rag): typos are repaired towards the
documents' own words, small talk is answered without searching, vague questions are
asked back instead of guessed, and anything the documents don't answer — unrelated or
just missing — gets exactly "Information not found in the provided document.", with
the LLM never asked to make something up.
"""

from __future__ import annotations

import pytest

import config
from modules import fuzzy_query as fq
from modules import rag, vector_store
from tests import helpers

NOT_FOUND = "Information not found in the provided document."

HEALTH = ("health_insurance.pdf", "Insurance", [
    "HEALTH INSURANCE POLICY\nPolicy Number: HI-2026-7788\nInsured Name: Ravi Kumar\n"
    "Phone Number: 9876543210\nPremium Amount: Rs. 12,400\nStart Date: 13-Mar-2026\n"
    "Expiry Date: 12-Mar-2027\nNominee: Sunita Kumar"])
CAR = ("car_insurance.pdf", "Insurance", [
    "PRIVATE CAR PACKAGE POLICY\nPolicy Number: MSI/MOT/2026/220987\n"
    "Registration Number: MH 12 QR 4488\nVehicle: Maruti Suzuki Baleno\nExpiry Date: 09-Feb-2027"])
HINDI = ("bima_patra.pdf", "Insurance", ["बीमा पत्र\nपॉलिसी संख्या: HN-5521\nबीमाधारक: सुनीता"])


class CountingLLM:
    def __init__(self, reply="I could not find this information in your uploaded documents."):
        self.reply, self.calls = reply, 0

    def generate(self, system_prompt, user_prompt, max_new_tokens=None):
        self.calls += 1
        return self.reply


@pytest.fixture(scope="module")
def vault(tmp_path_factory):
    base = tmp_path_factory.mktemp("fz")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "DATA_DIR", str(base / "d"))
        mp.setattr(config, "USERS_DIR", str(base / "d" / "u"))
        mp.setattr(config, "CHROMA_DIR", str(base / "d" / "c"))
        mp.setattr(config, "USERS_XLSX", str(base / "u.xlsx"))
        mp.setattr(config, "DOCUMENT_OWNERS_PATH", str(base / "d" / "o.json"))
        config.ensure_directories()
        vector_store.reset_cache()
        user = "fuzzy_vault"
        records = {name: helpers.add_document(user, name, pages[0], category, pages=pages)
                   for name, category, pages in (HEALTH, CAR, HINDI)}
        yield {"user": user, "records": records}
        vector_store.reset_cache()


@pytest.fixture()
def llm(monkeypatch):
    fake = CountingLLM()
    monkeypatch.setattr(rag, "get_llm", lambda: fake)
    return fake


def _ask(vault, question):
    return rag.answer_question(vault["user"], question)


def _ask_document(vault, name, question):
    record = vault["records"][name]
    return rag.answer_question_for_document(vault["user"], vault["user"], record["document_id"], question)


# --------------------------------------------------------------------------- #
# greetings and small talk: answered directly, nothing searched, no LLM
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text", [
    "Hello, hello.", "hiii", "helloooo there!", "hey bot", "good mrng", "Good morning sir",
    "नमस्ते", "नमस्कार", "வணக்கம்", "namaste ji"])
def test_greetings(text):
    assert fq.small_talk_reply(text).startswith("Hello!")


@pytest.mark.parametrize("text, starts", [
    ("thnx", "You're welcome"), ("thank u so much", "You're welcome"), ("धन्यवाद", "You're welcome"),
    ("bye bye", "Goodbye"), ("ok", "Okay"), ("can you hear me?", "Yes, I can hear you"),
    ("Hello? Can you hear me?", "Yes, I can hear you"), ("how r u", "I'm doing well"),
    ("kaise ho", "I'm doing well"), ("who are you", "I'm your document assistant")])
def test_small_talk(text, starts):
    assert fq.small_talk_reply(text).startswith(starts)


@pytest.mark.parametrize("text", ["hi what is my policy number", "policy number", "hello world",
                                  "thanks for the premium amount", "good premium?"])
def test_a_real_question_is_not_small_talk(text):
    assert fq.small_talk_reply(text) is None


def test_the_voice_hello_hello_from_the_screenshot_is_greeted_in_a_document_chat(vault, llm):
    result = _ask_document(vault, "health_insurance.pdf", "Hello, hello.")
    assert result["method"] == "small_talk" and result["answer"].startswith("Hello!")
    assert llm.calls == 0


def test_greeting_in_the_main_chat_never_reaches_the_llm(vault, llm):
    for text in ("hiii", "thank you", "நன்றி"):
        assert _ask(vault, text)["method"] == "small_talk"
    assert llm.calls == 0


@pytest.mark.parametrize("text, inner", [
    ("hi, what is my policy number?", "what is my policy number?"),
    ("Hello hello, when does my insurance expire", "when does my insurance expire"),
    ("what is the premium thanks", "what is the premium"),
    ("ok so what is the total amount please", "what is the total amount"),
    ("all documents", "all documents"),          # a chat command, not a greeting
    ("my policy number", "my policy number"),
    ("thank you, what is the premium? Hi!", "what is the premium?"),
    # an identifier that starts like a greeting is part of the question, not small talk
    ("Which document has policy number HI-2026-7788?", "Which document has policy number HI-2026-7788?"),
    ("Which file mentions HI2026", "Which file mentions HI2026"),
    ("hi, which file has HI-2026-7788 thanks", "which file has HI-2026-7788")])
def test_a_question_inside_a_greeting(text, inner):
    assert fq.strip_small_talk(text) == inner


def test_greeting_then_question_answers_the_question(vault, no_llm):
    result = _ask_document(vault, "health_insurance.pdf", "Hi there, what is the expiry date? thanks")
    assert "12-Mar-2027" in result["answer"]


# --------------------------------------------------------------------------- #
# typos, shorthand, word order
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def vocab():
    return fq.build_vocabulary([{"text": HEALTH[2][0], "filename": HEALTH[0], "category": HEALTH[1]},
                                {"text": CAR[2][0], "filename": CAR[0], "category": CAR[1]}])


@pytest.mark.parametrize("typed, meant", [
    ("wat is my polcy numbr", "what is my policy number"),
    ("wht is the expirey date", "what is the expiry date"),
    ("vehical registartion numbr", "vehicle registration number"),
    ("insurence premum amount", "insurance premium amount"),
    ("Wat is the Expirey Date", "What is the Expiry Date")])        # case kept
def test_typos_are_repaired_towards_the_documents_words(vocab, typed, meant):
    understood = fq.understand(typed, vocab)
    assert understood.kind == "clear" and understood.text == meant


@pytest.mark.parametrize("text", [
    "what is the capital of france", "weather today", "U123 status", "MSI/MOT/2026 details",
    "HI-2026-7788", "who is the nominee"])
def test_real_words_and_identifiers_are_never_changed(vocab, text):
    assert fq.understand(text, vocab).text == text


@pytest.mark.parametrize("question, value", [
    ("wat is my polcy numbr", "HI-2026-7788"),
    ("wen does it expir", "12-Mar-2027"),
    ("premum amt", "12,400"),
    ("number phone", "9876543210"),              # word order
    ("who is the nomine", "Sunita Kumar"),
    ("insured nam?", "Ravi Kumar")])
def test_typed_questions_get_the_exact_value(vault, no_llm, question, value):
    result = _ask_document(vault, "health_insurance.pdf", question)
    assert value in result["answer"], result["answer"]
    assert result["sources"]


def test_the_repaired_question_is_shown_under_how_this_was_answered(vault, no_llm):
    result = _ask_document(vault, "car_insurance.pdf", "vehical registartion numbr")
    assert "MH 12 QR 4488" in result["answer"]
    assert result["pipeline"]["understood"] == "vehicle registration number"


# --------------------------------------------------------------------------- #
# unclear: asked back, never guessed
# --------------------------------------------------------------------------- #

def test_a_bare_number_asks_which_one(vault, llm):
    result = _ask_document(vault, "health_insurance.pdf", "number?")
    assert result["method"] == "clarify" and result["answer"].startswith("Which number do you mean?")
    assert "What is the Policy Number?" in result["clarify"] and "What is the Phone Number?" in result["clarify"]
    assert llm.calls == 0


def test_in_the_main_chat_the_options_name_their_documents(vault, llm):
    result = _ask(vault, "what is the number")
    assert result["method"] == "clarify"
    assert any("car_insurance.pdf" in o for o in result["clarify"])
    assert any("health_insurance.pdf" in o for o in result["clarify"])


def test_a_bare_topic_asks_what_about_it(vault, llm):
    result = _ask(vault, "car insurance")
    assert result["method"] == "clarify" and "car insurance" in result["answer"]
    assert "What is the Registration Number?" in result["clarify"]
    assert llm.calls == 0


@pytest.mark.parametrize("text", ["what is it", "tell me", "??", "and that?"])
def test_nothing_to_go_on_asks_for_more(vault, llm, text):
    result = _ask_document(vault, "health_insurance.pdf", text)
    assert result["method"] == "clarify", result["answer"]
    assert result["clarify"] and llm.calls == 0


@pytest.mark.parametrize("text", ["asdfgh", "qwrty zxcvbnm", "hjkl"])
def test_keyboard_mashing_asks_to_rephrase(vault, llm, text):
    result = _ask(vault, text)
    assert result["method"] == "clarify" and result["answer"].startswith("Sorry, I didn't understand that.")
    assert llm.calls == 0


def test_summaries_are_never_mistaken_for_vague(vocab):
    for text in ("Give me an overview", "What is this document about?", "summarize", "tell me about the file"):
        assert fq.understand(text, vocab).kind == "clear", text


# --------------------------------------------------------------------------- #
# not in the documents: exactly one sentence, the LLM never guesses
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("question", [
    "What is the capital of France?", "Tell me a fun fact about space.", "Who won the football world cup?",
    "what's the weather today"])
def test_unrelated_questions_are_not_found_without_asking_the_llm(vault, llm, question):
    result = _ask(vault, question)
    assert result["answer"] == NOT_FOUND
    assert result["sources"] == [] and llm.calls == 0


def test_unrelated_in_a_document_chat_too(vault, llm):
    result = _ask_document(vault, "car_insurance.pdf", "What is the capital of France?")
    assert result["answer"] == NOT_FOUND and llm.calls == 0


@pytest.mark.parametrize("question", ["What is the colour of my car?", "What is the engine number?"])
def test_missing_information_is_not_found(vault, no_llm, question):
    assert _ask_document(vault, "car_insurance.pdf", question)["answer"] == NOT_FOUND


def test_the_llm_saying_not_found_becomes_the_exact_sentence(vault, llm):
    result = _ask_document(vault, "health_insurance.pdf", "Is dental treatment covered under the policy?")
    assert llm.calls == 1 and result["answer"] == NOT_FOUND


def test_general_answers_can_be_switched_back_on(vault, monkeypatch):
    monkeypatch.setattr(config, "ANSWER_GENERAL_QUESTIONS", True)
    fake = CountingLLM("Paris is the capital of France.")
    monkeypatch.setattr(rag, "get_llm", lambda: fake)
    assert "Paris" in _ask(vault, "What is the capital of France?")["answer"]
    # ...never inside a document's own chat.
    assert _ask_document(vault, "car_insurance.pdf", "What is the capital of France?")["answer"] == NOT_FOUND


# --------------------------------------------------------------------------- #
# Indian languages
# --------------------------------------------------------------------------- #

def test_a_hindi_question_is_left_to_the_hindi_matchers(vault, no_llm):
    result = _ask_document(vault, "bima_patra.pdf", "पॉलिसी संख्या क्या है")
    assert "HN-5521" in result["answer"]


def test_hindi_text_is_never_fuzzed(vocab):
    assert fq.understand("पॉलिसी संख्या क्या है", vocab, indian=True).text == "पॉलिसी संख्या क्या है"


# --------------------------------------------------------------------------- #
# the chat API
# --------------------------------------------------------------------------- #

def test_the_api_returns_the_options_as_buttons(client):
    user = helpers.register(client, "fuzzy_api")
    helpers.add_document(user, "health_insurance.pdf", HEALTH[2][0], "Insurance")
    data = client.post("/api/chat", json={"question": "number"}).get_json()
    assert data["success"] and data["clarify"]
    assert all(option.startswith("What is the") for option in data["clarify"])
    data = client.post("/api/chat", json={"question": "Hello, hello."}).get_json()
    assert data["answer"].startswith("Hello!") and data["clarify"] == []
