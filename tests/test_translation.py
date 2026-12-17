"""
Indian-language questions over documents in another language
(modules/translation + the way modules/rag, modules/retrieval use it).

The reported failure: a Marathi question about an English PDF answered "I could
not find this information in this document" although the answer was on page 1 —
IndicBERT can't translate, the 1.5B chat model can't read Marathi, and Marathi
words never match English text.

The translation MODEL is replaced by a tiny deterministic fake (a 600 MB model
doesn't belong in a unit test, and its output isn't repeatable to the word);
everything around it is real: language detection, sentence splitting, the
number/identifier guard, the bilingual retrieval query, routing, the context
budget and every fallback. The model itself was checked by hand on real
Marathi/Hindi/Tamil/Telugu questions.
"""

from __future__ import annotations

import pytest

import config
from modules import rag, retrieval, translation, vector_store
from tests import helpers

CRICKET = """Pune Premier Cricket Cup 2027
The Pune Premier Cricket Cup 2027 is a 20-over club tournament for eight teams from Maharashtra.
Organiser: Pune District Cricket Association
Registration Fee: Rs. 5,000 per team
Last date of registration: 20-Feb-2027"""

BANK = """HDFC Bank Savings Account Statement
Account Holder: Om Bhutkar
Account Number: 50100123456789
Closing Balance: Rs. 54,300"""

FEE_MR = "नोंदणी शुल्क किती आहे?"        # "What is the registration fee?"
TEAMS_MR = "स्पर्धेत किती संघ आहेत?"      # "How many teams are in the tournament?"
COST_MR = "संघांना नोंदणीसाठी किती खर्च येतो?"   # "What does registration cost the teams?"


class FakeTranslator:
    """Stands in for translation._NllbTranslator."""

    TO_ENGLISH = {FEE_MR: "What is the registration fee?",
                  TEAMS_MR: "How many teams are in the tournament?",
                  COST_MR: "What does registration cost the teams?"}
    # Simulates a mistranslated amount — by substring, not by whole sentence:
    # the real sentence splitter (translation._split) breaks "Rs. 5,000" into
    # two segments at the abbreviation's own period ("Rs." / "5,000 ..."), so
    # a fake keyed on the whole, unsplit sentence would never fire.
    NUMBER_CORRUPTIONS = {"5,000": "7,000"}

    def __init__(self):
        self.calls = []

    def translate_segments(self, segments, source_code, target_code):
        self.calls.append((list(segments), source_code, target_code))
        if target_code == translation.ENGLISH:
            return [self.TO_ENGLISH.get(s, s) for s in segments]
        out = []
        for s in segments:
            translated = "मराठी: " + s
            for original, corrupted in self.NUMBER_CORRUPTIONS.items():
                translated = translated.replace(original, corrupted)
            out.append(translated)
        return out


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def generate(self, system_prompt, user_prompt, max_new_tokens=None):
        self.prompts.append((system_prompt, user_prompt))
        return self.reply


@pytest.fixture()
def fake_translator(monkeypatch):
    fake = FakeTranslator()
    monkeypatch.setattr(translation, "get_translator", lambda: fake)
    translation._translate.cache_clear()
    yield fake
    translation._translate.cache_clear()


@pytest.fixture(scope="module")
def vault(tmp_path_factory):
    base = tmp_path_factory.mktemp("tr")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "DATA_DIR", str(base / "d"))
        mp.setattr(config, "USERS_DIR", str(base / "d" / "u"))
        mp.setattr(config, "CHROMA_DIR", str(base / "d" / "c"))
        mp.setattr(config, "USERS_XLSX", str(base / "u.xlsx"))
        mp.setattr(config, "DOCUMENT_OWNERS_PATH", str(base / "d" / "o.json"))
        config.ensure_directories()
        vector_store.reset_cache()
        user_id = "marathi_asker"
        helpers.add_document(user_id, "cricket_plan.pdf", CRICKET, "Other")
        helpers.add_document(user_id, "hdfc.pdf", BANK, "Bank")
        yield user_id
        vector_store.reset_cache()


# --------------------------------------------------------------------------- #
# Language of a question
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text,expected", [
    ("स्पर्धेत एकूण किती संघ सहभागी आहेत?", "Marathi"),
    ("फायनल कधी आणि कुठे आहे?", "Marathi"),
    ("मेरी पॉलिसी की समाप्ति तिथि क्या है?", "Hindi"),
    ("என் பாலிசி எண் என்ன?", "Tamil"),
    ("నా పాలసీ నంబర్ ఏమిటి?", "Telugu"),
    ("আমার পলিসি নম্বর কী?", "Bengali"),
    ("What is my policy number?", None),
    ("12345", None),
])
def test_indian_language(text, expected):
    assert translation.indian_language(text) == expected


# --------------------------------------------------------------------------- #
# A translation may never change a number or an identifier
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("source,translated,ok", [
    ("The fee is Rs. 5,000.", "शुल्क ५००० रुपये आहे.", True),             # same amount, other script
    ("Total: Rs. 6,45,000", "एकूण रु. 6,45,000", True),
    ("Expiry: 09-Feb-2027", "मुदत ०९ फेब्रुवारी २०२७", True),             # month spelled in Marathi
    ("Expiry: 09-Feb-2027", "मुदत 09-Feb-2028", False),                    # year changed
    ("The fee is Rs. 5,000.", "शुल्क रु. 7,000 आहे.", False),              # amount changed
    ("8 teams play 15 matches.", "8 संघ खेळतात.", False),                  # a number lost
    ("Chassis MA3EWDE1S00412887.", "चेसिस MA3EWDE1S00412887.", True),
    ("Chassis MA3EWDE1S00412887.", "चेसिस MA3EWDE1S00412878.", False),     # identifier altered
    ("No numbers here.", "इथे आकडे नाहीत.", True),
])
def test_values_preserved(source, translated, ok):
    assert translation.values_preserved(source, translated) is ok


# --------------------------------------------------------------------------- #
# to_english / from_english around the (fake) model
# --------------------------------------------------------------------------- #

def test_question_is_translated_to_english(fake_translator):
    assert translation.to_english(FEE_MR) == "What is the registration fee?"
    assert fake_translator.calls == [([FEE_MR], "mar_Deva", "eng_Latn")]


def test_english_text_is_not_translated(fake_translator):
    assert translation.to_english("What is my policy number?") is None
    assert fake_translator.calls == []


def test_answer_keeps_its_bullets_blank_lines_and_sentences(fake_translator):
    english = "- One thing. Another thing.\n\n- Third"
    assert translation.from_english(english, "Marathi") == \
        "- मराठी: One thing. मराठी: Another thing.\n\n- मराठी: Third"
    segments, source, target = fake_translator.calls[0]
    assert segments == ["One thing.", "Another thing.", "Third"]     # one sentence per segment
    assert (source, target) == ("eng_Latn", "mar_Deva")


def test_translation_that_changes_a_number_is_refused(fake_translator):
    wrong = "The registration fee is Rs. 5,000 per team."
    assert translation.from_english(wrong, "Marathi") is None


def test_nothing_is_translated_without_a_model(monkeypatch):
    monkeypatch.setattr(translation, "get_translator", lambda: None)
    translation._translate.cache_clear()
    assert translation.to_english(FEE_MR) is None
    assert translation.from_english("The fee is Rs. 5,000.", "Marathi") is None


# --------------------------------------------------------------------------- #
# Through the real pipeline
# --------------------------------------------------------------------------- #

def test_marathi_field_question_over_an_english_document_gets_the_exact_value(vault, fake_translator, no_llm):
    result = rag.answer_question(vault, FEE_MR)
    # The document's own "label: value" — no model wrote it, nothing to mistranslate.
    assert result["answer"] == "Registration Fee: Rs. 5,000 per team"
    assert result["method"] == "field"
    assert result["sources"][0]["filename"] == "cricket_plan.pdf"
    assert result["pipeline"]["translation"] == {"question": "What is the registration fee?", "answer": None}
    assert "English translation of the question" in result["pipeline"]["retrieval"]


def test_llm_reads_the_english_question_and_its_answer_comes_back_in_marathi(vault, fake_translator, monkeypatch):
    llm = FakeLLM("The tournament has eight teams.")
    monkeypatch.setattr(rag, "get_llm", lambda: llm)

    result = rag.answer_question(vault, TEAMS_MR)

    (_, prompt), = llm.prompts
    assert "How many teams are in the tournament?" in prompt
    assert TEAMS_MR not in prompt                     # the 1.5B model never sees Marathi
    assert result["method"] == "llm"
    assert result["answer"] == "मराठी: The tournament has eight teams."
    assert result["pipeline"]["translation"] == {
        "question": "How many teams are in the tournament?",
        "answer": "The tournament has eight teams."}   # the English original stays checkable
    assert result["sources"][0]["filename"] == "cricket_plan.pdf"


def test_a_mistranslated_amount_leaves_the_answer_in_english(vault, fake_translator, monkeypatch):
    monkeypatch.setattr(rag, "get_llm", lambda: FakeLLM("The registration fee is Rs. 5,000 per team."))

    result = rag.answer_question(vault, COST_MR)

    assert result["answer"] == "The registration fee is Rs. 5,000 per team."
    assert result["pipeline"]["translation"]["answer"] is None


def test_not_found_is_always_the_same_sentence(vault, fake_translator, monkeypatch):
    """The not-found sentence is exactly the same whatever the question's language."""
    monkeypatch.setattr(rag, "get_llm", lambda: FakeLLM("I could not find this information in your uploaded documents."))
    result = rag.answer_question(vault, TEAMS_MR)
    assert result["method"] == "llm_not_found"
    assert result["answer"] == "Information not found in the provided document."


def test_without_a_translator_a_marathi_question_still_gets_an_answer_not_a_crash(vault, monkeypatch, no_llm):
    monkeypatch.setattr(translation, "get_translator", lambda: None)
    translation._translate.cache_clear()
    result = rag.answer_question(vault, FEE_MR)
    assert result["answer"]
    assert "translation" not in result["pipeline"]


def test_english_questions_never_touch_the_translator(vault, fake_translator, no_llm):
    result = rag.answer_question(vault, "What is the registration fee?")
    assert "Rs. 5,000 per team" in result["answer"]
    assert fake_translator.calls == []
    assert "translation" not in result["pipeline"]


# --------------------------------------------------------------------------- #
# Keeping the LLM's prompt small (its reading time is the answer's latency)
# --------------------------------------------------------------------------- #

def _chunk(size):
    return {"text": "x" * size}


def test_llm_context_is_cut_at_the_budget_in_rank_order(monkeypatch):
    monkeypatch.setattr(config, "LLM_CONTEXT_CHARS", 3000)
    chunks = [_chunk(1000), _chunk(1000), _chunk(1000), _chunk(1000), _chunk(1000)]
    assert rag._llm_chunks(chunks) == chunks[:3]


def test_the_best_chunk_is_always_shown_even_if_it_alone_exceeds_the_budget(monkeypatch):
    monkeypatch.setattr(config, "LLM_CONTEXT_CHARS", 500)
    chunks = [_chunk(1200), _chunk(100)]
    assert rag._llm_chunks(chunks) == chunks[:1]


def test_a_chunk_that_does_not_fit_ends_the_context_rather_than_skipping_ahead(monkeypatch):
    monkeypatch.setattr(config, "LLM_CONTEXT_CHARS", 1500)
    chunks = [_chunk(1000), _chunk(900), _chunk(100)]
    assert rag._llm_chunks(chunks) == chunks[:1]


def test_the_model_is_shown_only_what_the_budget_allows(vault, monkeypatch):
    monkeypatch.setattr(config, "LLM_CONTEXT_CHARS", 1)
    llm = FakeLLM("The tournament has eight teams.")
    monkeypatch.setattr(rag, "get_llm", lambda: llm)
    rag.answer_question(vault, "How many teams are in the tournament?")
    (_, prompt), = llm.prompts
    assert "DOCUMENT 1" in prompt and "DOCUMENT 2" not in prompt


def test_system_prompt_stays_small():
    # ~4 characters per token and ~80 tokens/s of reading: 1,500 characters is
    # ~5 s on every answer. The original 17-rule prompt was ~3,000.
    assert len(rag.SYSTEM_PROMPT) < 1500


# --------------------------------------------------------------------------- #
# IndicBERT re-ranking is only worth its cost when there is Indian text to match
# --------------------------------------------------------------------------- #

def test_no_reranking_when_no_candidate_contains_indian_script(monkeypatch):
    def must_not_load():
        raise AssertionError("IndicBERT was loaded to re-rank English-only chunks")

    monkeypatch.setattr(retrieval, "get_indicbert", must_not_load)
    ranked = [{"text": "Registration Fee: Rs. 5,000", "score": 0.9},
              {"text": "Last date: 20-Feb-2027", "score": 0.8}]
    assert retrieval.indicbert_rerank(FEE_MR, ranked) == ranked
