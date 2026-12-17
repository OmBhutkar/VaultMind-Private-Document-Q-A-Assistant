"""
Indian-language support (indicbert/ + modules/query_processing).

The first group needs no model and always runs: language detection, whole-
word tokenization for every Indian script, Hindi/Marathi stopwords, Hindi
questions being recognised as document questions, and a Hindi field question
answered verbatim. The second group exercises the downloaded IndicBERT model
and is skipped until it's installed (py -m indicbert.download_model).
"""

from __future__ import annotations

import pytest

from indicbert import detect_languages, is_downloaded
from modules import extractive, retrieval
from modules import query_processing as qp


def _chunk(text: str, chunk_id: str = "d_001") -> dict:
    return {"text": text, "category": "Other", "filename": "doc.pdf", "page_number": 1,
            "document_id": "d", "chunk_id": chunk_id}


# --------------------------------------------------------------------------- #
# No model needed
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text,expected", [
    ("मेरी बीमा पॉलिसी", ["Hindi/Marathi"]),
    ("என் காப்பீட்டு பாலிசி", ["Tamil"]),
    ("আমার বীমা পলিসি", ["Bengali/Assamese"]),
    ("మా బీమా పాలసీ", ["Telugu"]),
    ("Policy Number: MSI/2026 — बीमा धारक का नाम राम कुमार", ["Hindi/Marathi", "English"]),
    ("12345 - 67/89", []),
])
def test_detect_languages(text, expected):
    assert detect_languages(text) == expected


def test_every_indian_script_now_produces_keywords():
    # Before: only Latin and Devanagari produced tokens — these gave [].
    for text in ("என் காப்பீட்டு பாலிசி எண்", "আমার বীমা পলিসি নম্বর", "మా బీమా పాలసీ సంఖ్య",
                 "ਮੇਰੀ ਬੀਮਾ ਪਾਲਿਸੀ", "મારી વીમા પોલિસી", "ನನ್ನ ವಿಮಾ ಪಾಲಿಸಿ", "എന്റെ ഇൻഷുറൻസ് പോളിസി",
                 "ମୋର ବୀମା ପଲିସି"):
        assert len(qp.tokenize(text)) >= 3, text


def test_hindi_question_words_are_stopwords_and_danda_is_punctuation():
    assert qp.content_terms("मेरी बीमा पॉलिसी संख्या क्या है।") == ["बीमा", "पॉलिसी", "संख्या"]


def test_hindi_question_counts_as_document_evidence():
    """A Hindi question matching a Hindi document must count as keyword
    evidence — before, vowel signs made every Hindi word fail isalpha(), so
    such questions went down the ungrounded general-knowledge path."""
    chunk = _chunk("बीमा पॉलिसी संख्या: HI-2026-7788\nबीमाधारक: राम कुमार")
    hits = retrieval.keyword_search("u", "मेरी बीमा पॉलिसी संख्या क्या है?", [chunk])
    assert hits
    assert retrieval.has_keyword_evidence({"context_chunks": hits})


def test_hindi_field_question_gets_verbatim_answer():
    chunk = _chunk("पॉलिसी संख्या: HI-2026-7788\nबीमाधारक: राम कुमार")
    answer, used = extractive.direct_answer("मेरी पॉलिसी संख्या क्या है?", [chunk])
    assert "HI-2026-7788" in answer
    assert used == [chunk]


def test_english_tokenization_is_unchanged():
    assert qp.tokenize("Policy Number: MSI/MOT/2026/220987, expires 09-Feb-2027") == [
        "policy", "number", "msi/mot/2026/220987", "expires", "09-feb-2027"]


def test_differently_encoded_nukta_letters_are_the_same_word():
    """"ज़" can arrive as one code point (U+095B) or as "ज" + nukta; the
    IndicBERT stage normalises both, so they're the same keyword."""
    precomposed = chr(0x095B) + "मीन"
    decomposed = chr(0x091C) + chr(0x093C) + "मीन"
    assert qp.tokenize(precomposed) == qp.tokenize(decomposed)


# --------------------------------------------------------------------------- #
# Needs the downloaded model
# --------------------------------------------------------------------------- #

needs_model = pytest.mark.skipif(not is_downloaded(), reason="IndicBERT not downloaded "
                                 "(py -m indicbert.download_model)")


@needs_model
def test_tokenizer_keeps_every_mark_of_the_word():
    """No virama/nukta/vowel sign may be lost: the pieces must spell the
    original word exactly."""
    from indicbert import get_indicbert
    from indicbert.service import clean_piece
    model = get_indicbert()
    for word in ("தமிழ்", "क्षेत्र", "खरेदीदाराचे", "অনিকের"):
        assert "".join(clean_piece(p) for p in model.tokenize(word)) == word, model.tokenize(word)


@needs_model
def test_inflected_word_still_matches_via_subwords():
    """"खरेदीदाराचे" (the buyer's) vs a document saying "खरेदीदार" (buyer):
    whole-word matching can't connect them; IndicBERT's shared sub-word
    "खरेदी" can."""
    chunk = _chunk("खरेदीदार: सुनील पाटील\nविक्रेता: मीना जोशी")
    hits = retrieval.keyword_search("u", "खरेदीदाराचे नाव काय आहे?", [chunk])
    assert hits and any(t.startswith(qp.SUBWORD_PREFIX) for t in hits[0]["matched_terms"])


@needs_model
def test_match_scores_understand_a_different_word_for_the_same_thing():
    """"बीमारी" (illness) never appears in either prescription — IndicBERT's
    contextual matching still ranks the one whose diagnosis is a disease
    for Mohan Lal above the other patient's."""
    from indicbert import get_indicbert
    diabetes = "मरीज़ का नाम: मोहन लाल\nनिदान: टाइप 2 मधुमेह\nदवा: मेटफॉर्मिन 500 मिलीग्राम"
    fever = "मरीज़ का नाम: सीता देवी\nनिदान: वायरल बुखार\nदवा: पैरासिटामोल 500 मिलीग्राम"
    scores = get_indicbert().match_scores("मोहन लाल को कौन सी बीमारी है?", [diabetes, fever],
                                          ignore=qp.STOPWORDS)
    assert scores[0] > scores[1]


@needs_model
def test_rerank_applies_to_indian_language_questions_only():
    chunks = [_chunk("पॉलिसी संख्या: HI-2026-7788", "a"), _chunk("उपभोक्ता संख्या: 5566778899", "b")]
    ranked = [{**c, "score": s} for c, s in zip(chunks, (0.9, 0.8))]
    hindi = retrieval.indicbert_rerank("पॉलिसी संख्या क्या है?", ranked)
    assert all("indicbert_score" in c for c in hindi)
    english = retrieval.indicbert_rerank("What is the policy number?", ranked)
    assert english == ranked


@needs_model
def test_fill_mask_understands_context():
    from indicbert import get_indicbert
    predictions = get_indicbert().fill_mask("भारत की राजधानी [MASK] है।", top_k=5)
    assert predictions[0]["token"] == "दिल्ली"
    assert predictions == sorted(predictions, key=lambda p: p["score"], reverse=True)


@needs_model
def test_full_pipeline_answers_a_hindi_question(monkeypatch, tmp_path):
    """Indexed Hindi text -> IndicBERT stage -> e5 + keywords + IndicBERT
    sub-words -> IndicBERT re-ranking -> verbatim answer, with every stage
    recorded in the answer's pipeline description."""
    import config
    from modules import rag, vector_store
    monkeypatch.setattr(config, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(config, "USERS_DIR", str(tmp_path / "users"))
    vector_store.reset_cache()

    docs = {"ins": "स्वास्थ्य बीमा पॉलिसी\nपॉलिसी संख्या: HI-2026-7788\nबीमाधारक: राम कुमार शर्मा",
            "bill": "बिजली बिल\nउपभोक्ता संख्या: 5566778899\nबिल राशि: ₹ 1,845"}
    for doc_id, text in docs.items():
        vector_store.add_document_chunks("hindi_user", doc_id, f"{doc_id}.pdf", "Other", [
            {"chunk_id": f"{doc_id}_001", "text": text, "embed_text": text, "page_number": 1}])

    result = rag.answer_question("hindi_user", "मेरी पॉलिसी संख्या क्या है?")
    assert "HI-2026-7788" in result["answer"]
    assert result["sources"][0]["filename"] == "ins.pdf"
    pipeline = result["pipeline"]
    assert pipeline["language"] == "Hindi/Marathi"
    assert "IndicBERT sub-words" in pipeline["retrieval"]
    assert "IndicBERT re-ranking" in pipeline["retrieval"]
    assert pipeline["answered_by"] == "exact value copied from the document"
    vector_store.reset_cache()
