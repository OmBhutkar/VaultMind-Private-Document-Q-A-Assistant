"""
The IndicBERT stage of the document pipeline:

    PaddleOCR  ->  IndicBERT stage  ->  embedding model (e5)  ->  retrieval  ->  LLM

What happens here to OCR'd document text before it's chunked and embedded,
and to a question before it's searched:

  normalize()   one Unicode form for every piece of text (NFC), so the same
                Indian-language word always looks the same — OCR engines and
                keyboards can encode e.g. "ज़" as one code point or as "ज" +
                nukta, which would otherwise be two different "words"
  languages     which languages the text is in (indicbert/scripts.py)

The IndicBERT *model* itself then works inside retrieval
(modules/retrieval): its sub-words as extra keyword terms, and its
contextual word matching to re-rank the top results for Indian-language
questions (indicbert/service.py).
"""

from __future__ import annotations

import unicodedata

from indicbert.scripts import detect_languages, has_indic_script
from indicbert.service import get_indicbert

# Invisible characters OCR/copy-paste leaves behind that carry no meaning.
# (Zero-width JOINERS U+200C/U+200D are deliberately kept: in several Indian
# scripts they change how a word is written.)
_STRIP = dict.fromkeys(map(ord, "\u200b\ufeff\u00ad"))


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").translate(_STRIP)


def process_document_text(text: str) -> dict:
    """The stage's output for one document: {"text", "languages"}."""
    text = normalize(text)
    return {"text": text, "languages": detect_languages(text)}


def process_question(question: str) -> dict:
    """The stage's output for a question: {"text", "languages", "indian",
    "indicbert"} — "indicbert" says whether the model is installed and will
    take part in retrieving this question's answer."""
    text = normalize(question)
    indian = has_indic_script(text)
    return {"text": text, "languages": detect_languages(text), "indian": indian,
            "indicbert": indian and get_indicbert() is not None}


