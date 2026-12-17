"""
Which languages a piece of text is written in — rule-based, from the Unicode
block of each letter. No model needed, instant, and it covers every language
IndicBERT was trained on.

Script identifies the language except where several languages share one
script: Devanagari is reported as "Hindi/Marathi" and Bengali script as
"Bengali/Assamese", rather than guessing between them.
"""

from __future__ import annotations

import unicodedata

# (label, first code point, last code point) — the Unicode block of each
# Indian script IndicBERT covers.
_INDIC_BLOCKS = (
    ("Hindi/Marathi", 0x0900, 0x097F),       # Devanagari
    ("Bengali/Assamese", 0x0980, 0x09FF),    # Bengali-Assamese
    ("Punjabi", 0x0A00, 0x0A7F),             # Gurmukhi
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Odia", 0x0B00, 0x0B7F),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F),
)

INDICBERT_LANGUAGES = ("Assamese", "Bengali", "English", "Gujarati", "Hindi", "Kannada",
                       "Malayalam", "Marathi", "Odia", "Punjabi", "Tamil", "Telugu")


def _label_for(char: str) -> str | None:
    if char.isascii():
        return "English" if char.isalpha() else None
    code = ord(char)
    for label, start, end in _INDIC_BLOCKS:
        if start <= code <= end:
            # Danda punctuation and each script's own digits say nothing
            # about which language this is.
            category = unicodedata.category(char)
            return None if category[0] in "NPSZ" else label
    return None


def detect_languages(text: str, min_share: float = 0.05) -> list[str]:
    """
    Languages making up at least `min_share` of the text's letters, most
    common first — e.g. ["English", "Hindi/Marathi"] for a bilingual form.
    The threshold keeps a stray symbol or an English brand name inside an
    otherwise Tamil document from being reported as a language of its own.
    """
    counts: dict[str, int] = {}
    for char in text or "":
        label = _label_for(char)
        if label:
            counts[label] = counts.get(label, 0) + 1
    total = sum(counts.values())
    if not total:
        return []
    ranked = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    return [label for label, count in ranked if count / total >= min_share]


def has_indic_script(text: str) -> bool:
    return any(_label_for(c) not in (None, "English") for c in text or "")
