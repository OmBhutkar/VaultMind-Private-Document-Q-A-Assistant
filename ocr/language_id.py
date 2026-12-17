"""
Which LANGUAGE a run of recognised text is written in, given its SCRIPT.

OCR recognition models are per script family, so the model that read a line
only says "Devanagari", never "Marathi". Script alone settles Tamil, Telugu,
Kannada, Thai, Greek, Korean (one language each); a few families hold several
languages and need a second look at the text itself:

    Devanagari   Hindi / Marathi / Nepali / Sanskrit
    Arabic       Arabic / Persian / Urdu
    Cyrillic     Russian / Ukrainian
    Latin        English / French / German / Spanish / Portuguese / Italian
    Han          Chinese / Japanese (Japanese has kana somewhere on the page)

This is deliberately small and rule based (letters that exist in one language
and not the others, plus common words): fast, offline, no model, and right on
ordinary documents. It is a heuristic — a two-word line can be ambiguous — so
callers use it on a whole page's worth of text per script, never to decide what
the OCR reads, only how the result is labelled. When there is no real evidence
it returns the default (the script's most common language) rather than guess.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

# --------------------------------------------------------------------------- #
# Devanagari
# --------------------------------------------------------------------------- #

_MARATHI_WORDS = {"आहे", "आहेत", "नाही", "आणि", "मध्ये", "होते", "केले", "आपले", "नाव", "पत्ता",
                  "दिनांक", "शासन", "महाराष्ट्र", "साठी", "पासून", "च्या", "यांचे", "तारखेला", "मी", "तुम्ही"}
_HINDI_WORDS = {"है", "हैं", "और", "का", "की", "के", "में", "नाम", "तारीख", "सरकार", "पता", "तिथि",
                "संख्या", "से", "को", "पर", "यह", "था", "थी", "भारत", "जन्म", "हम", "आप"}
_NEPALI_WORDS = {"छ", "छन्", "हो", "को", "मा", "र", "ठेगाना", "नेपाल", "मिति", "गर्नु", "भएको",
                 "तपाईं", "हुन्छ", "थियो", "लागि"}
_MARATHI_LETTERS = "ळ"        # present in Marathi, absent from standard Hindi
_SANSKRIT_MARK = "ः"          # visarga ends a great many Sanskrit words


def _devanagari_scores(text: str) -> dict[str, int]:
    words = _WORD.findall(text)
    # Combining marks are \w-excluded by the regex above on some builds; use the
    # raw whitespace split as well so "नाम:" style tokens match.
    tokens = {t.strip(":;,.()-") for t in text.split()} | set(words)
    scores = {
        "mr": 2 * sum(text.count(c) for c in _MARATHI_LETTERS) + len(tokens & _MARATHI_WORDS),
        "hi": len(tokens & _HINDI_WORDS),
        "ne": len(tokens & _NEPALI_WORDS),
        "sa": 2 * len([t for t in tokens if t.endswith(_SANSKRIT_MARK)]),
    }
    # "को/मा/र/से" are shared by several languages: they only count for Nepali
    # when something Nepali-only turned up too.
    if not (tokens & {"ठेगाना", "नेपाल", "मिति", "छ", "छन्", "गर्नु", "भएको", "हुन्छ", "थियो", "लागि"}):
        scores["ne"] = 0
    return scores


# --------------------------------------------------------------------------- #
# Arabic script
# --------------------------------------------------------------------------- #

_URDU_LETTERS = "ٹڈڑںےہھۃۓ"           # ٹ ڈ ڑ ں ے ہ ھ ۃ ۓ  (Urdu only)
_PERSIAN_LETTERS = "پچژگ"             # پ چ ژ گ (Persian and Urdu, not Arabic)
_ARABIC_LETTERS = "يكةىأإؤئ"          # Arabic yeh / kaf / teh marbuta / alef maksura / hamza forms
_PERSIAN_SHARED = "یک"                # Persian yeh / kaf (also Urdu)


def _arabic_scores(text: str) -> dict[str, int]:
    urdu = sum(text.count(c) for c in _URDU_LETTERS)
    persian = sum(text.count(c) for c in _PERSIAN_LETTERS)
    arabic = sum(text.count(c) for c in _ARABIC_LETTERS)
    shared = sum(text.count(c) for c in _PERSIAN_SHARED)
    if urdu:                                    # a letter only Urdu has settles it
        return {"ur": 100 + urdu, "fa": persian + shared, "ar": arabic}
    if arabic and arabic >= persian + shared:
        return {"ar": arabic, "fa": persian + shared, "ur": 0}
    return {"fa": persian + shared, "ar": arabic, "ur": 0}


# --------------------------------------------------------------------------- #
# Cyrillic
# --------------------------------------------------------------------------- #

def _cyrillic_scores(text: str) -> dict[str, int]:
    return {"uk": sum(text.count(c) for c in "іїєґІЇЄҐ"), "ru": sum(text.count(c) for c in "ыэъёЫЭЪЁ")}


# --------------------------------------------------------------------------- #
# Latin
# --------------------------------------------------------------------------- #

_LATIN_WORDS = {
    "fr": {"le", "la", "les", "de", "des", "du", "et", "est", "en", "un", "une", "nom", "date", "naissance",
           "adresse", "gouvernement", "république", "française", "rue", "pour", "dans", "avec"},
    "de": {"der", "die", "das", "und", "ist", "nicht", "geburtsdatum", "adresse", "bundesrepublik",
           "deutschland", "straße", "mit", "für", "von", "zu", "den", "dem"},
    "es": {"el", "los", "las", "del", "y", "es", "nombre", "fecha", "nacimiento", "dirección", "gobierno",
           "españa", "calle", "para", "con", "por", "una"},
    "pt": {"os", "as", "do", "da", "dos", "das", "nome", "data", "nascimento", "morada", "governo",
           "portugal", "rua", "para", "com", "uma", "não"},
    "it": {"il", "lo", "gli", "di", "del", "della", "nome", "data", "nascita", "indirizzo", "governo",
           "italiano", "via", "per", "con", "una", "che"},
    "en": {"the", "of", "and", "name", "date", "birth", "address", "government", "number", "policy",
           "india", "to", "in", "is", "for", "amount", "invoice", "due", "phone"},
}
_LATIN_LETTERS = {
    "fr": "àâçèêëîïôùûœ",
    "de": "äöüß",
    "es": "ñ¿¡",
    "pt": "ãõ",
    "it": "ìò",
}
# é/á/í/ó/ú appear in several of these, so they do not vote.


def _latin_scores(text: str) -> dict[str, int]:
    tokens = [t.lower() for t in _WORD.findall(text)]
    lowered = text.lower()
    scores = {
        code: sum(1 for t in tokens if t in words) + 2 * sum(lowered.count(c) for c in _LATIN_LETTERS.get(code, ""))
        for code, words in _LATIN_WORDS.items()
    }
    # Another language must clearly beat English: Indian documents are full of
    # Latin-script English and a stray "de" or "la" must not relabel them.
    for code in scores:
        if code != "en" and scores[code] < scores["en"] + 2:
            scores[code] = 0
    return scores


# --------------------------------------------------------------------------- #
# Public
# --------------------------------------------------------------------------- #

_SCORERS = {"devanagari": _devanagari_scores, "arabic": _arabic_scores,
            "cyrillic": _cyrillic_scores, "latin": _latin_scores}

# The language to report when a script is shared and there is no evidence.
DEFAULT_FOR_SCRIPT = {
    "latin": "en", "devanagari": "hi", "arabic": "ar", "cyrillic": "ru", "han": "zh", "kana": "ja",
    "hangul": "ko", "greek": "el", "thai": "th", "tamil": "ta", "telugu": "te", "kannada": "kn",
    "bengali": "bn", "gujarati": "gu", "gurmukhi": "pa", "malayalam": "ml",
}


def identify(script: str | None, text: str, default: str | None = None, margin: int = 1) -> str | None:
    """The language code of `text`, written in `script` (a key of
    languages.SCRIPT_RANGES). `default` is returned when the text gives no real
    evidence; it falls back to the script's most common language. Another
    language replaces `default` only if its evidence beats the default's by at
    least `margin` (a whole page's text: 1; a single line, which says little: 2)
    and is not tied with a rival."""
    if not script:
        return default
    fallback = default or DEFAULT_FOR_SCRIPT.get(script)
    scorer = _SCORERS.get(script)
    if scorer is None:
        return fallback
    scores = scorer(text)
    ranked = sorted(scores.values(), reverse=True)
    best = max(scores, key=scores.get)
    if not ranked or ranked[0] == 0 or (len(ranked) > 1 and ranked[0] == ranked[1]):
        return fallback
    if best != fallback and scores[best] - scores.get(fallback, 0) < margin:
        return fallback
    return best


def has_kana(text: str) -> bool:
    return any(0x3040 <= ord(c) <= 0x30FF for c in text)
