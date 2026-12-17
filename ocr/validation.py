"""
Is this recognised text plausible text in the script it claims to be?

A recogniser handed a script it cannot read still answers, confidently, in the
script it knows — so confidence alone cannot be trusted, and a line is also
checked against the rules of the script it was written in:

  * script match      the share of its letters that fall in the script the model
                      writes (languages.script_match) — in ocr/processor.py;
  * word structure    the Unicode rules every Indic script obeys, which junk
                      breaks and real words do not (see structure_issues);
  * known words       a Devanagari page with not a single recognisable word in it
                      is Devanagari-LOOKING junk (Bengali, Gujarati and Gurmukhi
                      come out of the Hindi model like this).

None of this edits text. A line that fails is FLAGGED so the user and the logs can
see it; nothing is "corrected", and nothing is guessed.
"""

from __future__ import annotations

import re
import unicodedata

from . import languages

# Scripts whose letters take combining vowel signs and a virama / pulli.
INDIC = frozenset({"devanagari", "bengali", "gurmukhi", "gujarati", "tamil", "telugu", "kannada", "malayalam"})

_TOKEN = re.compile(r"[^\s:;,.()\[\]{}\"'!?|/\\<>=+*&^%$#@~`-]+")


def _is_mark(ch: str) -> bool:
    return unicodedata.category(ch) in ("Mn", "Mc")


def _name(ch: str) -> str:
    return unicodedata.name(ch, "")


def _is_virama(ch: str) -> bool:
    name = _name(ch)
    return "VIRAMA" in name or "HALANT" in name or "PULLI" in name


def _is_vowel_sign(ch: str) -> bool:
    return "VOWEL SIGN" in _name(ch)


def structure_issues(text: str) -> tuple[int, int]:
    """
    (tokens that break the rules, Indic tokens examined) for `text`.

    A token is broken if, within it:
      * it starts with a combining mark (a vowel sign has nothing to attach to);
      * a virama directly follows a vowel sign, or a vowel sign directly follows a
        virama (a consonant cluster is consonant + virama + consonant);
      * a native digit (० १ ௧ ...) sits next to a letter (digits stand alone in a
        document; one inside a word is a misread letter);
      * Latin letters are fused to Indic ones ("फ60L") with no space between.
    """
    broken = examined = 0
    for token in _TOKEN.findall(text):
        scripts = {languages.char_script(c) for c in token} - {None}
        if not scripts & INDIC:
            continue
        examined += 1
        problem = _is_mark(token[0])
        for previous, ch in zip(token, token[1:]):
            if _is_virama(ch) and _is_vowel_sign(previous):
                problem = True
            elif _is_vowel_sign(ch) and _is_virama(previous):
                problem = True
            # (a vowel sign counts as part of a letter here: isalpha() is False for it)
            elif ch.isdigit() and not ch.isascii() and (previous.isalpha() or _is_mark(previous)):
                problem = True
            elif previous.isdigit() and not previous.isascii() and (ch.isalpha() or _is_mark(ch)):
                problem = True
        letters_latin = any(c.isascii() and c.isalpha() for c in token)
        if letters_latin and any(not c.isascii() and c.isalpha() for c in token):
            problem = True
        broken += problem
    return broken, examined


# Symbols that really do appear in documents; any OTHER symbol character inside a word
# ("M∞060⑧", "@cow") is the mark of a model reading a script it cannot write.
_ORDINARY_SYMBOLS = frozenset("°©®™²³¹½¼¾%‰+=<>×÷±−#&")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def symbol_noise(text: str) -> int:
    """How many words contain a symbol real text does not have: a stray '@', or a
    character of category Symbol-other/modifier, a non-decimal number (⑧) or an
    unusual math sign (∞) — in any script. Currency signs, °, %, ©, ² and the like
    are ordinary and do not count."""
    noisy = 0
    for token in text.split():
        stray_at = "@" in token and not _EMAIL.search(token)
        odd = any(c not in _ORDINARY_SYMBOLS and (unicodedata.category(c) in ("So", "Sk", "No")
                                                  or (unicodedata.category(c) == "Sm"))
                  for c in token)
        noisy += stray_at or odd
    return noisy


# --------------------------------------------------------------------------- #
# Devanagari: is there any real word in it?
# --------------------------------------------------------------------------- #

# Labels and function words of Hindi, Marathi, Nepali and Sanskrit forms, IDs,
# letters and bills — the vocabulary of the documents this app holds. Not a
# dictionary: just enough that genuine Devanagari text almost always contains one.
_KNOWN = frozenset("""
नाम नाव पता पत्ता तारीख तारिख दिनांक तिथि मिति जन्म संख्या क्रमांक क्रमाँक क्रम भारत सरकार शासन राज्य महाराष्ट्र
जिला जिल्हा तालुका तहसील गाव गांव ग्राम शहर नगर पिता पति पत्नी माता माँ वडील आई लिंग पुरुष पुरूष महिला स्त्री
राशि रुपये रुपए रु कुल कर शुल्क बिल रसीद खाता बैंक शाखा हस्ताक्षर मोहर प्रमाणपत्र प्रमाण पत्र आवेदन आवेदक
दस्तावेज़ दस्तावेज कार्यालय विभाग मंत्रालय अधिकारी पॉलिसी पालिसी बीमा कंपनी कंपनी वर्ष माह महीना दिन समय
है हैं था थी थे का की के को में से पर और या यह वह एक नहीं ना भी तो जो कि कि
आहे आहेत नाही आणि च्या ची चे चा मध्ये साठी पासून हे ते तो ती होते केले
छ छन् हो र को मा ठेगाना नेपाल लागि
अस्ति च अपि इति तत् एव सः तस्य नाम रामः सर्वकारः
""".split())


def devanagari_known_words(text: str) -> tuple[int, int]:
    """(tokens that are recognisable words, Devanagari tokens), counting the word
    without its trailing punctuation."""
    known = total = 0
    for token in _TOKEN.findall(text):
        letters = "".join(c for c in token if languages.char_script(c) == "devanagari")
        if not letters:
            continue
        total += 1
        if token.strip(":;,.") in _KNOWN or letters in _KNOWN:
            known += 1
    return known, total


def devanagari_looks_like_junk(texts: list[str]) -> bool:
    """True for a body of Devanagari text that is not made of words: not one
    recognisable word in four or more tokens, or — with six or more — fewer than one
    in five. (Real forms measure 0.5-0.7; the Devanagari-looking junk a model makes
    of Gujarati or Gurmukhi measures 0-0.11, even when it happens to hold one real
    word such as a copied-over label.) Needs enough text to say so."""
    known = total = 0
    for text in texts:
        k, t = devanagari_known_words(text)
        known, total = known + k, total + t
    return total >= 4 and (known == 0 or (total >= 6 and known / total < 0.2))
