"""
Local machine translation, so a question in an Indian language works over
documents in another language — e.g. a Marathi question about an English PDF.

Why this exists: IndicBERT is an encoder. It can rank and match Indian-
language text but cannot translate or write an answer, and the small local
chat model (Qwen 1.5B) cannot translate Marathi at all (it turned "how many
teams are taking part" into "how many parties ... election"). Without a
bridge, the Marathi question matched nothing in the English text and the
model answered "not found".

The bridge is NLLB-200 (distilled, 600M) run by ctranslate2 in int8 on the
CPU, with no external API — questions and answers stay on this machine:

    Marathi question --to_english--> English question --> the normal pipeline
    English answer   --from_english--> Marathi answer

Translation can damage exactly the values a document assistant must not
damage (the small chat model, tried first, turned "21-Mar-2027" into
"21-May-2027"), so from_english() refuses any translation that lost or
changed a number or a letters+digits identifier — the caller then shows the
English answer instead. It cannot check words, so a changed month NAME would
pass (NLLB translated every date in testing correctly); that is why a
translated answer always keeps its English original, which the chat shows
under "How this was answered".

get_translator() is None when translation is off or the model isn't
downloaded; everything then works as before, just without the bridge.

One-time setup (downloads ~2.5 GB and converts it to ~0.6 GB):
    py -m modules.translation download
"""

from __future__ import annotations

import logging
import os
import re
import threading
from collections import Counter
from functools import lru_cache

import config
from indicbert.scripts import detect_languages

logger = logging.getLogger(__name__)

# NLLB language codes for every Indian language IndicBERT covers.
NLLB_CODES = {
    "Hindi": "hin_Deva", "Marathi": "mar_Deva", "Bengali": "ben_Beng", "Assamese": "asm_Beng",
    "Punjabi": "pan_Guru", "Gujarati": "guj_Gujr", "Odia": "ory_Orya", "Tamil": "tam_Taml",
    "Telugu": "tel_Telu", "Kannada": "kan_Knda", "Malayalam": "mal_Mlym",
}
ENGLISH = "eng_Latn"

# Devanagari is shared by Hindi and Marathi, so the script can't say which.
# Function words that exist in only one of them can. (A wrong source tag
# barely matters — the encoder reads the words themselves — but the TARGET
# language of a translated answer has to be right.)
_MARATHI_WORDS = {"आहे", "आहेत", "नाही", "काय", "किती", "कधी", "कुठे", "कोण", "कोणत्या", "माझा",
                  "माझी", "माझे", "मला", "आणि", "होते", "मध्ये", "साठी", "सांगा", "कसे", "कसा"}
_HINDI_WORDS = {"है", "हैं", "नहीं", "क्या", "कितना", "कितनी", "कितने", "कब", "कहाँ", "कहां",
                "कौन", "मेरा", "मेरी", "मेरे", "मुझे", "और", "में", "बताओ", "बताइए", "कैसे"}
_DEVANAGARI_WORD = re.compile(r"[ऀ-ॿ]+")


class TranslationError(RuntimeError):
    """Any failure to translate; callers fall back to the untranslated text."""


def indian_language(text: str) -> str | None:
    """The Indian language `text` is written in ("Marathi", "Tamil", ...), or
    None if it has no Indian-script text. Assamese shares Bengali's script and
    is reported as Bengali; Devanagari is split into Hindi/Marathi by
    _devanagari_language()."""
    languages = [lang for lang in detect_languages(text) if lang != "English"]
    if not languages:
        return None
    label = languages[0]
    if label == "Hindi/Marathi":
        return _devanagari_language(text)
    if label == "Bengali/Assamese":
        return "Bengali"
    return label


def _devanagari_language(text: str) -> str:
    words = _DEVANAGARI_WORD.findall(text)
    marathi = sum(1 for w in words if w in _MARATHI_WORDS)
    hindi = sum(1 for w in words if w in _HINDI_WORDS)
    return "Hindi" if hindi > marathi else "Marathi"


# --------------------------------------------------------------------------- #
# Keeping numbers and identifiers intact
# --------------------------------------------------------------------------- #

_NUMBER = re.compile(r"\d+")  # str patterns match every script's decimal digits
# Mixed letters+digits codes (chassis/engine/account numbers): must survive verbatim.
_IDENTIFIER = re.compile(r"\b(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{5,}\b")


_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d)")


def _numbers(text: str) -> Counter:
    # "5,000" and "५०००" are the same amount, so grouping commas (Indian or
    # Western) are dropped first; int() reads any script's digits and drops
    # leading zeros: "09" == "९".
    return Counter(int(n) for n in _NUMBER.findall(_THOUSANDS_COMMA.sub("", text)))


def values_preserved(source: str, translated: str) -> bool:
    """True if every number and every letters+digits identifier in `source`
    is still in `translated`."""
    if _numbers(source) - _numbers(translated):
        return False
    return all(identifier in translated for identifier in _IDENTIFIER.findall(source))


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #

_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")
_BULLET = re.compile(r"^(\s*(?:[-•*]|\d+[.)])\s+)")
_TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                    "sentencepiece.bpe.model"]


class _NllbTranslator:
    def __init__(self, model_name: str, model_dir: str, compute_type: str):
        import ctranslate2
        from transformers import AutoTokenizer

        if not os.path.isdir(model_dir):
            raise TranslationError(
                f"No converted translation model at {model_dir!r}. "
                f"Run: py -m modules.translation download")
        # The converter copies the tokenizer next to the weights (see
        # download()); the Hugging Face cache is the fallback.
        has_tokenizer = os.path.exists(os.path.join(model_dir, "tokenizer_config.json"))
        # transformers 5 wrongly warns that this (NLLB) tokenizer has a
        # broken Mistral regex; its output is correct, so keep the log clean.
        from transformers.utils import logging as hf_logging
        previous = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_dir if has_tokenizer else model_name, local_files_only=True)
        finally:
            hf_logging.set_verbosity(previous)
        self._translator = ctranslate2.Translator(
            model_dir, device="cpu", compute_type=compute_type, inter_threads=1,
            intra_threads=int(os.environ.get("TRANSLATION_THREADS", os.cpu_count() or 1)))
        self._lock = threading.Lock()

    def translate_segments(self, segments: list[str], source_code: str, target_code: str) -> list[str]:
        sources = []
        for segment in segments:
            pieces = self._tokenizer.convert_ids_to_tokens(
                self._tokenizer.encode(segment, add_special_tokens=False))
            sources.append([source_code] + pieces + ["</s>"])
        try:
            with self._lock:
                results = self._translator.translate_batch(
                    sources, target_prefix=[[target_code]] * len(sources), beam_size=4,
                    max_decoding_length=256, no_repeat_ngram_size=4)
        except Exception as exc:
            raise TranslationError(f"Translation failed: {exc}") from exc
        out = []
        for result in results:
            tokens = result.hypotheses[0]
            if tokens and tokens[0] == target_code:
                tokens = tokens[1:]
            out.append(self._tokenizer.decode(
                self._tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True).strip())
        return out


_translator: _NllbTranslator | None = None
_load_error: str | None = None
_load_lock = threading.Lock()


def get_translator() -> _NllbTranslator | None:
    """The shared translator, or None if disabled/unavailable (see status())."""
    global _translator, _load_error
    if not config.TRANSLATION_ENABLED:
        return None
    if _translator is not None or _load_error is not None:
        return _translator
    with _load_lock:
        if _translator is None and _load_error is None:
            try:
                _translator = _NllbTranslator(
                    config.TRANSLATION_MODEL, config.TRANSLATION_CT2_MODEL_DIR,
                    config.TRANSLATION_COMPUTE_TYPE)
                logger.info("Translator ready: %s", config.TRANSLATION_MODEL)
            except Exception as exc:
                _load_error = str(exc)
                logger.error("Translation unavailable — Indian-language questions about "
                             "documents in another language won't work: %s "
                             "(set it up with: py -m modules.translation download)", exc)
    return _translator


def status() -> dict:
    return {"enabled": config.TRANSLATION_ENABLED, "model": config.TRANSLATION_MODEL,
            "loaded": _translator is not None, "error": _load_error}


def warmup() -> None:
    """Loads the model in the background so the first translation isn't slow."""
    threading.Thread(target=get_translator, name="translation-warmup", daemon=True).start()


def _split(text: str) -> list[tuple[str, str, bool]]:
    """(leading bullet, sentence, starts a new line) for each sentence of
    `text`. NLLB is trained on sentences: a whole paragraph in one go is
    where it skips or repeats things."""
    parts = []
    for line in text.splitlines():
        bullet = _BULLET.match(line)
        prefix = bullet.group(1) if bullet else ""
        body = line[len(prefix):].strip()
        sentences = _SENTENCE_END.split(body) if body else [""]
        for i, sentence in enumerate(sentences):
            parts.append((prefix if i == 0 else "", sentence, i == 0))
    return parts


@lru_cache(maxsize=512)
def _translate(text: str, source_code: str, target_code: str) -> str:
    translator = get_translator()
    if translator is None:
        raise TranslationError("Translation is not available.")
    parts = _split(text)
    wanted = [i for i, (_, sentence, _) in enumerate(parts) if sentence]
    translated = translator.translate_segments(
        [parts[i][1] for i in wanted], source_code, target_code) if wanted else []
    by_index = dict(zip(wanted, translated))
    lines, current = [], ""
    for i, (prefix, sentence, new_line) in enumerate(parts):
        if new_line and i:
            lines.append(current)
            current = ""
        piece = prefix + by_index.get(i, sentence)
        current = f"{current} {piece}" if current else piece
    lines.append(current)
    return "\n".join(lines).strip()


def to_english(text: str, language: str | None = None) -> str | None:
    """`text` in English, or None if it can't be translated. `language` is
    indian_language(text) when already known."""
    language = language or indian_language(text)
    if language not in NLLB_CODES or not (text or "").strip():
        return None
    try:
        english = _translate(text.strip(), NLLB_CODES[language], ENGLISH)
    except TranslationError:
        logger.exception("Could not translate the question to English")
        return None
    return english or None


def from_english(text: str, language: str) -> str | None:
    """English `text` in `language`, or None if it can't be translated — or if
    the translation lost or changed a number or identifier (values_preserved):
    a wrong date or ID is worse than an answer left in English."""
    if language not in NLLB_CODES or not (text or "").strip():
        return None
    try:
        translated = _translate(text.strip(), ENGLISH, NLLB_CODES[language])
    except TranslationError:
        logger.exception("Could not translate the answer to %s", language)
        return None
    if not translated:
        return None
    if not values_preserved(text, translated):
        logger.warning("Dropped a %s translation that changed a number or identifier: %r -> %r",
                       language, text, translated)
        return None
    return translated


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["download"]:
        from ctranslate2.converters import TransformersConverter
        from huggingface_hub import snapshot_download

        # Without Windows Developer Mode the hub falls back to copying files
        # instead of symlinking them, and its parallel download can trip over
        # itself the first time (WinError 1314); the files are already
        # fetched, so a second pass only has to finish the bookkeeping.
        for attempt in (1, 2):
            try:
                path = snapshot_download(config.TRANSLATION_MODEL,
                                         allow_patterns=["*.json", "pytorch_model.bin", "*.model"])
                break
            except OSError:
                if attempt == 2:
                    raise
        print(f"Downloaded {config.TRANSLATION_MODEL} -> {path}")
        print(f"Converting to ctranslate2 ({config.TRANSLATION_COMPUTE_TYPE}) -> "
              f"{config.TRANSLATION_CT2_MODEL_DIR} ...")
        TransformersConverter(config.TRANSLATION_MODEL, copy_files=_TOKENIZER_FILES).convert(
            config.TRANSLATION_CT2_MODEL_DIR, quantization=config.TRANSLATION_COMPUTE_TYPE,
            force=True)
        print("Done.")
    else:
        print("usage: py -m modules.translation download")
