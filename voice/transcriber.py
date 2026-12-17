"""
Speech to text on this PC, with faster-whisper.

    status() -> {"enabled", "installed", "model_cached", "loaded", "error"}
    available() -> bool          installed, enabled and the model is in the local cache
    warm_up()                    loads the model in the background (the mic was pressed)
    transcribe(data: bytes) -> {"text", "language", "language_name", "seconds"}

The model (config.VOICE_MODEL, "small" = Systran/faster-whisper-small, ~460 MB) is
opened from config.VOICE_MODEL_DIR (models/faster-whisper-small), put there once by

    py -m voice.transcriber download

or else from the Hugging Face cache under models/, with local_files_only=True: if it
is in neither place the feature is simply off, nothing is downloaded. The audio arrives from the browser as a
short recording (webm/ogg/mp4), is decoded in memory and never written to disk or sent
anywhere; transcripts are not logged.

Whisper detects the spoken language itself. When it lands outside
config.VOICE_LANGUAGES (Hindi heard as Urdu, say) the audio is read again as the
closest allowed language, so the text always comes out in a script the app handles.
"""

from __future__ import annotations

import functools
import importlib.util
import io
import logging
import os
import re
import threading
import time

import config

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MIN_SECONDS = 0.4

LANGUAGE_NAMES = {
    "en": "English", "hi": "Hindi", "mr": "Marathi", "ta": "Tamil", "te": "Telugu", "kn": "Kannada",
    "ml": "Malayalam", "bn": "Bengali", "gu": "Gujarati", "pa": "Punjabi", "ur": "Urdu", "ne": "Nepali",
    "sa": "Sanskrit", "or": "Odia", "as": "Assamese",
}

_model = None
_load_error: str | None = None
_load_lock = threading.Lock()
_run_lock = threading.Lock()      # one transcription at a time: it uses every CPU thread it gets
_warm_lock = threading.Lock()
_warming = False


class VoiceError(RuntimeError):
    """Shown to the user (bad or empty recording)."""


class VoiceUnavailable(VoiceError):
    """faster-whisper or its model isn't here, or voice is switched off."""


def _repo() -> str:
    name = config.VOICE_MODEL
    return name if "/" in name else f"Systran/faster-whisper-{name}"


@functools.lru_cache(maxsize=1)   # every page asks (voice_enabled); the answer doesn't change
def _installed() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def _in_models_folder() -> bool:
    return os.path.isfile(os.path.join(config.VOICE_MODEL_DIR, "model.bin"))


@functools.lru_cache(maxsize=1)
def _model_cached() -> bool:
    if _in_models_folder():
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
        found = try_to_load_from_cache(_repo(), "model.bin")
        return isinstance(found, str)
    except Exception:
        return False


def download() -> str:
    """The model into config.VOICE_MODEL_DIR, once (~460 MB for "small")."""
    from huggingface_hub import snapshot_download

    os.makedirs(config.VOICE_MODEL_DIR, exist_ok=True)
    return snapshot_download(_repo(), local_dir=config.VOICE_MODEL_DIR,
                             allow_patterns=["config.json", "model.bin", "tokenizer.json",
                                             "vocabulary.*", "preprocessor_config.json"])


def status() -> dict:
    return {"enabled": config.VOICE_ENABLED, "installed": _installed(), "model_cached": _model_cached(),
            "loaded": _model is not None, "error": _load_error}


def available() -> bool:
    return config.VOICE_ENABLED and _load_error is None and _installed() and _model_cached()


def _load():
    global _model, _load_error
    with _load_lock:
        if _model is not None:
            return _model
        if not available():
            raise VoiceUnavailable("Voice questions aren't set up on this computer.")
        started = time.perf_counter()
        try:
            from faster_whisper import WhisperModel
            source = config.VOICE_MODEL_DIR if _in_models_folder() else config.VOICE_MODEL
            _model = WhisperModel(source, device="cpu", compute_type="int8",
                                  cpu_threads=config.VOICE_THREADS, local_files_only=True)
        except Exception as exc:   # a broken cache or install: switch the feature off, say why once
            _load_error = f"{type(exc).__name__}: {exc}"
            logger.error("Voice model could not be loaded: %s", _load_error)
            raise VoiceUnavailable("The voice model could not be loaded on this computer.") from exc
        logger.info("[VOICE] model %s loaded in %.1fs", config.VOICE_MODEL, time.perf_counter() - started)
        return _model


def warm_up() -> bool:
    """Starts loading the model in the background; True once it is ready."""
    global _warming
    if _model is not None:
        return True
    if not available():
        return False
    with _warm_lock:
        if _warming:
            return False
        _warming = True

    def run():
        global _warming
        try:
            _load()
        except VoiceUnavailable:
            pass
        finally:
            _warming = False

    threading.Thread(target=run, name="voice-warmup", daemon=True).start()
    return False


def _decode(data: bytes):
    from faster_whisper.audio import decode_audio
    try:
        return decode_audio(io.BytesIO(data), sampling_rate=SAMPLE_RATE)
    except Exception as exc:
        raise VoiceError("That recording couldn't be read. Please try again.") from exc


def _closest_allowed(info) -> str | None:
    allowed = [code for code in config.VOICE_LANGUAGES if code]
    if not allowed or info.language in allowed:
        return None
    ranked = [(prob, code) for code, prob in (info.all_language_probs or []) if code in allowed]
    return max(ranked)[1] if ranked else allowed[0]


def _run(model, audio, language: str | None):
    segments, info = model.transcribe(audio, language=language, beam_size=5, vad_filter=True,
                                      condition_on_previous_text=False, without_timestamps=True)
    # Drop what Whisper says over silence or noise ("Thank you.", "♪").
    kept = [s.text.strip() for s in segments
            if s.text.strip() and not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)]
    return " ".join(kept), info


def transcribe(data: bytes) -> dict:
    """A recording from the browser (webm/ogg/mp4/wav bytes)."""
    if not data:
        raise VoiceError("Nothing was recorded.")
    return transcribe_samples(_decode(data))


def transcribe_samples(audio) -> dict:
    """16 kHz mono float32 samples — decoded from the browser, or recorded from this
    PC's own microphone (voice/local_mic.py)."""
    seconds = len(audio) / SAMPLE_RATE
    if seconds < MIN_SECONDS:
        raise VoiceError("That was too short. Hold on a moment longer and speak your question.")
    if seconds > config.VOICE_MAX_SECONDS + 2:
        raise VoiceError(f"Please keep a voice question under {config.VOICE_MAX_SECONDS} seconds.")
    model = _load()
    started = time.perf_counter()
    with _run_lock:
        text, info = _run(model, audio, None)
        fallback = _closest_allowed(info)
        language = info.language
        if fallback:
            text, _ = _run(model, audio, fallback)
            language = fallback
    text = re.sub(r"\s+", " ", text).strip()
    logger.info("[VOICE] %.1fs of audio -> %d characters (%s) in %.1fs",
                seconds, len(text), language, time.perf_counter() - started)
    return {"text": text, "language": language, "language_name": LANGUAGE_NAMES.get(language, language),
            "seconds": round(seconds, 1)}


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["download"]:
        print(f"Downloaded {_repo()} -> {download()}")
    else:
        print("usage: py -m voice.transcriber download")
