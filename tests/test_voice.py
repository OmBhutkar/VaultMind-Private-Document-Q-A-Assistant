"""
Voice questions (voice/): the chat's mic. Speech is turned into text on this PC by
faster-whisper from the local model cache, and the text goes to the chat like a typed
question. Most tests use a fake model; one runs the real one on a recorded question
when it is installed here.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

import config
from tests.helpers import add_document, register
from voice import transcriber

WAV = os.path.join(os.path.dirname(__file__), "fixtures", "voice_question.wav")


@pytest.fixture()
def fake_voice(monkeypatch):
    calls = []

    def fake_transcribe(data):
        calls.append(data)
        if data == b"silence":
            return {"text": "", "language": "en", "language_name": "English", "seconds": 2.0}
        if data == b"garbage":
            raise transcriber.VoiceError("That recording couldn't be read. Please try again.")
        return {"text": "When does my policy expire?", "language": "en", "language_name": "English", "seconds": 3.1}

    monkeypatch.setattr(transcriber, "available", lambda: True)
    monkeypatch.setattr(transcriber, "transcribe", fake_transcribe)
    monkeypatch.setattr(transcriber, "warm_up", lambda: True)
    return calls


def _post(client, data, content_type="audio/webm"):
    return client.post("/api/voice/transcribe", data=data, content_type=content_type)


# --------------------------------------------------------------------------- #
# the routes
# --------------------------------------------------------------------------- #

def test_speech_comes_back_as_text(client, fake_voice):
    register(client, "voice_user")
    response = _post(client, b"\x1aE\xdf\xa3 some webm bytes")
    data = response.get_json()
    assert response.status_code == 200 and data["success"]
    assert data["text"] == "When does my policy expire?" and data["language_name"] == "English"
    assert fake_voice == [b"\x1aE\xdf\xa3 some webm bytes"]   # the bytes exactly as recorded


def test_nothing_heard_is_said_plainly(client, fake_voice):
    register(client, "voice_silent")
    response = _post(client, b"silence")
    assert response.status_code == 422 and "couldn't hear" in response.get_json()["error"]


def test_a_bad_recording_is_refused(client, fake_voice):
    register(client, "voice_bad")
    response = _post(client, b"garbage")
    assert response.status_code == 400 and "couldn't be read" in response.get_json()["error"]


def test_a_huge_upload_is_refused_before_it_is_read(client, fake_voice):
    register(client, "voice_huge")
    response = _post(client, b"x" * (10 * 1024 * 1024 + 1))
    assert response.status_code == 413 and fake_voice == []


def test_it_needs_a_login(client, fake_voice):
    assert _post(client, b"audio").status_code == 401
    assert client.post("/api/voice/warmup").status_code == 401
    assert fake_voice == []


def test_warmup(client, fake_voice):
    register(client, "voice_warm")
    assert client.post("/api/voice/warmup").get_json() == {"success": True, "ready": True}


def test_without_the_model_it_is_off(client, monkeypatch):
    monkeypatch.setattr(transcriber, "available", lambda: False)
    register(client, "voice_off")
    assert _post(client, b"audio").status_code == 503
    assert client.post("/api/voice/warmup").status_code == 503
    html = client.get("/chat").get_data(as_text=True)
    assert 'id="micBtn"' not in html and "voice_input.js" not in html and "has-mic" not in html


def test_switched_off_in_settings(monkeypatch):
    monkeypatch.setattr(config, "VOICE_ENABLED", False)
    assert transcriber.available() is False


# --------------------------------------------------------------------------- #
# the chat pages
# --------------------------------------------------------------------------- #

def test_the_mic_sits_at_the_start_of_the_message_box(client, fake_voice):
    user = register(client, "voice_pages")
    record = add_document(user, "bill.pdf", "Total: Rs. 500", category="Other")
    for url in ("/chat", f"/shared/{record['document_id']}/chat"):
        html = client.get(url).get_data(as_text=True)
        box = html[html.index('class="composer-box has-mic"'):]
        assert box.index('id="micBtn"') < box.index('id="questionInput"') < box.index('id="sendBtn"')
        assert 'aria-label="Speak your question"' in html and "🎤 to speak" in html
        assert "css/voice_input.css" in html
        assert html.index("js/chat.js") < html.index("js/voice_input.js")   # it uses window.ChatComposer


# --------------------------------------------------------------------------- #
# language handling
# --------------------------------------------------------------------------- #

def test_a_language_outside_the_list_is_read_as_the_closest_allowed_one(monkeypatch):
    monkeypatch.setattr(config, "VOICE_LANGUAGES", ["en", "hi", "mr"])
    urdu = SimpleNamespace(language="ur", all_language_probs=[("ur", 0.6), ("hi", 0.3), ("en", 0.05)])
    assert transcriber._closest_allowed(urdu) == "hi"     # Hindi heard as Urdu: written in Devanagari
    hindi = SimpleNamespace(language="hi", all_language_probs=[("hi", 0.9)])
    assert transcriber._closest_allowed(hindi) is None    # already fine: no second pass


def test_too_short_and_too_long_recordings(monkeypatch):
    import numpy as np

    monkeypatch.setattr(transcriber, "_decode", lambda data: np.zeros(int(len(data))))
    with pytest.raises(transcriber.VoiceError, match="too short"):
        transcriber.transcribe(b"x" * 1000)                                   # 0.06 s
    with pytest.raises(transcriber.VoiceError, match="under"):
        transcriber.transcribe(b"x" * (transcriber.SAMPLE_RATE * (config.VOICE_MAX_SECONDS + 5)))
    with pytest.raises(transcriber.VoiceError, match="Nothing"):
        transcriber.transcribe(b"")


# --------------------------------------------------------------------------- #
# the real model, offline
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not transcriber.available(), reason="faster-whisper or its model is not on this computer")
def test_the_real_model_turns_a_spoken_question_into_text(client):
    register(client, "voice_real")
    with open(WAV, "rb") as f:
        response = _post(client, f.read(), "audio/wav")
    data = response.get_json()
    assert response.status_code == 200, data
    assert data["language"] == "en"
    assert "health insurance" in data["text"].lower() and "expire" in data["text"].lower()
