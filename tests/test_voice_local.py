"""
Voice from THIS computer's own microphone (voice/local_mic.py): used when the chat is open
at http://<this PC's IP>, where the browser has no microphone to give. Only a request
from this same computer may start it. The real microphone is never opened here — a
stand-in sounddevice feeds the recorder instead.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from tests.helpers import add_document, register
from voice import local_mic, routes, transcriber

OTHER_DEVICE = {"REMOTE_ADDR": "192.168.0.50"}


# --------------------------------------------------------------------------- #
# a stand-in sounddevice
# --------------------------------------------------------------------------- #

class _CallbackStop(Exception):
    pass


class _Stream:
    opened = []

    def __init__(self, **kwargs):
        self.kwargs, self.started, self.closed = kwargs, False, False
        _Stream.opened.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True


@pytest.fixture()
def fake_sd(monkeypatch):
    module = types.SimpleNamespace(
        CallbackStop=_CallbackStop, InputStream=_Stream,
        query_devices=lambda device=None, kind=None: {"default_samplerate": 48000.0, "name": "Test mic"})
    monkeypatch.setitem(sys.modules, "sounddevice", module)
    monkeypatch.setattr(local_mic, "available", lambda: True)
    monkeypatch.setattr(local_mic, "_current", None)
    _Stream.opened = []
    return module


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _feed(rec, clock, seconds, loud):
    """Pushes `seconds` of audio through the recorder's callback, 50 ms at a time."""
    block = np.full((int(rec.rate * 0.05), 1), 0.2 if loud else 0.001, dtype=np.float32)
    for _ in range(int(seconds / 0.05)):
        clock.now += 0.05
        try:
            rec._callback(block, len(block), None, None)
        except _CallbackStop:
            return True
    return False


@pytest.fixture()
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(local_mic.time, "monotonic", c)
    return c


# --------------------------------------------------------------------------- #
# the recorder
# --------------------------------------------------------------------------- #

def test_it_stops_by_itself_after_you_pause(fake_sd, clock):
    local_mic.start("u1")
    rec = local_mic._current
    assert rec.stream.started and rec.stream.kwargs["channels"] == 1
    _feed(rec, clock, 0.5, loud=False)          # the room
    _feed(rec, clock, 2.0, loud=True)           # speaking
    assert local_mic.status("u1")["state"] == "recording"
    assert _feed(rec, clock, 2.0, loud=False)   # a pause: done
    assert local_mic.status("u1") | {"level": 0} == {"state": "stopped", "level": 0, "seconds": 4.1, "reason": "silence"}
    audio, reason = local_mic.stop("u1")
    assert reason == "silence" and rec.stream.closed
    assert abs(len(audio) / 16000 - 4.15) < 0.1 and audio.dtype == np.float32   # 48 kHz -> 16 kHz
    assert local_mic.status("u1")["state"] == "idle"


def test_nothing_said_stops_it_as_no_speech(fake_sd, clock):
    local_mic.start("u1")
    assert _feed(local_mic._current, clock, 10, loud=False)
    assert local_mic.stop("u1")[1] == "no_speech"


def test_it_never_runs_past_the_time_limit(fake_sd, clock, monkeypatch):
    monkeypatch.setattr(local_mic.config, "VOICE_MAX_SECONDS", 5)
    local_mic.start("u1")
    assert _feed(local_mic._current, clock, 8, loud=True)
    assert local_mic.status("u1")["reason"] == "limit"


def test_a_click_stops_it(fake_sd, clock):
    local_mic.start("u1")
    _feed(local_mic._current, clock, 1.0, loud=True)
    assert local_mic.stop("u1")[1] == "click"


def test_one_microphone_one_speaker(fake_sd, clock):
    local_mic.start("u1")
    with pytest.raises(local_mic.MicBusy):
        local_mic.start("u2")
    assert local_mic.status("u2")["state"] == "idle"     # can't see someone else's recording
    with pytest.raises(local_mic.MicError):
        local_mic.stop("u2")
    local_mic.cancel("u1")
    assert _Stream.opened[0].closed
    local_mic.start("u2")                                # free again


def test_a_failing_microphone_is_reported(fake_sd, monkeypatch):
    def broken(**kwargs):
        raise OSError("device unavailable")
    monkeypatch.setattr(fake_sd, "InputStream", broken)
    with pytest.raises(local_mic.MicError, match="couldn't be opened"):
        local_mic.start("u1")


# --------------------------------------------------------------------------- #
# who may use it
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("address, allowed", [
    ("127.0.0.1", True), ("::1", True), ("::ffff:127.0.0.1", True),
    ("192.168.0.50", False), ("10.1.2.3", False), (None, False), ("not an address", False)])
def test_only_this_computer(address, allowed):
    assert routes.is_this_computer(address) is allowed


def test_this_computers_own_network_address_counts(monkeypatch):
    monkeypatch.setattr(routes, "_own_addresses", lambda: frozenset({"127.0.0.1", "192.168.0.236"}))
    assert routes.is_this_computer("192.168.0.236") is True


# --------------------------------------------------------------------------- #
# the routes
# --------------------------------------------------------------------------- #

@pytest.fixture()
def voice_ok(monkeypatch, fake_sd):
    monkeypatch.setattr(transcriber, "available", lambda: True)
    monkeypatch.setattr(transcriber, "warm_up", lambda: False)
    heard = []

    def fake_transcribe(audio):
        heard.append(audio)
        return {"text": "When does my policy expire?", "language": "en", "language_name": "English", "seconds": 2.0}

    monkeypatch.setattr(transcriber, "transcribe_samples", fake_transcribe)
    return heard


def test_start_listen_stop_gives_the_text(client, voice_ok, clock):
    register(client, "local_voice")
    assert client.post("/api/voice/local/start").get_json() == {"success": True}
    _feed(local_mic._current, clock, 1.5, loud=True)
    status = client.get("/api/voice/local/status").get_json()
    assert status["state"] == "recording" and status["level"] > 0
    data = client.post("/api/voice/local/stop").get_json()
    assert data["success"] and data["text"] == "When does my policy expire?"
    assert len(voice_ok) == 1 and voice_ok[0].dtype == np.float32


def test_silence_is_said_plainly(client, voice_ok, clock):
    register(client, "local_quiet")
    client.post("/api/voice/local/start")
    _feed(local_mic._current, clock, 10, loud=False)
    response = client.post("/api/voice/local/stop")
    assert response.status_code == 422 and "didn't hear anything" in response.get_json()["error"]
    assert voice_ok == []


def test_cancel(client, voice_ok):
    register(client, "local_cancel")
    client.post("/api/voice/local/start")
    assert client.post("/api/voice/local/cancel").get_json() == {"success": True}
    assert client.get("/api/voice/local/status").get_json()["state"] == "idle"


def test_another_device_can_never_use_this_computers_microphone(client, voice_ok):
    register(client, "local_remote")
    for method, url in (("post", "start"), ("get", "status"), ("post", "stop"), ("post", "cancel")):
        response = getattr(client, method)(f"/api/voice/local/{url}", environ_base=OTHER_DEVICE)
        assert response.status_code == 403, url
    assert _Stream.opened == []


def test_it_needs_a_login(client, voice_ok):
    assert client.post("/api/voice/local/start").status_code == 401
    assert _Stream.opened == []


def test_switched_off_in_settings(client, voice_ok, monkeypatch):
    monkeypatch.setattr(local_mic, "available", lambda: False)
    register(client, "local_off")
    assert client.post("/api/voice/local/start").status_code == 503


def test_the_page_says_whether_it_may_use_this_computers_microphone(client, voice_ok):
    user = register(client, "local_page")
    add_document(user, "bill.pdf", "Total: Rs. 500", category="Other")
    assert 'data-local="1"' in client.get("/chat").get_data(as_text=True)
    assert 'data-local="0"' in client.get("/chat", environ_base=OTHER_DEVICE).get_data(as_text=True)
