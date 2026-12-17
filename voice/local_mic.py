"""
Recording from THIS computer's own microphone (sounddevice / PortAudio).

Browsers give a page the microphone only on http://localhost or https://. When the
chat is open at http://<this PC's IP>:5000, the browser has no microphone to give —
but the app runs on the same computer, so it can listen itself. voice/routes.py only
ever lets a request from this same computer start it; a phone on the network never can.

    available() -> bool
    start(owner)                     starts listening (raises MicBusy / MicError)
    status(owner) -> {"state", "level", "seconds", "reason"}
                     state: "recording" | "stopped" (it stopped by itself) | "idle"
    stop(owner) -> (samples, reason) 16 kHz mono float32, and why it stopped
    cancel(owner)

It stops by itself after a pause once you have spoken, after VOICE_MAX_SECONDS, or
when nothing is said at all (reason "no_speech"). The audio stays in memory, is
handed to the transcriber and dropped; nothing is written to disk.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
import time

import numpy as np

import config

logger = logging.getLogger(__name__)

TARGET_RATE = 16000
QUIET_SECONDS = 1.6
NO_SPEECH_SECONDS = 9.0
STALE_SECONDS = 120.0       # a finished recording nobody collected is dropped after this


class MicError(RuntimeError):
    """The microphone couldn't be used (shown to the user)."""


class MicBusy(MicError):
    """Someone else is already speaking into this computer's microphone."""


def available() -> bool:
    return config.VOICE_LOCAL_MIC and importlib.util.find_spec("sounddevice") is not None


def _device():
    """config.VOICE_INPUT_DEVICE (a number, or part of the device's name), else the
    Windows default input."""
    wanted = (config.VOICE_INPUT_DEVICE or "").strip()
    if not wanted:
        return None
    return int(wanted) if wanted.isdigit() else wanted


class _Recording:
    def __init__(self, owner: str):
        import sounddevice as sd

        self.owner = owner
        self.chunks: list[np.ndarray] = []
        self.state = "recording"
        self.reason = ""
        self.level = 0.0
        self.started = time.monotonic()
        self.ended = None
        self.heard_at = None
        self.last_loud = self.started
        self.floor = None
        device = _device()
        try:
            info = sd.query_devices(device, kind="input")
            self.rate = int(info["default_samplerate"]) or TARGET_RATE
            self.stream = sd.InputStream(device=device, samplerate=self.rate, channels=1, dtype="float32",
                                         blocksize=int(self.rate * 0.05), callback=self._callback)
            self.stream.start()
        except Exception as exc:
            raise MicError(f"The microphone on this computer couldn't be opened ({exc}).") from exc

    def _end(self, reason: str) -> None:
        if self.state == "recording":
            self.state, self.reason, self.ended = "stopped", reason, time.monotonic()

    def _callback(self, indata, frames, time_info, status) -> None:
        import sounddevice as sd

        if self.state != "recording":
            raise sd.CallbackStop
        block = indata[:, 0].copy()
        self.chunks.append(block)
        rms = float(np.sqrt(np.mean(block * block))) if len(block) else 0.0
        now = time.monotonic()
        elapsed = now - self.started
        if elapsed < 0.4:
            self.floor = rms if self.floor is None else min(self.floor, rms)
        self.level = min(1.0, rms * 10)
        if rms > max(0.012, (self.floor or 0.0) * 3):
            self.last_loud = now
            self.heard_at = self.heard_at or now
        if self.heard_at and now - self.last_loud > QUIET_SECONDS:
            self._end("silence")
        elif not self.heard_at and elapsed > NO_SPEECH_SECONDS:
            self._end("no_speech")
        elif elapsed > config.VOICE_MAX_SECONDS:
            self._end("limit")
        if self.state != "recording":
            raise sd.CallbackStop

    def close(self) -> None:
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass

    def samples(self) -> np.ndarray:
        audio = np.concatenate(self.chunks) if self.chunks else np.zeros(0, dtype=np.float32)
        if self.rate == TARGET_RATE or not len(audio):
            return audio.astype(np.float32)
        count = int(len(audio) * TARGET_RATE / self.rate)
        positions = np.linspace(0, len(audio) - 1, count)
        return np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)


_current: _Recording | None = None
_lock = threading.Lock()


def _drop_stale() -> None:
    global _current
    if _current and _current.state == "stopped" and time.monotonic() - (_current.ended or 0) > STALE_SECONDS:
        _current.close()
        _current = None


def start(owner: str) -> None:
    global _current
    if not available():
        raise MicError("Recording from this computer's microphone isn't available.")
    with _lock:
        _drop_stale()
        if _current is not None:
            if _current.owner != owner:
                raise MicBusy("The microphone is already in use on this computer. Try again in a moment.")
            _current.close()          # the same person starting again: begin afresh
            _current = None
        _current = _Recording(owner)


def status(owner: str) -> dict:
    with _lock:
        rec = _current if _current and _current.owner == owner else None
        if rec is None:
            return {"state": "idle", "level": 0.0, "seconds": 0.0, "reason": ""}
        end = rec.ended or time.monotonic()
        return {"state": rec.state, "level": round(rec.level, 3), "seconds": round(end - rec.started, 1),
                "reason": rec.reason}


def stop(owner: str) -> tuple[np.ndarray, str]:
    """Ends the recording (if it hasn't ended by itself) and hands over its audio."""
    global _current
    with _lock:
        rec = _current if _current and _current.owner == owner else None
        if rec is None:
            raise MicError("Nothing is being recorded. Click the mic and speak.")
        rec._end("click")
        _current = None
    rec.close()
    audio = rec.samples()
    rec.chunks = []
    return audio, rec.reason


def cancel(owner: str) -> None:
    global _current
    with _lock:
        rec = _current if _current and _current.owner == owner else None
        if rec is None:
            return
        rec._end("cancelled")
        _current = None
    rec.close()
    rec.chunks = []
