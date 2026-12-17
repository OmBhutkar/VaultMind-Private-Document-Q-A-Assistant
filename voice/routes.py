"""
    POST /api/voice/warmup       start loading the voice model (the mic was just pressed)
                                 -> {"success", "ready"}
    POST /api/voice/transcribe   body: the recording itself (audio/webm, audio/ogg, audio/mp4…)
                                 -> {"success", "text", "language", "language_name", "seconds"}

Recording from this computer's own microphone (voice/local_mic.py) — for a page open at
http://<this PC's IP>, where the browser has no microphone to give:

    POST /api/voice/local/start  start listening
    GET  /api/voice/local/status -> {"state": "recording"|"stopped"|"idle", "level", "seconds"}
    POST /api/voice/local/stop   -> the same as /api/voice/transcribe
    POST /api/voice/local/cancel

Signed-in users only, and the local microphone only for a request that comes from this
same computer (never from a phone or another PC on the network). Recordings are turned
into text in memory and dropped; never stored or sent anywhere (voice/transcriber.py).
Templates get `voice_enabled` (show the mic) and `voice_local` (this page may use this
computer's microphone).
"""

from __future__ import annotations

import functools
import ipaddress
import socket

from flask import Blueprint, jsonify, request

import config
from modules import security
from voice import local_mic, transcriber

bp = Blueprint("voice", __name__)

MAX_BYTES = 10 * 1024 * 1024   # a minute of compressed speech is well under 1 MB


def _error(message: str, status: int):
    return jsonify({"success": False, "error": message}), status


@functools.lru_cache(maxsize=1)
def _own_addresses() -> frozenset[str]:
    """Every address of this computer: loopback plus its network addresses."""
    addresses = {"127.0.0.1", "::1"}
    try:
        host = socket.gethostname()
        addresses.update(info[4][0] for info in socket.getaddrinfo(host, None))
        addresses.update(socket.gethostbyname_ex(host)[2])
    except OSError:
        pass
    try:   # the address used to reach the network (no packet is sent)
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("10.255.255.255", 1))
        addresses.add(probe.getsockname()[0])
        probe.close()
    except OSError:
        pass
    return frozenset(a.split("%")[0] for a in addresses)


def is_this_computer(address: str | None) -> bool:
    if not address:
        return False
    address = address.removeprefix("::ffff:")
    try:
        if ipaddress.ip_address(address).is_loopback:
            return True
    except ValueError:
        return False
    return address in _own_addresses()


def _local_allowed() -> bool:
    return (transcriber.available() and local_mic.available()
            and is_this_computer(request.remote_addr))


@bp.app_context_processor
def inject_voice_enabled() -> dict:
    try:
        enabled = transcriber.available()
        local = enabled and _local_allowed()
    except Exception:
        enabled = local = False
    return {"voice_enabled": enabled, "voice_local": local, "voice_max_seconds": config.VOICE_MAX_SECONDS}


@bp.route("/api/voice/warmup", methods=["POST"])
@security.api_login_required
def warmup():
    if not transcriber.available():
        return _error("Voice questions aren't set up on this computer.", 503)
    return jsonify({"success": True, "ready": transcriber.warm_up()})


def _answer(run):
    try:
        result = run()
    except transcriber.VoiceUnavailable as exc:
        return _error(str(exc), 503)
    except transcriber.VoiceError as exc:
        return _error(str(exc), 400)
    if not result["text"]:
        return _error("I couldn't hear a question. Please try again, a little closer to the mic.", 422)
    return jsonify({"success": True, **result})


@bp.route("/api/voice/transcribe", methods=["POST"])
@security.api_login_required
def transcribe():
    if not transcriber.available():
        return _error("Voice questions aren't set up on this computer.", 503)
    if (request.content_length or 0) > MAX_BYTES:
        return _error("That recording is too long. Please ask a shorter question.", 413)
    data = request.get_data(cache=False)
    if len(data) > MAX_BYTES:
        return _error("That recording is too long. Please ask a shorter question.", 413)
    return _answer(lambda: transcriber.transcribe(data))


# --------------------------------------------------------------------------- #
# this computer's own microphone
# --------------------------------------------------------------------------- #

def _local_check():
    if not transcriber.available():
        return _error("Voice questions aren't set up on this computer.", 503)
    if not local_mic.available():
        return _error("Recording from this computer's microphone is switched off.", 503)
    if not is_this_computer(request.remote_addr):
        return _error("This computer's microphone can only be used from this computer.", 403)
    return None


@bp.route("/api/voice/local/start", methods=["POST"])
@security.api_login_required
def local_start():
    problem = _local_check()
    if problem:
        return problem
    try:
        local_mic.start(security.current_user_id())
    except local_mic.MicBusy as exc:
        return _error(str(exc), 409)
    except local_mic.MicError as exc:
        return _error(str(exc), 503)
    transcriber.warm_up()      # the model loads while you speak
    return jsonify({"success": True})


@bp.route("/api/voice/local/status")
@security.api_login_required
def local_status():
    problem = _local_check()
    if problem:
        return problem
    return jsonify({"success": True, **local_mic.status(security.current_user_id())})


@bp.route("/api/voice/local/stop", methods=["POST"])
@security.api_login_required
def local_stop():
    problem = _local_check()
    if problem:
        return problem
    try:
        audio, reason = local_mic.stop(security.current_user_id())
    except local_mic.MicError as exc:
        return _error(str(exc), 409)
    if reason == "no_speech":
        return _error("I didn't hear anything. Check that your microphone is on, then click the mic and speak.", 422)
    return _answer(lambda: transcriber.transcribe_samples(audio))


@bp.route("/api/voice/local/cancel", methods=["POST"])
@security.api_login_required
def local_cancel():
    problem = _local_check()
    if problem:
        return problem
    local_mic.cancel(security.current_user_id())
    return jsonify({"success": True})
