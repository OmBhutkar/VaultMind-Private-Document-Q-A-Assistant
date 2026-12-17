"""
Voice questions: the chat's mic button. Speech becomes text on this PC (faster-whisper,
from the local model cache) and is sent to the chat like a typed question.

    transcriber.py   loading the model and turning audio into text
    routes.py        POST /api/voice/transcribe, POST /api/voice/warmup
"""
