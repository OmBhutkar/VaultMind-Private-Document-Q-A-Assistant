"""
IndicBERT through the hosted API (config.INDICBERT_API_URL), so re-ranking an
Indian-language question's search results does not run a BERT model on this CPU.

The API, as measured (it publishes no documentation):

    GET  /healthz       -> {"status": "ok"}                              (no key needed)
    POST /embeddings    Authorization: Bearer <INDICBERT_API_KEY>
                        {"texts": ["...", ...]}
                     -> {"model": "ai4bharat/indic-bert", "dimensions": 768,
                         "embeddings": [[768 floats], ...], "token_counts": [...]}
    limits:  1-8 texts per request; EACH text at most 128 tokens (422 "Each text must
             fit within 128 tokens": ~400 characters of Hindi/Marathi/Tamil, far fewer
             of English full of IDs and numbers); ONE request at a time (a second one in
             flight gets 429); a burst of ~30 requests, then 429 "Retry-After: 1".

So a retrieved chunk (~1000 characters) is cut into short word-aligned windows, each
window gets one vector, and the chunk scores as its best window — how close its most
relevant part is to the question (cosine similarity). That is a different signal from
the local model's word-by-word match over 256 tokens (indicbert/service.IndicBERT.
match_scores), and a different, older model (v1): indicbert/evaluate.py compares them.
match_scores() has the local model's signature, so modules/retrieval needs no change.

Sent to the API: the question, and the text of the top retrieved chunks
(config.INDICBERT_RERANK_TOP_N) — only for questions in an Indian script whose results
contain Indian-script text. Nothing for English questions, nothing at upload. Window
vectors are kept in memory (document text does not change), so asking about the same
documents again sends only the question: one request.

Every failure (timeout, HTTP error, rate limit, unexpected reply) raises
IndicBERTAPIError; indicbert/service catches it and falls back to the local model.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict

import numpy as np
import requests

import config

logger = logging.getLogger("indicbert")

HEALTH_TTL = 30.0         # seconds a health check result is trusted
MAX_TEXTS = 8             # texts per request (the API's limit)
MAX_BODY_BYTES = 16_000   # per request: 8 x 400 Devanagari characters measured fine
WINDOW_CHARS = 280        # one window: well inside 128 tokens for Indian scripts
MAX_WINDOWS = 4           # per chunk: ~1100 characters, a whole chunk
MAX_RETRY_WAIT = 2.0      # seconds: the longest "rate limit, retry after" worth waiting for
CACHE_SIZE = 8192         # window vectors kept in memory (~25 MB)


class IndicBERTAPIError(RuntimeError):
    """The hosted API could not answer; the caller falls back."""


class _TooLong(IndicBERTAPIError):
    """422: a text in the request is over the API's 128-token limit."""


def windows(text: str, size: int = WINDOW_CHARS, limit: int = MAX_WINDOWS) -> list[str]:
    """`text` as up to `limit` pieces of at most `size` characters, cut between
    words (a single word longer than that is cut inside)."""
    pieces, current = [], ""
    for word in (text or "").split():
        while len(word) > size:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:size])
            word = word[size:]
        if current and len(current) + 1 + len(word) > size:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
        if len(pieces) >= limit:
            return pieces[:limit]
    if current:
        pieces.append(current)
    return pieces[:limit] or [" "]


class IndicBERTAPIClient:
    def __init__(self, url: str, key: str, timeout: float):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"Authorization": f"Bearer {key}"})
        self._health: tuple[float, bool] | None = None
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()   # window text -> vector
        self._lock = threading.Lock()       # the cache and the health state
        self._request_lock = threading.Lock()  # the API allows one request at a time

    # -- health ------------------------------------------------------------ #

    def healthy(self) -> bool:
        """GET /healthz, remembered for HEALTH_TTL seconds (one request per
        half-minute, not one per question)."""
        now = time.monotonic()
        with self._lock:
            if self._health and now - self._health[0] < HEALTH_TTL:
                return self._health[1]
        try:
            response = self._session.get(f"{self.url}/healthz", timeout=self.timeout)
            ok = response.ok and response.json().get("status") == "ok"
        except (requests.RequestException, ValueError):
            ok = False
        with self._lock:
            self._health = (now, ok)
        return ok

    def mark_unhealthy(self) -> None:
        """A live call failed: skip the API until the next health check."""
        with self._lock:
            self._health = (time.monotonic(), False)

    # -- one request ------------------------------------------------------- #

    def _post(self, texts: list[str]) -> np.ndarray:
        with self._request_lock:
            for attempt in (1, 2):
                try:
                    response = self._session.post(f"{self.url}/embeddings", json={"texts": texts},
                                                  timeout=self.timeout)
                except requests.RequestException as exc:
                    raise IndicBERTAPIError(f"request failed: {exc.__class__.__name__}") from exc
                if response.status_code != 429 or attempt == 2:
                    break
                try:
                    wait = float(response.headers.get("Retry-After") or 1)
                except ValueError:
                    wait = 1.0
                if wait > MAX_RETRY_WAIT:
                    break
                time.sleep(wait)
        if response.status_code == 422 and "128 tokens" in response.text:
            raise _TooLong("a text is over 128 tokens")
        if response.status_code == 429:
            raise IndicBERTAPIError("rate limit reached")
        if response.status_code != 200:
            raise IndicBERTAPIError(f"HTTP {response.status_code}")
        try:
            vectors = np.array(response.json()["embeddings"], dtype=np.float32)
        except (ValueError, KeyError, TypeError) as exc:
            raise IndicBERTAPIError("unexpected reply") from exc
        if vectors.ndim != 2 or len(vectors) != len(texts):
            raise IndicBERTAPIError("unexpected reply: not one vector per text")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.all(norms > 0):
            raise IndicBERTAPIError("unexpected reply: empty vector")
        return vectors / norms

    def _one(self, text: str, depth: int = 0) -> np.ndarray:
        """One text's vector; a text over the token limit (English full of IDs can be)
        is halved, and the halves' vectors averaged."""
        try:
            return self._post([text])[0]
        except _TooLong:
            if depth >= 3 or len(text) < 20:
                raise
            middle = text.rfind(" ", 0, len(text) // 2) + 1 or len(text) // 2
            mean = self._one(text[:middle], depth + 1) + self._one(text[middle:], depth + 1)
            return mean / np.linalg.norm(mean)

    def embed(self, texts: list[str]) -> np.ndarray:
        """One L2-normalised vector per text (each at most ~128 tokens), in as few
        requests as the API's limits allow, one after another."""
        texts = [(text or "").strip() or " " for text in texts]
        batches, batch, size = [], [], 0
        for text in texts:
            cost = len(json.dumps(text).encode())
            if batch and (len(batch) == MAX_TEXTS or size + cost > MAX_BODY_BYTES):
                batches.append(batch)
                batch, size = [], 0
            batch.append(text)
            size += cost
        batches.append(batch)
        parts = []
        for batch in batches:
            try:
                parts.append(self._post(batch))
            except _TooLong:  # which text is too long, the API does not say: one by one
                parts.append(np.array([self._one(text) for text in batch]))
        return np.concatenate(parts)

    # -- what modules/retrieval calls -------------------------------------- #

    def match_scores(self, question: str, passages: list[str], ignore: set[str] = frozenset(),
                     layer: int | None = None) -> list[float]:
        """
        How close each passage's best window is to the question, in [0, 1] (cosine
        similarity mapped from [-1, 1]). Words in `ignore` (question words like
        "what"/"क्या") are left out of the question first, as the local model ignores
        them; `layer` only makes this a drop-in for the local model.
        """
        if not passages:
            return []
        kept = " ".join(word for word in question.split() if word.strip("?!.,:;").lower() not in ignore)
        question = windows(kept or question, limit=1)[0]
        passage_windows = [windows(passage) for passage in passages]

        with self._lock:
            missing = list(dict.fromkeys(w for ws in passage_windows for w in ws if w not in self._cache))
        vectors = self.embed([question, *missing])  # the question rides along with the new windows
        question_vector = vectors[0]
        with self._lock:
            for window, vector in zip(missing, vectors[1:]):
                self._cache[window] = vector
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
            window_vectors = [np.array([self._cache[w] for w in ws]) for ws in passage_windows]
        return [float((1.0 + (ws @ question_vector).max()) / 2.0) for ws in window_vectors]


_client: IndicBERTAPIClient | None = None
_client_lock = threading.Lock()


def get_client() -> IndicBERTAPIClient | None:
    """The shared API client, or None when the API is not configured (provider not
    "api", or no key)."""
    global _client
    if config.INDICBERT_PROVIDER != "api" or not config.INDICBERT_API_KEY:
        return None
    with _client_lock:
        if _client is None:
            _client = IndicBERTAPIClient(config.INDICBERT_API_URL, config.INDICBERT_API_KEY,
                                         config.INDICBERT_API_TIMEOUT)
    return _client
