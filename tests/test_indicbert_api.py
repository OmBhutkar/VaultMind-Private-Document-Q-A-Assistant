"""
IndicBERT through the hosted API (indicbert/api_client.py), with the local model as
its safety net (indicbert/service.get_indicbert): no network here — the HTTP layer is
faked with the API's measured behaviour (8 texts, 128 tokens, one request at a time,
429 Retry-After).
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

import config
from indicbert import api_client, service
from indicbert.api_client import IndicBERTAPIClient, IndicBERTAPIError, windows
from modules import retrieval


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None, text=""):
        self.status_code, self._body, self.headers, self.text = status, body, headers or {}, text
        self.ok = status == 200

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def vector_for(text: str) -> list[float]:
    """A deterministic 4-d 'embedding': texts mentioning पॉलिसी point one way."""
    return [1.0, 0.1, 0.0, 0.0] if "पॉलिसी" in text else [0.0, 0.1, 1.0, 0.0]


class FakeAPI:
    """What the hosted API does, as measured."""

    def __init__(self, fail_first=0, too_long_over=None):
        self.requests, self.fail_first, self.too_long_over = [], fail_first, too_long_over

    def post(self, url, json=None, timeout=None):
        texts = json["texts"]
        self.requests.append(texts)
        if self.fail_first:
            self.fail_first -= 1
            return FakeResponse(429, {"detail": "Rate limit reached"}, {"Retry-After": "0"})
        if not 1 <= len(texts) <= 8:
            return FakeResponse(422, {"detail": "expected 1 to 8 texts"}, text="1 to 8")
        if self.too_long_over and any(len(t) > self.too_long_over for t in texts):
            return FakeResponse(422, {"detail": "Each text must fit within 128 tokens"},
                                text='{"detail":"Each text must fit within 128 tokens"}')
        return FakeResponse(200, {"embeddings": [vector_for(t) for t in texts]})

    def get(self, url, timeout=None):
        return FakeResponse(200, {"status": "ok"})


@pytest.fixture()
def client(monkeypatch):
    fake = FakeAPI()
    api = IndicBERTAPIClient("https://example.invalid", "test-key", timeout=1)
    monkeypatch.setattr(api, "_session", fake)
    api.fake = fake
    return api


# --------------------------------------------------------------------------- #
# windows
# --------------------------------------------------------------------------- #

def test_windows_cut_between_words_and_stay_short():
    text = " ".join(["पॉलिसी"] * 200)
    pieces = windows(text, size=100, limit=4)
    assert len(pieces) == 4
    assert all(len(p) <= 100 for p in pieces)
    assert all(not p.startswith(" ") and "  " not in p for p in pieces)


def test_a_word_longer_than_a_window_is_cut_inside():
    assert windows("x" * 250, size=100, limit=4) == ["x" * 100, "x" * 100, "x" * 50]


def test_empty_text_is_one_blank_window():
    assert windows("") == [" "]


# --------------------------------------------------------------------------- #
# the client
# --------------------------------------------------------------------------- #

def test_scores_rank_the_matching_passage_first(client):
    scores = client.match_scores("पॉलिसी क्रमांक काय आहे?", ["पॉलिसी क्रमांक: 12345", "वीज बिल 1735 रुपये"])
    assert scores[0] > scores[1]
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_a_passage_scores_as_its_best_window(client):
    long_passage = "वीज बिल " * 60 + " पॉलिसी"  # the match is only in its last window
    scores = client.match_scores("पॉलिसी", [long_passage, "वीज बिल"])
    assert scores[0] > scores[1]


def test_at_most_eight_texts_per_request_one_after_another(client):
    client.match_scores("पॉलिसी", [f"दस्तऐवज {i} पॉलिसी" for i in range(12)])
    assert [len(r) for r in client.fake.requests] == [8, 5]


def test_passages_are_cached_so_asking_again_sends_only_the_question(client):
    passages = ["पॉलिसी क्रमांक: 12345", "वीज बिल 1735 रुपये"]
    client.match_scores("पॉलिसी?", passages)
    client.match_scores("दुसरा प्रश्न पॉलिसी?", passages)
    assert len(client.fake.requests) == 2 and len(client.fake.requests[1]) == 1


def test_question_words_to_ignore_are_left_out(client):
    client.match_scores("क्या पॉलिसी है", ["पॉलिसी"], ignore={"क्या", "है"})
    assert client.fake.requests[0][0] == "पॉलिसी"


def test_a_rate_limited_request_is_retried_once(client):
    client.fake.fail_first = 1
    assert len(client.match_scores("पॉलिसी", ["पॉलिसी"])) == 1


def test_a_lasting_rate_limit_raises(client):
    client.fake.fail_first = 5
    with pytest.raises(IndicBERTAPIError, match="rate limit"):
        client.match_scores("पॉलिसी", ["पॉलिसी"])


def test_a_text_over_the_token_limit_is_halved_not_dropped(client):
    client.fake.too_long_over = 60
    scores = client.match_scores("पॉलिसी", ["पॉलिसी " * 30, "बिल"])  # 210 chars: too long for the fake
    assert len(scores) == 2 and scores[0] > scores[1]
    assert all(len(t) <= 60 for t in client.fake.requests[-1])


@pytest.mark.parametrize("response", [
    FakeResponse(500, {"detail": "boom"}),
    FakeResponse(200, {"no": "embeddings"}),
    FakeResponse(200, {"embeddings": [[0.0, 0.0]]}),        # an empty vector
    FakeResponse(200, None),                                 # not JSON
])
def test_a_bad_reply_raises_the_api_error(client, monkeypatch, response):
    monkeypatch.setattr(client.fake, "post", lambda *a, **k: response)
    with pytest.raises(IndicBERTAPIError):
        client.match_scores("पॉलिसी", ["पॉलिसी"])


def test_health_is_checked_once_per_half_minute(client, monkeypatch):
    calls = []
    monkeypatch.setattr(client.fake, "get", lambda *a, **k: calls.append(1) or FakeResponse(200, {"status": "ok"}))
    assert client.healthy() and client.healthy()
    assert len(calls) == 1
    client.mark_unhealthy()
    assert client.healthy() is False


def test_no_key_or_local_provider_means_no_client(monkeypatch):
    monkeypatch.setattr(api_client, "_client", None)
    monkeypatch.setattr(config, "INDICBERT_PROVIDER", "api")
    monkeypatch.setattr(config, "INDICBERT_API_KEY", "")
    assert api_client.get_client() is None
    monkeypatch.setattr(config, "INDICBERT_API_KEY", "k")
    monkeypatch.setattr(config, "INDICBERT_PROVIDER", "local")
    assert api_client.get_client() is None


# --------------------------------------------------------------------------- #
# the service: API first, local as the safety net
# --------------------------------------------------------------------------- #

class FakeLocal:
    def __init__(self):
        self.calls = 0

    def match_scores(self, question, passages, ignore=frozenset(), layer=6):
        self.calls += 1
        return [0.9] + [0.1] * (len(passages) - 1)

    def tokenize(self, text):
        return text.split()


class BrokenAPI:
    def __init__(self, healthy=True):
        self._healthy, self.marked = healthy, False

    def healthy(self):
        return self._healthy

    def mark_unhealthy(self):
        self.marked = True

    def match_scores(self, *a, **k):
        raise IndicBERTAPIError("timeout")


@pytest.fixture()
def wiring(monkeypatch):
    local = FakeLocal()
    monkeypatch.setattr(config, "INDICBERT_ENABLED", True)
    monkeypatch.setattr(service, "_local_model", lambda: local)
    monkeypatch.setattr(service, "_api_was_healthy", None)

    def use(api):
        monkeypatch.setattr(api_client, "get_client", lambda: api)
    return local, use


def test_a_healthy_api_is_the_primary_path(wiring, client, monkeypatch):
    from modules import perf

    local, use = wiring
    use(client)
    monkeypatch.setattr(config, "RAG_PERF_LOG", True)
    perf.begin()
    model = service.get_indicbert()
    model.match_scores("पॉलिसी", ["पॉलिसी", "बिल"])
    note = perf._current.get().indicbert          # kept on the trace, never printed
    perf.finish()
    assert isinstance(model, service.APIFirst) and local.calls == 0
    assert note.startswith("re-ranked 2 chunks via the hosted API")


def test_a_failing_call_falls_back_to_local_for_that_call(wiring, caplog):
    local, use = wiring
    api = BrokenAPI()
    use(api)
    with caplog.at_level(logging.DEBUG, logger="indicbert"):      # DEBUG: silent in the terminal
        scores = service.get_indicbert().match_scores("पॉलिसी", ["a", "b"])
    assert scores == [0.9, 0.1] and local.calls == 1 and api.marked
    assert any("falling back to the local model" in r.getMessage() for r in caplog.records)


def test_an_unhealthy_api_means_the_local_model(wiring, caplog):
    local, use = wiring
    use(BrokenAPI(healthy=False))
    with caplog.at_level(logging.DEBUG, logger="indicbert"):
        assert service.get_indicbert() is local
    assert any("not healthy" in r.getMessage() for r in caplog.records)


def test_indicbert_never_writes_to_the_terminal(wiring, caplog, capfd):
    """The user asked for no IndicBERT output in the terminal: its messages are DEBUG
    records (dropped at the logger's WARNING level) and the logger has no stream of its own."""
    local, use = wiring
    api = BrokenAPI()
    use(api)
    with caplog.at_level(logging.DEBUG, logger="indicbert"):
        service.get_indicbert().match_scores("पॉलिसी", ["a", "b"])
    records = [r for r in caplog.records if r.name == "indicbert"]
    assert records and all(r.levelno == logging.DEBUG for r in records)
    assert not [h for h in logging.getLogger("indicbert").handlers if isinstance(h, logging.StreamHandler)]
    assert logging.getLogger("indicbert").getEffectiveLevel() >= logging.WARNING
    service.get_indicbert().match_scores("पॉलिसी", ["a", "b"])        # outside caplog: the real setup
    captured = capfd.readouterr()
    assert "IndicBERT" not in captured.out + captured.err


def test_no_api_configured_means_the_local_model(wiring):
    local, use = wiring
    use(None)
    assert service.get_indicbert() is local


def test_neither_available_never_breaks_the_chat(wiring, monkeypatch):
    _local, use = wiring
    monkeypatch.setattr(service, "_local_model", lambda: None)
    use(None)
    assert service.get_indicbert() is None
    use(BrokenAPI())
    model = service.get_indicbert()
    assert model.match_scores("पॉलिसी", ["a", "b", "c"]) == [0.0, 0.0, 0.0]  # ranking unchanged
    assert model.tokenize("पॉलिसी") == []                                   # no sub-words


def test_disabled_means_nothing_at_all(wiring, monkeypatch, client):
    _local, use = wiring
    use(client)
    monkeypatch.setattr(config, "INDICBERT_ENABLED", False)
    assert service.get_indicbert() is None


def test_sub_words_stay_local_with_the_api(wiring, client):
    local, use = wiring
    use(client)
    assert service.get_indicbert().tokenize("पॉलिसी क्रमांक") == ["पॉलिसी", "क्रमांक"]
    assert client.fake.requests == []  # tokenizing never calls the API


def test_retrieval_reranks_through_the_api_unchanged(wiring, client):
    _local, use = wiring
    use(client)
    ranked = [{"chunk_id": "bill", "text": "वीज बिल 1735 रुपये", "score": 0.9},
              {"chunk_id": "policy", "text": "पॉलिसी क्रमांक: 12345", "score": 0.85}]
    reranked = retrieval.indicbert_rerank("पॉलिसी क्रमांक काय आहे?", ranked, weight=0.6)
    assert [c["chunk_id"] for c in reranked] == ["policy", "bill"]
    assert all("indicbert_score" in c for c in reranked)
