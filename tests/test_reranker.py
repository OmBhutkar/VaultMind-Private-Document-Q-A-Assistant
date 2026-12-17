"""
Cross-encoder re-ranking (modules/reranker + retrieval.rerank): bge-reranker-v2-m3
re-orders the top chunks when it is on; IndicBERT re-ranking is used exactly as
before when it is off, missing or failing. Fake models only — nothing is loaded.
"""

from __future__ import annotations

import logging

import pytest

import config
from modules import perf, reranker, retrieval

CHUNKS = [
    {"chunk_id": "a", "text": "Customer address: Pune", "score": 0.9},
    {"chunk_id": "b", "text": "Due Date: 15-08-2026", "score": 0.6},
    {"chunk_id": "c", "text": "Units consumed 212", "score": 0.3},
]


class FakeReranker:
    name = "BAAI/bge-reranker-v2-m3"

    def __init__(self, scores=None, fail=False):
        self._scores = scores or {"Due Date: 15-08-2026": 0.98}
        self.fail = fail
        self.seen = []

    def scores(self, question, passages):
        if self.fail:
            raise RuntimeError("boom")
        self.seen.append(list(passages))
        return [self._scores.get(p, 0.01) for p in passages]


@pytest.fixture()
def indicbert_calls(monkeypatch):
    calls = []

    def fake(question, ranked):
        calls.append(question)
        return ranked
    monkeypatch.setattr(retrieval, "indicbert_rerank", fake)
    return calls


def _use(monkeypatch, model):
    monkeypatch.setattr(reranker, "get_reranker", lambda: model)


def test_cross_encoder_moves_the_answering_chunk_to_the_top(monkeypatch, indicbert_calls):
    _use(monkeypatch, FakeReranker())
    ranked = retrieval.rerank("what is the due date?", CHUNKS)
    assert [c["chunk_id"] for c in ranked][0] == "b"
    top = ranked[0]
    assert top["rerank_score"] == 0.98 and top["hybrid_score"] == 0.6
    assert indicbert_calls == []                      # replaces IndicBERT, not added to it


def test_only_the_top_n_are_scored_and_the_rest_keep_their_order(monkeypatch, indicbert_calls):
    model = FakeReranker()
    _use(monkeypatch, model)
    monkeypatch.setattr(config, "RERANKER_TOP_N", 2)
    ranked = retrieval.rerank("what is the due date?", CHUNKS)
    assert model.seen == [["Customer address: Pune", "Due Date: 15-08-2026"]]
    assert ranked[-1]["chunk_id"] == "c" and "rerank_score" not in ranked[-1]


def test_weight_blends_hybrid_and_cross_encoder(monkeypatch, indicbert_calls):
    _use(monkeypatch, FakeReranker())
    monkeypatch.setattr(config, "RERANKER_WEIGHT", 0.5)
    by_id = {c["chunk_id"]: c for c in retrieval.rerank("q", CHUNKS)}
    # hybrid min-max over the head: a=1.0, b=0.5, c=0.0
    assert by_id["a"]["score"] == pytest.approx(0.5 * 1.0 + 0.5 * 0.01)
    assert by_id["b"]["score"] == pytest.approx(0.5 * 0.5 + 0.5 * 0.98)


@pytest.mark.parametrize("model, weight", [(None, 0.7), (FakeReranker(), 0.0)])
def test_falls_back_to_indicbert_when_off_or_weight_zero(monkeypatch, indicbert_calls, model, weight):
    _use(monkeypatch, model)
    monkeypatch.setattr(config, "RERANKER_WEIGHT", weight)
    assert retrieval.rerank("q", CHUNKS) == CHUNKS
    assert indicbert_calls == ["q"]


def test_a_failing_cross_encoder_falls_back_to_indicbert(monkeypatch, indicbert_calls, caplog):
    _use(monkeypatch, FakeReranker(fail=True))
    caplog.set_level(logging.ERROR)
    assert retrieval.rerank("q", CHUNKS) == CHUNKS
    assert indicbert_calls == ["q"]


def test_disabled_reranker_loads_nothing(monkeypatch):
    monkeypatch.setattr(config, "RERANKER_ENABLED", False)
    monkeypatch.setattr(reranker, "Reranker", lambda name: pytest.fail("must not load"))
    assert reranker.get_reranker() is None


def test_a_model_that_cannot_load_is_reported_once(monkeypatch, fresh_loader):
    attempts = []

    def broken(name):
        attempts.append(name)
        raise OSError("not downloaded")
    monkeypatch.setattr(reranker, "Reranker", broken)
    assert reranker.get_reranker() is None and reranker.get_reranker() is None
    assert len(attempts) == 1 and "not downloaded" in reranker.status()["error"]


def test_perf_and_signals_name_the_cross_encoder(monkeypatch, indicbert_calls, caplog):
    _use(monkeypatch, FakeReranker())
    monkeypatch.setattr(config, "RAG_PERF_LOG", True)
    caplog.set_level(logging.INFO, logger="perf")
    perf.begin()
    ranked = retrieval.rerank("what is the due date?", CHUNKS)
    note = perf._current.get().indicbert
    perf.finish("llm")
    text = "\n".join(r.getMessage() for r in caplog.records if r.name == "perf")
    assert "Re-ranking: bge-reranker-v2-m3 re-ranked 3 chunks in" in text
    assert note == "not used — bge-reranker-v2-m3 re-ranked instead"
    assert "IndicBERT" not in text            # noted on the trace, never printed (no IndicBERT terminal output)
    assert "bge-reranker-v2-m3 re-ranking" in retrieval._signals_used("what is the due date?", ranked)


def test_the_cache_key_changes_with_the_retrieval_models(monkeypatch):
    from answer_cache import keys
    before = keys.pipeline_version()
    monkeypatch.setattr(config, "RERANKER_ENABLED", not config.RERANKER_ENABLED)
    assert keys.pipeline_version() != before


@pytest.fixture()
def fresh_loader(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RERANKER_ENABLED", True)
    monkeypatch.setattr(config, "RERANKER_ONNX_DIR", str(tmp_path))
    monkeypatch.setattr(reranker, "_model", None)
    monkeypatch.setattr(reranker, "_error", None)
    return tmp_path


def _named(backend):
    return type("Fake", (), {"backend": backend, "__init__": lambda self, *a: None})


def test_the_int8_onnx_model_is_preferred_when_exported(monkeypatch, fresh_loader):
    (fresh_loader / reranker.ONNX_FILE).write_bytes(b"")
    monkeypatch.setattr(reranker, "OnnxReranker", _named("ONNX int8"))
    monkeypatch.setattr(reranker, "Reranker", lambda name: pytest.fail("PyTorch must not load"))
    assert reranker.get_reranker().backend == "ONNX int8"
    assert reranker.status()["backend"] == "ONNX int8"


def test_pytorch_is_used_without_the_onnx_export(monkeypatch, fresh_loader):
    monkeypatch.setattr(reranker, "OnnxReranker", lambda *a: pytest.fail("no ONNX file to load"))
    monkeypatch.setattr(reranker, "Reranker", _named("PyTorch fp32"))
    assert reranker.get_reranker().backend == "PyTorch fp32"


def test_a_broken_onnx_export_falls_back_to_pytorch(monkeypatch, fresh_loader):
    (fresh_loader / reranker.ONNX_FILE).write_bytes(b"not a model")

    def broken(*args):
        raise RuntimeError("bad file")
    monkeypatch.setattr(reranker, "OnnxReranker", broken)
    monkeypatch.setattr(reranker, "Reranker", _named("PyTorch fp32"))
    assert reranker.get_reranker().backend == "PyTorch fp32"


def test_out_of_memory_is_named_in_the_error(monkeypatch, fresh_loader):
    def no_ram(*args):
        raise MemoryError()                          # str() of this is "" — the old "()" log line
    monkeypatch.setattr(reranker, "Reranker", no_ram)
    assert reranker.get_reranker() is None
    assert reranker.status()["error"] == "MemoryError: "


def test_perf_line_names_the_backend(monkeypatch, indicbert_calls, caplog):
    model = FakeReranker()
    model.backend = "ONNX int8"
    _use(monkeypatch, model)
    monkeypatch.setattr(config, "RAG_PERF_LOG", True)
    caplog.set_level(logging.INFO, logger="perf")
    perf.begin()
    retrieval.rerank("q", CHUNKS)
    perf.finish("llm")
    assert any("Re-ranking: bge-reranker-v2-m3 (ONNX int8) re-ranked 3 chunks in" in r.getMessage()
               for r in caplog.records)
