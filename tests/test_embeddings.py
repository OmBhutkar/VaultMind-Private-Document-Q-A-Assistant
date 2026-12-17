"""
Embeddings (modules/embeddings): BAAI/bge-m3 on ONNX Runtime is the primary model once
tools/export_bge_m3.py has exported it; intfloat/multilingual-e5-small is the secondary
one until then. Which one is used is decided by the files on disk, the vector index is
stamped with it (and with the exported variant), and a broken export is reported instead
of quietly mixing vector spaces. Every text is embedded on its own, so a vector never
depends on the texts embedded with it. Fake models only — nothing is loaded or downloaded.
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import config
from modules import embeddings, vector_store

PRIMARY, SECONDARY = "BAAI/bge-m3", "intfloat/multilingual-e5-small"


@pytest.fixture()
def fresh(monkeypatch, tmp_path):
    onnx_dir = tmp_path / "bge-m3-onnx"
    onnx_dir.mkdir()
    monkeypatch.setattr(config, "EMBEDDING_MODEL", PRIMARY)
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "onnx")
    monkeypatch.setattr(config, "EMBEDDING_ONNX_DIR", str(onnx_dir))
    monkeypatch.setattr(config, "EMBEDDING_FALLBACK_MODEL", SECONDARY)
    monkeypatch.setattr(config, "EMBEDDING_FALLBACK_DIR", str(tmp_path / "e5"))
    monkeypatch.setattr(embeddings, "_model", None)
    monkeypatch.setattr(embeddings, "_fallback_downloaded", lambda: True)
    monkeypatch.setattr(embeddings, "download_fallback", lambda: pytest.fail("must not download"))
    return onnx_dir


def _fake(role_backend):
    def build(name, source, profile, role="primary"):
        return SimpleNamespace(model_name=name, role=role, backend=role_backend, profile=profile, dimension=3)
    return build


def _export(onnx_dir, name="model_int8.onnx", info=None):
    (onnx_dir / name).write_bytes(b"")
    if info is not None:
        (onnx_dir / "export_info.json").write_text(json.dumps(info), encoding="utf-8")


def test_e5_is_used_until_bge_m3_is_exported(monkeypatch, fresh):
    monkeypatch.setattr(embeddings, "OnnxEmbeddingModel", lambda *a, **k: pytest.fail("nothing exported to load"))
    monkeypatch.setattr(embeddings, "SentenceTransformerEmbeddingModel", _fake("sentence-transformers"))
    assert not embeddings.primary_ready()
    assert embeddings.active_model_name() == SECONDARY
    model = embeddings.get_embedding_model()
    assert (model.model_name, model.role) == (SECONDARY, "secondary")
    assert model.profile == ("query: ", "passage: ", "")         # e5's role prefixes


def test_bge_m3_on_onnx_runtime_is_the_primary_once_exported(monkeypatch, fresh):
    _export(fresh)
    monkeypatch.setattr(embeddings, "OnnxEmbeddingModel", _fake("ONNX Runtime int8"))
    monkeypatch.setattr(embeddings, "SentenceTransformerEmbeddingModel", lambda *a, **k: pytest.fail("e5 must not load"))
    assert embeddings.active_model_name() == PRIMARY
    model = embeddings.get_embedding_model()
    assert (model.model_name, model.role, model.backend) == (PRIMARY, "primary", "ONNX Runtime int8")
    assert model.profile == ("", "", "cls")                      # BGE-M3: no prefix, [CLS] vector
    assert embeddings.status()["model"] == PRIMARY and embeddings.status()["loaded"]


def test_the_fp32_export_counts_too_and_int8_is_preferred(fresh):
    _export(fresh, "model.onnx")
    assert embeddings.onnx_file().endswith("model.onnx")
    _export(fresh, "model_int8.onnx")
    assert embeddings.onnx_file().endswith("model_int8.onnx")


def test_a_broken_export_is_reported_not_swapped_for_e5(monkeypatch, fresh):
    _export(fresh)

    def broken(*args, **kwargs):
        raise RuntimeError("bad graph")
    monkeypatch.setattr(embeddings, "OnnxEmbeddingModel", broken)
    monkeypatch.setattr(embeddings, "SentenceTransformerEmbeddingModel", lambda *a, **k: pytest.fail("no silent swap"))
    with pytest.raises(embeddings.EmbeddingUnavailable, match="export_bge_m3"):
        embeddings.get_embedding_model()
    assert embeddings.active_model_name() == PRIMARY             # the index stays BGE-M3's


def test_without_a_fallback_the_primary_is_required(monkeypatch, fresh):
    monkeypatch.setattr(config, "EMBEDDING_FALLBACK_MODEL", "")
    assert embeddings.active_model_name() == PRIMARY
    with pytest.raises(embeddings.EmbeddingUnavailable, match="not exported"):
        embeddings.get_embedding_model()


def test_the_torch_backend_runs_bge_m3_without_an_export(monkeypatch, fresh):
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "torch")
    monkeypatch.setattr(embeddings, "SentenceTransformerEmbeddingModel", _fake("sentence-transformers"))
    model = embeddings.get_embedding_model()
    assert (model.model_name, model.role, model.profile[2]) == (PRIMARY, "primary", "cls")
    assert embeddings.index_tag() == f"{PRIMARY}#torch"


def test_prefix_overrides_apply_to_the_primary_only(monkeypatch, fresh):
    monkeypatch.setattr(config, "EMBEDDING_QUERY_PREFIX", "Q: ")
    assert embeddings._primary_profile() == ("Q: ", "", "cls")
    assert embeddings.model_profile(SECONDARY) == ("query: ", "passage: ", "")


# --------------------------------------------------------------------------- #
# the index stamp: model + exported variant
# --------------------------------------------------------------------------- #

def test_the_index_tag_names_the_model_and_its_exported_variant(fresh):
    assert embeddings.index_tag() == SECONDARY                   # e5 needs no variant
    _export(fresh)
    assert embeddings.index_tag() == f"{PRIMARY}#onnx-int8"      # an export without export_info.json
    _export(fresh, info={"precision": "int8", "fused": True, "per_channel": True})
    assert embeddings.index_tag() == f"{PRIMARY}#onnx-int8-fused-pc"
    (fresh / "model_int8.onnx").unlink()
    _export(fresh, "model.onnx", info={"precision": "fp32", "fused": True, "per_channel": False})
    assert embeddings.index_tag() == f"{PRIMARY}#onnx-fp32-fused"


def test_an_unreadable_export_info_is_ignored(fresh):
    _export(fresh)
    (fresh / "export_info.json").write_text("{not json", encoding="utf-8")
    assert embeddings.index_tag() == f"{PRIMARY}#onnx-int8"


def test_the_index_is_rebuilt_when_the_active_model_changes(monkeypatch, fresh, vault_dir):
    vector_store.reset_cache()
    vector_store.reset_collection(mark_ready=True)               # built while e5 was in use
    assert vector_store.needs_rebuild() is None
    assert vector_store.get_vector_store_stats()["embedding_model"] == SECONDARY
    _export(fresh)                                               # BGE-M3 exported afterwards
    assert "embedding model changed" in vector_store.needs_rebuild()
    assert PRIMARY in vector_store.needs_rebuild()
    vector_store.reset_cache()


def test_a_re_export_in_another_variant_rebuilds_the_index_once(fresh, vault_dir):
    _export(fresh, info={"precision": "int8", "fused": False, "per_channel": False})
    vector_store.reset_cache()
    vector_store.reset_collection(mark_ready=True)
    assert vector_store.needs_rebuild() is None
    _export(fresh, info={"precision": "int8", "fused": True, "per_channel": True})
    assert "onnx-int8-fused-pc" in vector_store.needs_rebuild()
    vector_store.finalize_rebuild()
    assert vector_store.needs_rebuild() is None
    vector_store.reset_cache()


def test_the_answer_cache_key_follows_the_active_model(fresh):
    from answer_cache import keys
    before = keys.pipeline_version()
    _export(fresh)
    assert keys.pipeline_version() != before


# --------------------------------------------------------------------------- #
# the ONNX Runtime encoder itself, with a fake tokenizer and session
# --------------------------------------------------------------------------- #

class _Tokenizer:
    """ids: 1 per character, so a text's length is its token count."""

    def encode(self, text):
        return SimpleNamespace(ids=[(ord(ch) % 50) + 3 for ch in text] or [3])


class _Session:
    """Token vectors [1, seq, 2] that depend only on the text (never on other texts):
    position 0 (the [CLS] slot) = (3, 4); the rest encode the first token id. Fails on a
    padded batch — the encoder must never send one."""

    def __init__(self):
        self.calls, self.threads = [], set()
        self._lock = threading.Lock()

    def run(self, outputs, feed):
        ids = feed["input_ids"]
        assert ids.shape[0] == 1, "texts must be embedded one at a time"
        assert (feed["attention_mask"] == 1).all(), "no padding"
        with self._lock:
            self.calls.append(ids.shape[1])
            self.threads.add(threading.get_ident())
        out = np.full((1, ids.shape[1], 2), float(ids[0, 0]), dtype=np.float32)
        out[:, 0] = (3.0, 4.0)
        return [out]


def _onnx_encoder(workers=4, pooling="cls"):
    model = object.__new__(embeddings.OnnxEmbeddingModel)
    model.tokenizer, model._session = _Tokenizer(), _Session()
    model._inputs, model._output = {"input_ids", "attention_mask"}, "out"
    model.pooling, model.query_prefix, model.passage_prefix = pooling, "", ""
    model.workers, model._pool, model._pool_lock = workers, None, threading.Lock()
    return model


TEXTS = ["Due Date: 15-08-2026", "a", "Policy holder name: Ramesh Patil", "बिल भरण्याची शेवटची तारीख",
         "Units consumed 212", "x" * 300, "IFSC: SBIN0001234", "Nominee: Sunita Patil", "q"]


def test_every_text_is_embedded_on_its_own_in_order():
    model = _onnx_encoder(workers=4)
    together = model.embed_documents(TEXTS)
    assert sorted(model._session.calls) == sorted(len(_Tokenizer().encode(t).ids) for t in TEXTS)
    alone = [model.embed_documents([t])[0] for t in TEXTS]
    assert together == alone                                     # same vector whatever it is embedded with
    assert model.embed_query(TEXTS[2]) == together[2]            # BGE-M3: questions and passages alike


def test_many_texts_run_on_several_threads_one_text_inline():
    model = _onnx_encoder(workers=4)
    model.embed_query("one question")
    assert model._pool is None                                   # a single text never needs the pool
    assert model._session.threads == {threading.get_ident()}     # ...and runs right here
    model._session.threads.clear()
    model.embed_documents(TEXTS * 6)
    assert model._pool is not None
    assert model._session.threads and threading.get_ident() not in model._session.threads
    serial = _onnx_encoder(workers=1)
    assert serial.embed_documents(TEXTS) == model.embed_documents(TEXTS)
    assert serial._pool is None


def test_onnx_token_vectors_are_pooled_and_normalised():
    vectors = _onnx_encoder(pooling="cls").embed_documents(TEXTS)
    assert np.allclose(vectors[0], [0.6, 0.8])                   # the [CLS] vector, unit length
    assert all(abs(np.linalg.norm(v) - 1) < 1e-6 for v in vectors)
    mean = _onnx_encoder(pooling="mean").embed_documents(["ab"])[0]
    assert np.allclose(np.linalg.norm(mean), 1) and not np.allclose(mean, [0.6, 0.8])


def test_an_empty_list_embeds_nothing():
    model = _onnx_encoder()
    assert model.embed_documents([]) == [] and model._session.calls == []


# --------------------------------------------------------------------------- #
# the vector store: a re-embedded document keeps no stale chunks
# --------------------------------------------------------------------------- #

class _FixedEncoder:
    model_name, role, backend, dimension = PRIMARY, "primary", "fake", 3

    def embed_documents(self, texts):
        return [[1.0, float(len(t)), 0.5] for t in texts]

    def embed_query(self, text):
        return [1.0, float(len(text)), 0.5]


def _chunks(document_id, n):
    return [{"chunk_id": f"{document_id}_{i:03d}", "text": f"chunk {i}", "embed_text": f"Document: x\nchunk {i}",
             "page_number": 1} for i in range(1, n + 1)]


def test_re_embedding_into_fewer_chunks_leaves_none_of_the_old_ones(monkeypatch, vault_dir):
    monkeypatch.setattr(vector_store, "get_embedding_model", lambda: _FixedEncoder())
    vector_store.reset_cache()
    user = vault_dir
    assert vector_store.add_document_chunks(user, "doc1", "x.pdf", "Other", _chunks("doc1", 5))["inserted"] == 5
    vector_store.add_document_chunks(user, "doc2", "y.pdf", "Other", _chunks("doc2", 2))
    result = vector_store.add_document_chunks(user, "doc1", "x.pdf", "Other", _chunks("doc1", 3))
    assert result == {"inserted": 3, "dimension": 3}
    assert sorted(c["chunk_id"] for c in vector_store.get_document_chunks(user, "doc1")) == [
        "doc1_001", "doc1_002", "doc1_003"]
    assert vector_store.count_document_chunks(user, "doc2") == 2   # another document is untouched
    assert vector_store.count_document_chunks("someone_else", "doc1") == 0
    vector_store.reset_cache()


def test_a_failed_re_embedding_leaves_the_document_as_it_was(monkeypatch, vault_dir):
    monkeypatch.setattr(vector_store, "get_embedding_model", lambda: _FixedEncoder())
    vector_store.reset_cache()
    vector_store.add_document_chunks(vault_dir, "doc1", "x.pdf", "Other", _chunks("doc1", 4))

    class Broken(_FixedEncoder):
        def embed_documents(self, texts):
            raise RuntimeError("model gone")
    monkeypatch.setattr(vector_store, "get_embedding_model", lambda: Broken())
    with pytest.raises(RuntimeError):
        vector_store.add_document_chunks(vault_dir, "doc1", "x.pdf", "Other", _chunks("doc1", 2))
    assert vector_store.count_document_chunks(vault_dir, "doc1") == 4
    vector_store.reset_cache()
