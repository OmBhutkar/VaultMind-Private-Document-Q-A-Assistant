"""
Cross-encoder re-ranking (BAAI/bge-reranker-v2-m3): the question and each top retrieved
chunk are read TOGETHER, and the model scores how well that chunk answers the question —
in any language. Used by modules/retrieval.rerank on the top config.RERANKER_TOP_N
results of every question; IndicBERT re-ranking is the fallback when this is off or
can't load. Runs locally, loaded once:

    get_reranker() -> Reranker | None          None: off, not downloaded, or failed to load
    Reranker.scores(question, passages) -> [float]   0..1, higher = answers it better

Two ways to run the same model, picked automatically:
    OnnxReranker  int8 ONNX in config.RERANKER_ONNX_DIR (onnxruntime) — 543 MB in RAM,
                  ~3x faster on CPU, same best passage as PyTorch. Preferred.
    Reranker      the PyTorch model from the Hugging Face cache (sentence-transformers
                  CrossEncoder) — 2.2 GB in RAM. Used when the ONNX folder is missing.

One-time setup:
    py -m modules.reranker download     the model from Hugging Face (~2.2 GB)
    export_reranker_onnx.py             the int8 ONNX (see that file: own throwaway venv)
"""

from __future__ import annotations

import logging
import os
import threading

import config

logger = logging.getLogger("reranker")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[reranker] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

ONNX_FILE = "model_int8.onnx"

_model = None
_error: str | None = None
_lock = threading.Lock()


class Reranker:
    """The PyTorch model (sentence-transformers CrossEncoder), from the local HF cache."""

    def __init__(self, name: str):
        from sentence_transformers import CrossEncoder

        self.name = name
        self.backend = "PyTorch fp32"
        # only the local copy — nothing is downloaded while the app runs
        self._model = CrossEncoder(name, max_length=config.RERANKER_MAX_TOKENS, local_files_only=True)
        self._lock = threading.Lock()

    def scores(self, question: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        with self._lock:
            # the model's sigmoid: a 0..1 "answers it" probability per passage
            raw = self._model.predict([(question, p) for p in passages], show_progress_bar=False,
                                      activation_fn=_sigmoid())
        return [float(s) for s in raw]


class OnnxReranker:
    """The same model as int8 ONNX (onnxruntime), from config.RERANKER_ONNX_DIR."""

    def __init__(self, name: str, model_dir: str):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.name = name
        self.backend = "ONNX int8"
        self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
        options = ort.SessionOptions()
        if config.RERANKER_THREADS > 0:
            options.intra_op_num_threads = config.RERANKER_THREADS
        self._session = ort.InferenceSession(os.path.join(model_dir, ONNX_FILE), options,
                                             providers=["CPUExecutionProvider"])
        self._lock = threading.Lock()

    def scores(self, question: str, passages: list[str]) -> list[float]:
        import numpy as np

        if not passages:
            return []
        batch = self._tokenizer([(question, p) for p in passages], padding=True, truncation=True,
                                max_length=config.RERANKER_MAX_TOKENS, return_tensors="np")
        feed = {"input_ids": batch["input_ids"].astype(np.int64),
                "attention_mask": batch["attention_mask"].astype(np.int64)}
        with self._lock:
            logits = self._session.run(["logits"], feed)[0].reshape(-1)
        return [float(s) for s in 1.0 / (1.0 + np.exp(-logits))]     # same sigmoid as above


def _sigmoid():
    import torch
    return torch.nn.Sigmoid()


def _onnx_ready() -> bool:
    return os.path.isfile(os.path.join(config.RERANKER_ONNX_DIR, ONNX_FILE))


def _load():
    if _onnx_ready():
        try:
            return OnnxReranker(config.RERANKER_MODEL, config.RERANKER_ONNX_DIR)
        except Exception as exc:
            logger.warning("ONNX model in %s not usable (%s: %s) — trying the PyTorch model",
                           config.RERANKER_ONNX_DIR, type(exc).__name__, exc)
    return Reranker(config.RERANKER_MODEL)


def get_reranker() -> Reranker | OnnxReranker | None:
    global _model, _error
    if not config.RERANKER_ENABLED:
        return None
    if _model is not None or _error is not None:
        return _model
    with _lock:
        if _model is None and _error is None:
            try:
                _model = _load()
                logger.info("ready: %s (%s)", config.RERANKER_MODEL, _model.backend)
            except Exception as exc:
                _error = f"{type(exc).__name__}: {exc}"     # some errors (MemoryError) have no text
                hint = ("too little free RAM — close other programs, or make the 543 MB int8 ONNX "
                        "model (export_reranker_onnx.py)" if isinstance(exc, MemoryError)
                        else "download it with: py -m modules.reranker download")
                logger.warning("%s not loaded (%s) — the default re-ranking is used instead. Fix: %s",
                               config.RERANKER_MODEL, _error, hint)
    return _model


def status() -> dict:
    return {"enabled": config.RERANKER_ENABLED, "model": config.RERANKER_MODEL,
            "backend": getattr(_model, "backend", None), "loaded": _model is not None, "error": _error}


def warmup() -> None:
    threading.Thread(target=get_reranker, name="reranker-warmup", daemon=True).start()


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["download"]:
        from huggingface_hub import snapshot_download

        path = snapshot_download(config.RERANKER_MODEL, allow_patterns=[
            "config.json", "model.safetensors", "sentencepiece.bpe.model", "special_tokens_map.json",
            "tokenizer.json", "tokenizer_config.json"])
        print(f"Downloaded {config.RERANKER_MODEL} -> {path}")
    else:
        print("usage: py -m modules.reranker download")
