"""
The single local embedding model used for BOTH document indexing and queries.

    PRIMARY    BAAI/bge-m3 — 1024-dimension multilingual embeddings, run by ONNX Runtime
               (onnxruntime) from the graph tools/export_bge_m3.py exports ONCE into
               config.EMBEDDING_ONNX_DIR (attention-fused, int8 with per-channel weights).
               Each text is run on its own, several at a time (see OnnxEmbeddingModel).
               EMBEDDING_BACKEND=torch runs the same model with sentence-transformers/
               PyTorch instead.
    SECONDARY  intfloat/multilingual-e5-small — 384-dimension, sentence-transformers, from
               config.EMBEDDING_FALLBACK_DIR. Used ONLY while the primary is not set up
               (not exported yet), so the app works from the very first start.

Which of the two is used is decided by what is on disk (active_model_name()), never by
a load failure: an index built with BGE-M3 vectors is never searched with e5 vectors
(different sizes and spaces). A primary that IS set up but fails to load raises an
error saying how to fix it, instead of quietly switching models.

Everything that turns text into a vector goes through get_embedding_model(), so
indexing and retrieval can never drift onto different models. index_tag() — the active
model plus, for BGE-M3, the exported variant — is stamped onto the Chroma collection
(modules/vector_store.py); when it changes (BGE-M3 exported after running on e5, or
re-exported in another precision), stored vectors are rebuilt at the next start rather
than silently compared against vectors from a different model.

No external embedding API is involved — the model runs in-process.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import config

logger = logging.getLogger(__name__)

# What tools/export_bge_m3.py writes, preferred first: the int8 graph (~545 MB, ~3x
# faster on a CPU) or, with --fp32, the full-precision one (+ model.onnx.data).
ONNX_FILES = ("model_int8.onnx", "model.onnx")
EXPORT_INFO = "export_info.json"

_model = None
_load_lock = threading.Lock()


class EmbeddingUnavailable(RuntimeError):
    """No usable embedding model: the primary is broken, or absent with no fallback."""


def model_profile(model_name: str) -> tuple[str, str, str]:
    """(query prefix, passage prefix, pooling) a model was trained with.

    E5 models expect "query: " on questions and "passage: " on indexed text — same
    model, same vector space, just the role prefix it was trained with — and mean
    pooling (their own sentence-transformers config says so, hence ""). BGE-M3 uses no
    prefix and the [CLS] vector."""
    name = model_name.lower()
    if "e5" in name:
        return "query: ", "passage: ", ""
    if "bge" in name:
        return "", "", "cls"
    return "", "", ""


def _primary_profile() -> tuple[str, str, str]:
    query, passage, pooling = model_profile(config.EMBEDDING_MODEL)
    return (query if config.EMBEDDING_QUERY_PREFIX is None else config.EMBEDDING_QUERY_PREFIX,
            passage if config.EMBEDDING_PASSAGE_PREFIX is None else config.EMBEDDING_PASSAGE_PREFIX,
            config.EMBEDDING_POOLING or pooling)


def onnx_file(model_dir: str | None = None) -> str | None:
    """The exported graph in model_dir (default config.EMBEDDING_ONNX_DIR), or None."""
    folder = model_dir or config.EMBEDDING_ONNX_DIR
    for name in ONNX_FILES:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return None


def primary_ready() -> bool:
    """Whether the primary model is set up on this computer (cheap: files only)."""
    if config.EMBEDDING_BACKEND == "onnx":
        return onnx_file() is not None
    return True      # torch: loaded from the Hugging Face cache under models/ on first use


def active_model_name() -> str:
    """The model whose vectors the index holds / will hold — the loaded one, or the one
    that WILL load, judged from the files alone (nothing is loaded here)."""
    if _model is not None:
        return _model.model_name
    if primary_ready() or not config.EMBEDDING_FALLBACK_MODEL:
        return config.EMBEDDING_MODEL
    return config.EMBEDDING_FALLBACK_MODEL


def export_info(model_dir: str | None = None) -> dict:
    """What tools/export_bge_m3.py recorded about the exported graph ({} if nothing)."""
    try:
        with open(os.path.join(model_dir or config.EMBEDDING_ONNX_DIR, EXPORT_INFO), encoding="utf-8") as f:
            info = json.load(f)
        return info if isinstance(info, dict) else {}
    except (OSError, ValueError):
        return {}


def onnx_variant(model_dir: str | None = None) -> str:
    """"onnx-int8-fused-pc" — the precision and optimisations of the exported graph."""
    info = export_info(model_dir)
    path = onnx_file(model_dir)
    precision = info.get("precision") or ("int8" if path and "int8" in os.path.basename(path) else "fp32")
    return "-".join(["onnx", precision] + (["fused"] if info.get("fused") else [])
                    + (["pc"] if info.get("per_channel") else []))


def index_tag() -> str:
    """What the stored vectors are made with, stamped on the vector index: the active
    model and, for BGE-M3, how it runs. Re-exporting with other settings (fp32, another
    quantisation) gives slightly different vectors, so it makes the index re-embed once
    instead of comparing questions against vectors from a different variant."""
    name = active_model_name()
    if name != config.EMBEDDING_MODEL:
        return name                    # the secondary model: always the same vectors
    return f"{name}#{onnx_variant() if config.EMBEDDING_BACKEND == 'onnx' else 'torch'}"


# --------------------------------------------------------------------------- #
# The two runtimes
# --------------------------------------------------------------------------- #

class _Encoder:
    model_name: str
    backend: str
    role: str
    dimension: int
    query_prefix: str
    passage_prefix: str

    def _encode(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._encode([self.passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self.query_prefix + text])[0]


class OnnxEmbeddingModel(_Encoder):
    """BGE-M3 as an ONNX graph on ONNX Runtime (CPU). The graph tools/export_bge_m3.py
    writes already returns one L2-normalised [CLS] vector per text
    ("sentence_embedding"); a graph that returns token vectors instead is pooled here.

    Every text is run ON ITS OWN, never padded into a batch with others. The int8 graph
    quantizes the input of each matrix product with one scale for the whole input tensor,
    so inside a padded batch a chunk's vector would depend on the other chunks in it
    (measured: cosine down to 0.98 between a text alone and the same text in a batch of 8)
    — and a question, always embedded alone, would not be compared like for like. One
    text per run is also the fastest on a CPU (no padding to compute): up to
    config.EMBEDDING_THREADS texts run at the same time, one thread each, which measured
    ~20% faster than one text at a time on every thread.
    """

    def __init__(self, model_name: str, model_dir: str, profile: tuple[str, str, str], role: str = "primary"):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = onnx_file(model_dir)
        if path is None:
            raise EmbeddingUnavailable(f"No ONNX model in {model_dir}. Run: py tools/export_bge_m3.py")
        tokenizer_file = os.path.join(model_dir, "tokenizer.json")
        if not os.path.isfile(tokenizer_file):
            raise EmbeddingUnavailable(f"No tokenizer.json in {model_dir}. Export it again: py tools/export_bge_m3.py")
        self.model_name = model_name
        self.role = role
        self.variant = onnx_variant(model_dir)
        self.backend = f"ONNX Runtime {self.variant.removeprefix('onnx-')}"
        self.query_prefix, self.passage_prefix, pooling = profile
        self.pooling = pooling or "cls"
        # The tokenizers library's own Tokenizer: the same ids as transformers' AutoTokenizer,
        # ~0.5 s to load instead of ~7 s. Set up once here and only read afterwards, so the
        # worker threads can share it.
        self.tokenizer = Tokenizer.from_file(tokenizer_file)
        self.tokenizer.enable_truncation(max_length=config.EMBEDDING_MAX_TOKENS)
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.log_severity_level = 3                    # ORT's own warnings stay out of the terminal
        options.intra_op_num_threads = 1                  # one thread per text, texts side by side
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._output = self._session.get_outputs()[0].name
        self.workers = max(1, config.EMBEDDING_THREADS or os.cpu_count() or 1)
        self._pool: ThreadPoolExecutor | None = None
        self._pool_lock = threading.Lock()
        size = self._session.get_outputs()[0].shape[-1]
        self.dimension = size if isinstance(size, int) else len(self._vector("dimension"))

    def _vector(self, text: str) -> list[float]:
        import numpy as np

        ids = np.asarray([self.tokenizer.encode(text).ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        out = self._session.run([self._output], {k: v for k, v in feed.items() if k in self._inputs})[0]
        if out.ndim == 3:                                  # token vectors: pool them here
            out = out.mean(axis=1) if self.pooling == "mean" else out[:, 0]
        vector = out[0].astype(np.float32)
        return (vector / max(float(np.linalg.norm(vector)), 1e-12)).tolist()

    def _executor(self) -> ThreadPoolExecutor:
        if self._pool is None:
            with self._pool_lock:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="embedding")
        return self._pool

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if len(texts) == 1 or self.workers == 1:
            return [self._vector(t) for t in texts]
        return list(self._executor().map(self._vector, texts))      # results in input order


class SentenceTransformerEmbeddingModel(_Encoder):
    """A sentence-transformers model on PyTorch: the secondary e5 model, or the primary
    with EMBEDDING_BACKEND=torch. Vectors are L2-normalised so cosine similarity is exact."""

    def __init__(self, model_name: str, source: str, profile: tuple[str, str, str], role: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.role = role
        self.backend = "sentence-transformers (PyTorch)"
        self.query_prefix, self.passage_prefix, pooling = profile
        if pooling:
            # The pooling the model was trained with (BGE-M3: the [CLS] vector), built
            # from the model's own weights — a copy without sentence-transformers' config
            # would otherwise silently get mean pooling, which BGE-M3 wasn't trained for.
            self._model = self._with_pooling(source, pooling)
        else:
            try:
                # The local copy first: loading by name otherwise contacts Hugging Face
                # on every start just to check for updates.
                self._model = SentenceTransformer(source, local_files_only=True)
            except Exception:
                # Never downloaded yet (first run) — the one time it goes online.
                self._model = SentenceTransformer(source)
        self._model.max_seq_length = min(self._model.max_seq_length or config.EMBEDDING_MAX_TOKENS,
                                         config.EMBEDDING_MAX_TOKENS)
        self.tokenizer = self._model.tokenizer
        get_dimension = (getattr(self._model, "get_embedding_dimension", None)
                         or self._model.get_sentence_embedding_dimension)
        self.dimension = int(get_dimension())

    @staticmethod
    def _with_pooling(source: str, pooling: str):
        from sentence_transformers import SentenceTransformer
        try:
            from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer
            kwargs = ("model_kwargs", "processor_kwargs", "config_kwargs")
        except ImportError:                                 # sentence-transformers < 6
            from sentence_transformers.models import Normalize, Pooling, Transformer
            kwargs = ("model_args", "tokenizer_args", "config_args")

        def build(local_only: bool):
            word = Transformer(source, max_seq_length=config.EMBEDDING_MAX_TOKENS,
                               **{name: {"local_files_only": local_only} for name in kwargs})
            dimension = (getattr(word, "get_embedding_dimension", None) or word.get_word_embedding_dimension)()
            return SentenceTransformer(modules=[word, Pooling(dimension, pooling_mode=pooling), Normalize()])
        try:
            return build(True)
        except Exception:
            return build(False)        # not downloaded yet: the one time it goes online

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, convert_to_numpy=True, batch_size=max(1, config.EMBEDDING_BATCH_SIZE),
                                     normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]


# The secondary model's files: weights + tokenizer + sentence-transformers config, not
# the repo's extra ONNX/OpenVINO copies.
_FALLBACK_PATTERNS = ["*.json", "*.txt", "*.model", "model.safetensors", "1_Pooling/*"]
_FALLBACK_SKIP = ["onnx/*", "openvino/*"]


def download_fallback() -> str:
    """The secondary model into config.EMBEDDING_FALLBACK_DIR (once; ~470 MB)."""
    from huggingface_hub import snapshot_download

    os.makedirs(config.EMBEDDING_FALLBACK_DIR, exist_ok=True)
    return snapshot_download(config.EMBEDDING_FALLBACK_MODEL, local_dir=config.EMBEDDING_FALLBACK_DIR,
                             allow_patterns=_FALLBACK_PATTERNS, ignore_patterns=_FALLBACK_SKIP)


def _fallback_downloaded() -> bool:
    return os.path.isfile(os.path.join(config.EMBEDDING_FALLBACK_DIR, "config.json"))


def _load() -> _Encoder:
    backend = config.EMBEDDING_BACKEND
    if backend in ("torch", "pytorch", "sentence-transformers"):
        return SentenceTransformerEmbeddingModel(config.EMBEDDING_MODEL, config.EMBEDDING_MODEL,
                                                 _primary_profile(), role="primary")
    if backend != "onnx":
        raise EmbeddingUnavailable(f"EMBEDDING_BACKEND must be 'onnx' or 'torch', not {backend!r}")
    if primary_ready():
        try:
            return OnnxEmbeddingModel(config.EMBEDDING_MODEL, config.EMBEDDING_ONNX_DIR, _primary_profile())
        except Exception as exc:
            raise EmbeddingUnavailable(
                f"{config.EMBEDDING_MODEL} in {config.EMBEDDING_ONNX_DIR} could not be loaded "
                f"({type(exc).__name__}: {exc}). Export it again: py tools/export_bge_m3.py") from exc
    if not config.EMBEDDING_FALLBACK_MODEL:
        raise EmbeddingUnavailable(f"{config.EMBEDDING_MODEL} is not exported yet and no fallback is set. "
                                   f"Run: py tools/export_bge_m3.py")
    logger.warning("%s is not exported yet (%s) — using the secondary model %s. "
                   "Set up the primary with: py tools/export_bge_m3.py",
                   config.EMBEDDING_MODEL, config.EMBEDDING_ONNX_DIR, config.EMBEDDING_FALLBACK_MODEL)
    if not _fallback_downloaded():
        download_fallback()              # first run only — the one time it goes online
    return SentenceTransformerEmbeddingModel(config.EMBEDDING_FALLBACK_MODEL, config.EMBEDDING_FALLBACK_DIR,
                                             model_profile(config.EMBEDDING_FALLBACK_MODEL), role="secondary")


def get_embedding_model() -> _Encoder:
    """The shared embedding model, loaded once on first use."""
    global _model
    if _model is not None:
        return _model
    with _load_lock:
        if _model is None:
            _model = _load()
            logger.info("Embedding model loaded: %s (%s, %s, dim=%d)",
                        _model.model_name, _model.role, _model.backend, _model.dimension)
    return _model


def status() -> dict:
    """What the app will embed with, for the startup line and diagnostics."""
    primary = primary_ready()
    return {"model": active_model_name(), "index_tag": index_tag(),
            "role": getattr(_model, "role", None) or ("primary" if primary or not config.EMBEDDING_FALLBACK_MODEL
                                                      else "secondary"),
            "backend": getattr(_model, "backend", None),
            "workers": getattr(_model, "workers", None),
            "primary": config.EMBEDDING_MODEL, "primary_ready": primary,
            "onnx_dir": config.EMBEDDING_ONNX_DIR, "fallback": config.EMBEDDING_FALLBACK_MODEL or None,
            "loaded": _model is not None,
            "dimension": getattr(_model, "dimension", None)}


def warmup() -> None:
    """Loads the model in the background at startup, so the first upload or
    question doesn't spend seconds loading it."""
    def load() -> None:
        try:
            get_embedding_model()
        except Exception:
            logger.exception("Embedding model could not be preloaded; it will load on first use")

    threading.Thread(target=load, name="embedding-warmup", daemon=True).start()


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["download-fallback"]:
        print(f"Downloaded {config.EMBEDDING_FALLBACK_MODEL} -> {download_fallback()}")
    elif sys.argv[1:] == ["check"]:
        import time

        started = time.perf_counter()
        model = get_embedding_model()
        loaded = time.perf_counter() - started
        vector = model.embed_query("what is the due date of the electricity bill?")
        print(f"{model.model_name} ({model.role}, {model.backend}): dim={len(vector)}, loaded in {loaded:.1f}s, "
              f"index tag {index_tag()}")
    else:
        print("usage: py -m modules.embeddings download-fallback | check\n"
              "       (the primary, BGE-M3 for ONNX Runtime: py tools/export_bge_m3.py)")
