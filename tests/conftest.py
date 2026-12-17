"""
Shared pytest fixtures. Test modules that define their own `client` fixture
(tests/test_isolation.py, test_shared_access.py, ...) keep using theirs — a
fixture defined in the module itself always wins over this one.
"""

from __future__ import annotations

import ctypes
import os
import sys

import pytest

import config


def pytest_configure(config):
    # Every test builds its own throw-away ChromaDB, whose native index files stay
    # open; on Windows the C runtime allows only 512 open files per process, and a full
    # run used them all — after which MuPDF (which opens files the same way) could not
    # open any PDF. The app itself keeps one ChromaDB and never gets near the limit.
    if sys.platform == "win32":
        try:
            ctypes.cdll.ucrtbase._setmaxstdio(4096)
        except (OSError, AttributeError):
            pass
    config.addinivalue_line(
        "markers",
        "real_ocr: runs the real PaddleOCR models on the sample images (minutes, not seconds). "
        "Skipped unless RUN_REAL_OCR=1 or selected with -m real_ocr.")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("RUN_REAL_OCR") == "1" or "real_ocr" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="real OCR models are slow: set RUN_REAL_OCR=1 or run  pytest -m real_ocr")
    for item in items:
        if "real_ocr" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _no_hosted_indicbert(monkeypatch):
    """Tests never call the hosted IndicBERT API (indicbert/api_client), whatever
    .env says: the local model only. tests/test_indicbert_api.py fakes the API itself."""
    monkeypatch.setattr(config, "INDICBERT_PROVIDER", "local")


@pytest.fixture(autouse=True)
def _no_answer_cache(monkeypatch):
    """Tests ask the same question again with a different fake model and expect it to
    be answered again: the answer cache is off, except in tests/test_answer_cache.py."""
    monkeypatch.setattr(config, "ANSWER_CACHE_ENABLED", False)


@pytest.fixture()
def client(monkeypatch, tmp_path):
    """The real Flask app against a throw-away data directory: storage paths
    are redirected BEFORE the app module is first imported, so nothing ever
    touches the project's real users.xlsx / data/ folder."""
    data_dir = tmp_path / "data"
    monkeypatch.setattr(config, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(config, "USERS_DIR", str(data_dir / "users"))
    monkeypatch.setattr(config, "CHROMA_DIR", str(data_dir / "chroma"))
    monkeypatch.setattr(config, "USERS_XLSX", str(tmp_path / "users.xlsx"))
    monkeypatch.setattr(config, "DOCUMENT_OWNERS_PATH", str(data_dir / "document_owners.json"))
    config.ensure_directories()

    from modules import vector_store
    vector_store.reset_cache()

    import app as app_module
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as test_client:
        yield test_client


@pytest.fixture()
def vault_dir(monkeypatch, tmp_path):
    """Storage paths redirected to a temp dir WITHOUT importing the Flask app
    (no OCR/route setup) — for tests of modules that only read and write the
    per-user document index (tests.helpers.add_record). Returns a user_id to
    use. Code that touches the session (locks, unlocks) needs `client`."""
    data_dir = tmp_path / "data"
    monkeypatch.setattr(config, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(config, "USERS_DIR", str(data_dir / "users"))
    monkeypatch.setattr(config, "CHROMA_DIR", str(data_dir / "chroma"))
    monkeypatch.setattr(config, "USERS_XLSX", str(tmp_path / "users.xlsx"))
    monkeypatch.setattr(config, "DOCUMENT_OWNERS_PATH", str(data_dir / "document_owners.json"))
    config.ensure_directories()
    return "vault_test_user"


@pytest.fixture()
def no_llm(monkeypatch):
    """Turns the local LLM off so answers come only from the deterministic
    paths (verbatim field / the document's own words): fast and repeatable."""
    from modules import rag
    monkeypatch.setattr(rag, "get_llm", lambda: None)
