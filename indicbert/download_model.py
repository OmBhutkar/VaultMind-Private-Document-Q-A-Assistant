"""
One-time download of IndicBERT (config.INDICBERT_REPO, default
ai4bharat/IndicBERTv2-MLM-only, ~1.1 GB) into config.INDICBERT_MODEL_DIR —
PyTorch weights + tokenizer only. After this, the app uses the local copy
only: no internet or token needed.

Run from the project folder:
    py -m indicbert.download_model          (Windows)
    python3 -m indicbert.download_model     (macOS / Linux)

IndicBERT v2 needs no Hugging Face account. The older ai4bharat/indic-bert
(v1) is gated: to use it instead, click "Agree" on its model page while
logged in, put HF_TOKEN=hf_... in .env, and set
INDICBERT_REPO=ai4bharat/indic-bert and INDICBERT_MODEL_DIR=models/indic-bert.
"""

from __future__ import annotations

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Everything either IndicBERT version needs (v2: tokenizer.json; v1:
# spiece.model). Only files that exist in the chosen repo are downloaded;
# TensorFlow/Flax checkpoints are skipped.
_FILES = ["config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json",
          "special_tokens_map.json", "spiece.model", "spiece.vocab", "README.md"]


def _load_dotenv(path: str) -> None:
    """Same minimal KEY=VALUE loader as app.py (real env vars win)."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> int:
    _load_dotenv(os.path.join(BASE_DIR, ".env"))
    sys.path.insert(0, BASE_DIR)
    import config
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    token = os.environ.get("HF_TOKEN") or None  # only needed for the gated v1 model

    print(f"Downloading {config.INDICBERT_REPO} -> {config.INDICBERT_MODEL_DIR} ...")
    try:
        snapshot_download(config.INDICBERT_REPO, local_dir=config.INDICBERT_MODEL_DIR,
                          allow_patterns=_FILES, token=token)
    except GatedRepoError:
        print(f"{config.INDICBERT_REPO} is gated. Open its page on huggingface.co while logged "
              f"in, click 'Agree', put HF_TOKEN=hf_... in .env, then run this again.")
        return 1

    from indicbert.service import IndicBERT, is_downloaded
    if not is_downloaded():
        print("Download finished but some model files are missing — please run this again.")
        return 1

    model = IndicBERT(config.INDICBERT_MODEL_DIR)
    sample = "मेरी बीमा पॉलिसी की समाप्ति तिथि क्या है"
    print("Sanity check — tokenizing:", sample)
    print("   ", model.tokenize(sample))
    print(f"Encoder loaded: {model.encoder.config.num_hidden_layers} layers, "
          f"hidden size {model.encoder.config.hidden_size}.")
    print("IndicBERT is installed locally and ready. Restart the app to start using it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
