# How to download the models

The `models` folder in this zip is empty. The models were left out to keep the zip small (about 14 GB).
Download them once on the new PC with the commands below. They take about 9 GB of downloads.
Exporting BGE-M3 needs about 8 GB of free RAM.

Run every command from the project folder (the folder that has `app.py`).

## 1. Set up Python and the environment

Use Python 3.12. PaddleOCR supports only Python 3.9 to 3.12.

The `.venv` in this zip was made on another laptop and may not work on a new PC. If it gives errors, delete it
and make a new one:

```powershell
rmdir /s /q .venv
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install paddlepaddle -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.venv\Scripts\python -m pip install -r requirements.txt
```

Or double-click `START_HERE_Windows.bat`. It sets up the environment on its own.

## 2. Download all models (one command)

```powershell
.venv\Scripts\python tools\download_models.py
```

To see what is already downloaded, without downloading anything:

```powershell
.venv\Scripts\python tools\download_models.py --check
```

## 3. Or download each model on its own

| Step | Model | What it does | Command | Goes to |
|---|---|---|---|---|
| ocr | PaddleOCR PP-OCRv5/v6 | Reads scanned PDFs and images | `.venv\Scripts\python tools\download_models.py --only ocr` | `models\paddlex\` |
| bge-m3 | BAAI/bge-m3, exported to ONNX int8 | Main embeddings (search) | `.venv\Scripts\python tools\download_models.py --only bge-m3` | `models\bge-m3-onnx\` |
| e5 | intfloat/multilingual-e5-small | Backup embeddings | `.venv\Scripts\python tools\download_models.py --only e5` | `models\multilingual-e5-small\` |
| indicbert | ai4bharat/IndicBERTv2-MLM-only | Indian-language re-ranking | `.venv\Scripts\python tools\download_models.py --only indicbert` | `models\indicbert-v2\` |
| llm | Qwen/Qwen2.5-1.5B-Instruct, ct2 int8 | Writes the answers | `.venv\Scripts\python tools\download_models.py --only llm` | `models\qwen2.5-1.5b-ct2-int8\` |
| translation | facebook/nllb-200-distilled-600M, ct2 | Translates Indian-language questions | `.venv\Scripts\python tools\download_models.py --only translation` | `models\nllb-200-distilled-600m-ct2-int8\` |
| voice | Systran/faster-whisper-small | Voice input | `.venv\Scripts\python tools\download_models.py --only voice` | `models\faster-whisper-small\` |
| reranker (optional) | BAAI/bge-reranker-v2-m3 | Extra re-ranking, only with `RERANKER_ENABLED=1` | `.venv\Scripts\python tools\download_models.py --only reranker` | `models\bge-reranker-v2-m3-onnx\` |

You can join steps with commas, for example: `--only bge-m3,voice`.

The same downloads can also be run through each module:

```powershell
.venv\Scripts\python setup_ocr_models.py
.venv\Scripts\python tools\export_bge_m3.py
.venv\Scripts\python -m indicbert.download_model
.venv\Scripts\python -m modules.llm download
.venv\Scripts\python -m modules.translation download
.venv\Scripts\python -m voice.transcriber download
.venv\Scripts\python export_reranker_onnx.py
```

## 4. Notes

- Each step runs on its own, so if one fails (for example because there is no internet), the others still run.
  Run the failed step again with `--only <step>`.
- The source checkpoints the models were converted from are kept in `models\huggingface\`.
- To keep the models on another drive, set `MODELS_DIR` in `.env` (see `.env.example`).
- Then start the app with `START_HERE_Windows.bat`.
