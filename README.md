<div align="center">

# 🔐 VaultMind

### Private Document Q&A Assistant

**Upload your documents. Ask questions in your own language. Get answers with sources.**<br>
**Everything runs on your own computer. Nothing leaves it.**

![Python](https://img.shields.io/badge/Python-3.9%20–%203.12-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-web%20app-000000?logo=flask&logoColor=white)
![PaddleOCR](https://img.shields.io/badge/OCR-PaddleOCR%20v5%2Fv6-0062B0)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-FF6F61)
![ONNX](https://img.shields.io/badge/Embeddings-BGE--M3%20on%20ONNX-005CED?logo=onnx&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Qwen2.5%201.5B%20(local)-7B3FE4)
![Offline](https://img.shields.io/badge/Runs-100%25%20offline-2EA44F)

</div>

---

## ✨ What it does

VaultMind is a private document vault with a chatbot on top. Each user signs in, uploads their documents, and
chats with them. Every answer is built only from **that user's own documents**, and it shows where each answer came
from.

| | Feature | Details |
|---|---|---|
| 📄 | **Reads almost any document** | Images, scanned PDFs, Word, Excel, PowerPoint, web pages, e-mails, e-books, text, CSV, JSON, XML |
| 🌏 | **Multilingual OCR** | 25+ languages, mixed on one page, with no language menu: English, Hindi, Marathi, Tamil, Telugu, Kannada, Arabic, Chinese, Japanese, Russian and more |
| 💬 | **Chat with your documents** | Retrieval-augmented answers (RAG) with citations and a "how this was answered" panel |
| 🗣️ | **Ask in Indian languages** | Marathi and Hindi questions work on English documents: the question is translated, answered, and translated back |
| 🎙️ | **Voice questions** | Speak the question; faster-whisper turns it into text |
| 🗂️ | **Auto-sorting** | Each document is classified into a category folder automatically |
| 🔔 | **Alerts** | Due dates and expiries found in documents |
| 🛡️ | **Private by design** | Multi-user isolation in the vector store, session-based login, and no cloud calls |
| ♻️ | **Recycle bin, PDF export, source preview** | Restore deleted documents, export answers, see the exact page an answer came from |

---

## 🏗️ How it works

```mermaid
flowchart LR
    A[📤 Upload] --> B{Has its own text?}
    B -- "Word / Excel / HTML ..." --> C[📖 Direct readers]
    B -- "Image / scanned PDF" --> D[🔍 PaddleOCR<br/>per-line language routing]
    C --> E[🏷️ Classify + chunk]
    D --> E
    E --> F[🧠 BGE-M3 embeddings<br/>ONNX Runtime]
    F --> G[(🗄️ ChromaDB<br/>per-user)]
    Q[💬 Question<br/>text or voice] --> T[🌐 NLLB translate<br/>if Indian language]
    T --> R[🔎 Retrieve top chunks<br/>+ IndicBERT re-rank]
    G --> R
    R --> L[🤖 Qwen2.5 1.5B<br/>local LLM]
    L --> S[✅ Answer + sources]
```

---

## 🚀 Quick start

### Windows (easiest)

1. Install **Python 3.12** and tick **"Add Python to PATH"** during install.
   PaddleOCR supports only Python 3.9 to 3.12.
2. Double-click **`START_HERE_Windows.bat`**. The first run sets everything up.
3. Download the models once (see below).
4. Open **http://127.0.0.1:5000**, register an account, and upload a document.

### macOS / Linux

```bash
bash start_here_mac_linux.sh
```

### Manual setup

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install paddlepaddle -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
.venv\Scripts\python app.py
```

---

## 📦 Models

The models are **not stored in this repository**, because they are about 14 GB. Download them once into the
`models/` folder:

```powershell
.venv\Scripts\python tools\download_models.py            # every model (about 9 GB of downloads)
.venv\Scripts\python tools\download_models.py --check    # see what is already there
.venv\Scripts\python tools\download_models.py --only bge-m3,voice
```

| Part | Model | Folder |
|---|---|---|
| OCR | PaddleOCR PP-OCRv5/v6 | `models/paddlex/` |
| Embeddings (main) | `BAAI/bge-m3`, ONNX int8 | `models/bge-m3-onnx/` |
| Embeddings (backup) | `intfloat/multilingual-e5-small` | `models/multilingual-e5-small/` |
| Indian-language re-ranking | IndicBERT v2 | `models/indicbert-v2/` |
| Translation | `facebook/nllb-200-distilled-600M`, ctranslate2 | `models/nllb-200-distilled-600m-ct2-int8/` |
| Answers (LLM) | `Qwen/Qwen2.5-1.5B-Instruct`, ctranslate2 int8 | `models/qwen2.5-1.5b-ct2-int8/` |
| Voice | `Systran/faster-whisper-small` | `models/faster-whisper-small/` |

📘 There are step-by-step commands for every model in **[MODELS_DOWNLOAD_GUIDE.md](MODELS_DOWNLOAD_GUIDE.md)**.

> ℹ️ The app starts even before every model is downloaded. Until BGE-M3 is exported it uses the e5 embeddings,
> and without the translator, Indian-language questions only match documents in the same language.

---

## ⚙️ Configuration

Copy `.env.example` to `.env` and change only what you need. The main settings:

| Variable | Default | What it does |
|---|---|---|
| `SECRET_KEY` | random | Signs the login cookie. Set it so logins survive a restart |
| `LLM_PROVIDER` | `ctranslate2` | `ctranslate2`, `transformers`, or `none` (answers without an LLM) |
| `MODELS_DIR` | `models` | Where the models live |
| `RAG_TOP_K` | `5` | Chunks read per question |
| `LLM_CONTEXT_CHARS` | `3000` | How much text the LLM reads: the main speed vs accuracy setting |
| `TRANSLATION_ENABLED` | `1` | Translate Indian-language questions |
| `MAX_UPLOAD_MB` | `25` | Upload size limit |

The full list is in [`.env.example`](.env.example).

---

## 🧪 Tests

```powershell
.venv\Scripts\python -m pytest tests -q                          # all tests
.venv\Scripts\python -m pytest tests/test_isolation.py -v        # users can never see each other's documents
.venv\Scripts\python -m pytest tests/test_multilingual_ocr.py -m real_ocr   # real OCR on 35 sample images
```

---

## 📁 Project layout

```text
app.py                  Flask app: routes, login, upload, chat
config.py               All settings (read from .env)
modules/                Core: OCR pipeline, classifier, embeddings, vector store, RAG, LLM, translation
ocr/                    PaddleOCR engine with per-line language routing
readers/                Direct text readers: Word, Excel, PowerPoint, HTML, e-mail, e-books, text
indicbert/              Indian-language re-ranking
voice/                  Voice-to-text
alerts/                 Due-date and expiry alerts
chat_history/, chat_actions/, answer_cache/, knowledge/
pdf_export/, recycle_bin/, source_preview/
templates/, static/     Web pages and styles
tools/                  Model download and BGE-M3 export
tests/                  Test suite, with sample images in many languages
docs/TECHNICAL_GUIDE.md Full technical guide
```

---

## 📚 More documentation

- **[docs/TECHNICAL_GUIDE.md](docs/TECHNICAL_GUIDE.md)**: how everything is built, performance numbers,
  multi-user isolation, and supported formats in detail
- **[ocr/README.md](ocr/README.md)**: multilingual OCR design and troubleshooting
- **[MODELS_DOWNLOAD_GUIDE.md](MODELS_DOWNLOAD_GUIDE.md)**: downloading the models
- **[READ_ME_FIRST.txt](READ_ME_FIRST.txt)**: the simplest "how do I start it" steps

---

## ⚠️ Notes

- The translation model NLLB-200 is licensed **CC-BY-NC-4.0 (non-commercial)**. For commercial use, choose
  another model with `TRANSLATION_MODEL`.
- PaddleOCR has no models for Bengali, Gujarati, Punjabi or Malayalam. Those pages are flagged "needs review".

<div align="center">

Made by **[Om Bhutkar](https://github.com/OmBhutkar)**

</div>
