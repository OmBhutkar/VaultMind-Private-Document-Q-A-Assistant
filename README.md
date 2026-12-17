<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:4F46E5,100:06B6D4&height=200&section=header&text=VaultMind&fontSize=70&fontColor=ffffff&fontAlignY=38&desc=Private%20Document%20Q%26A%20Assistant&descAlignY=60&descSize=20" alt="VaultMind" width="100%"/>

<p>
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1000&color=4F46E5&center=true&vCenter=true&width=700&lines=Upload+any+document+%F0%9F%93%84;Ask+in+English%2C+Hindi%2C+Marathi+or+by+voice+%F0%9F%8E%99%EF%B8%8F;Get+answers+with+sources+%E2%9C%85;100%25+offline+%E2%80%94+your+data+never+leaves+your+PC+%F0%9F%94%90" alt="Typing SVG" />
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.9%20–%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Runs-100%25%20Offline-2EA44F?style=for-the-badge&logo=shield&logoColor=white"/>
  <img src="https://img.shields.io/badge/Tests-700%2B%20passing-success?style=for-the-badge&logo=pytest&logoColor=white"/>
  <img src="https://img.shields.io/badge/OCR-25%2B%20languages-0062B0?style=for-the-badge&logo=googletranslate&logoColor=white"/>
</p>

<p>
  <a href="#-features">Features</a> •
  <a href="#%EF%B8%8F-tech-stack">Tech Stack</a> •
  <a href="#%EF%B8%8F-architecture">Architecture</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-models">Models</a> •
  <a href="#%EF%B8%8F-configuration">Configuration</a> •
  <a href="#-documentation">Docs</a>
</p>

</div>

---

## 🌟 Overview

**VaultMind** is a private document vault with an AI assistant built in. Each user signs in, uploads their
documents (bills, policies, certificates, statements, scans and photos), and simply **asks questions about
them**. Every answer comes **only from that user's own documents**, with the source shown.

Everything (OCR, search, AI answers, translation, voice) runs **on your own computer**. No cloud API, no data
sharing.

<div align="center">

| 📄 **35+** file formats | 🌏 **25+** OCR languages | 🧠 **7** local AI models | 🧪 **700+** tests | 🔒 **0** cloud calls |
|:---:|:---:|:---:|:---:|:---:|

</div>

---

## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

### 📥 Smart document intake
- Reads **images, scanned PDFs, Word, Excel, PowerPoint, OpenDocument, RTF, web pages, e-mails, e-books,
  text, CSV, JSON, XML and YAML**
- **Multilingual OCR** with per-line language routing, so one page can mix scripts
- Uses a PDF's own text layer when it has one, and OCR when it doesn't
- **Auto-classifies** each document into a category folder
- **Duplicate detection** and smart renaming

</td>
<td width="50%" valign="top">

### 💬 Chat with your documents
- **RAG** answers built only from your own documents
- **Citations** and a "how this was answered" panel
- **Source preview** highlights the exact page an answer came from
- **Calculations** on amounts, and table questions
- **Conversation context**, so follow-up questions just work
- Answer cache for instant repeat answers

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🌏 Indian languages and voice
- Ask in **Marathi, Hindi, Tamil** and more. The question is translated with **NLLB-200**, answered, and
  translated back
- **IndicBERT v2** re-ranks results for Indian-script questions
- 🎙️ **Voice questions** with faster-whisper, on your own PC

</td>
<td width="50%" valign="top">

### 🔔 Organise and stay on top
- **Alerts** for due dates and expiries found in documents
- Custom reminders, snooze, and **calendar (.ics) export**
- ♻️ **Recycle bin** to restore deleted documents
- 📑 **PDF and text export** of chats
- Chat history, notes, and shared read-only views

</td>
</tr>
</table>

### 🛡️ Private by design
- **Per-user isolation**: every vector-store query requires the user's ID, from the signed session only
- Another user's document returns **404**, so its existence is never revealed
- Optional document lock, and **no external API calls** at all

---

## 🛠️ Tech Stack

### 🖥️ Backend and web
<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white"/>
  <img src="https://img.shields.io/badge/Werkzeug-333333?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Jinja2-B41717?style=for-the-badge&logo=jinja&logoColor=white"/>
  <img src="https://img.shields.io/badge/Waitress%20%2F%20Gunicorn-499848?style=for-the-badge&logo=gunicorn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Requests-2CA5E0?style=for-the-badge&logo=python&logoColor=white"/>
</p>

### 🎨 Frontend
<p>
  <img src="https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white"/>
  <img src="https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white"/>
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black"/>
  <img src="https://img.shields.io/badge/Light%20%2F%20Dark%20theme-6E40C9?style=for-the-badge&logo=themoviedatabase&logoColor=white"/>
</p>

### 🔍 OCR and document reading
<p>
  <img src="https://img.shields.io/badge/PaddleOCR%20v5%2Fv6-0062B0?style=for-the-badge&logo=paddlepaddle&logoColor=white"/>
  <img src="https://img.shields.io/badge/PaddlePaddle-2932E1?style=for-the-badge&logo=paddlepaddle&logoColor=white"/>
  <img src="https://img.shields.io/badge/PaddleX-3B5BDB?style=for-the-badge&logo=paddlepaddle&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyMuPDF-E10098?style=for-the-badge&logo=adobeacrobatreader&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pillow-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/BeautifulSoup-43B02A?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/openpyxl-217346?style=for-the-badge&logo=microsoftexcel&logoColor=white"/>
</p>

### 🧠 AI, search and RAG
<p>
  <img src="https://img.shields.io/badge/ChromaDB-FF6F61?style=for-the-badge&logo=databricks&logoColor=white"/>
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white"/>
  <img src="https://img.shields.io/badge/ONNX%20Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white"/>
  <img src="https://img.shields.io/badge/ONNX-005CED?style=for-the-badge&logo=onnx&logoColor=white"/>
  <img src="https://img.shields.io/badge/CTranslate2-FF4500?style=for-the-badge&logo=opennmt&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"/>
  <img src="https://img.shields.io/badge/Sentence--Transformers-FF9D00?style=for-the-badge&logo=huggingface&logoColor=white"/>
  <img src="https://img.shields.io/badge/Hugging%20Face%20Hub-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"/>
  <img src="https://img.shields.io/badge/SentencePiece-4285F4?style=for-the-badge&logo=google&logoColor=white"/>
</p>

### 🤖 AI models (all local)
<p>
  <img src="https://img.shields.io/badge/Qwen2.5--1.5B--Instruct-7B3FE4?style=for-the-badge&logo=alibabacloud&logoColor=white"/>
  <img src="https://img.shields.io/badge/BAAI%20BGE--M3-1F6FEB?style=for-the-badge&logo=huggingface&logoColor=white"/>
  <img src="https://img.shields.io/badge/multilingual--e5--small-0A66C2?style=for-the-badge&logo=huggingface&logoColor=white"/>
  <img src="https://img.shields.io/badge/IndicBERT%20v2-FF9933?style=for-the-badge&logo=huggingface&logoColor=white"/>
  <img src="https://img.shields.io/badge/NLLB--200%20(Meta)-0467DF?style=for-the-badge&logo=meta&logoColor=white"/>
  <img src="https://img.shields.io/badge/faster--whisper-412991?style=for-the-badge&logo=openai&logoColor=white"/>
  <img src="https://img.shields.io/badge/BGE%20Reranker%20v2-1F6FEB?style=for-the-badge&logo=huggingface&logoColor=white"/>
</p>

### 🎙️ Voice, export and tools
<p>
  <img src="https://img.shields.io/badge/faster--whisper-412991?style=for-the-badge&logo=audacity&logoColor=white"/>
  <img src="https://img.shields.io/badge/sounddevice-555555?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/ReportLab-CC0000?style=for-the-badge&logo=adobeacrobatreader&logoColor=white"/>
  <img src="https://img.shields.io/badge/iCalendar%20(.ics)-4285F4?style=for-the-badge&logo=googlecalendar&logoColor=white"/>
</p>

### 🧪 Testing and DevOps
<p>
  <img src="https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white"/>
  <img src="https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white"/>
  <img src="https://img.shields.io/badge/Windows%20%7C%20macOS%20%7C%20Linux-0078D6?style=for-the-badge&logo=windows&logoColor=white"/>
</p>

<details>
<summary><b>📋 Full tech stack table (click to open)</b></summary>

| Layer | Technology | Used for |
|---|---|---|
| Web framework | **Flask 3**, Werkzeug, Jinja2 | Routes, session login, pages |
| Production server | Waitress (Windows), Gunicorn (Linux / Docker) | Serving the app |
| Frontend | HTML5, CSS3, vanilla JavaScript | Dashboard, chat, documents, alerts, light/dark theme |
| OCR engine | **PaddleOCR 3** (PP-OCRv5/v6), PaddlePaddle, PaddleX | Reading images and scanned PDFs in 25+ languages |
| Image processing | OpenCV (contrib), Pillow, NumPy | Pre-processing, TIFF/GIF/WebP frames |
| PDF | **PyMuPDF** | Text layer and page rendering |
| Office and web | openpyxl, BeautifulSoup4, standard-library XML | Word, Excel, PowerPoint, OpenDocument, HTML, e-books |
| Vector database | **ChromaDB** | Per-user document chunks |
| RAG | **LangChain** (core + text splitters) | Prompt templates, chunking |
| Embeddings | **BAAI/bge-m3** on **ONNX Runtime** (int8), multilingual-e5-small (Sentence-Transformers) | Turning text into vectors |
| Re-ranking | **IndicBERT v2** (PyTorch), BGE Reranker v2 (optional, ONNX) | Better results for Indian-language questions |
| LLM | **Qwen2.5-1.5B-Instruct** on **CTranslate2** (int8) | Writing the answers, locally on CPU |
| Translation | **Meta NLLB-200** (600M) on CTranslate2 | Indian-language questions ↔ English |
| Speech to text | **faster-whisper** (small), sounddevice | Voice questions |
| Model hub | Hugging Face Hub, Transformers, SentencePiece | Downloads and tokenizers |
| Users | openpyxl (`users.xlsx`) | User store, swappable for a database |
| Export | ReportLab, iCalendar | Chat PDF export, calendar reminders |
| Testing | **pytest** (700+ tests), Jupyter | Unit, isolation and real-OCR tests |
| Deployment | Docker, `.bat` / `.sh` one-click starters | Running anywhere |

</details>

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph IN["📥 Intake"]
        A[📤 Upload] --> B{Has its own text?}
        B -- "Word · Excel · HTML · e-mail" --> C[📖 Direct readers]
        B -- "Image · scanned PDF" --> D[🔍 PaddleOCR<br/>per-line language routing]
    end
    subgraph IDX["🧠 Indexing"]
        C --> E[🏷️ Classify · chunk]
        D --> E
        E --> F[BGE-M3 embeddings<br/>ONNX Runtime int8]
        F --> G[(🗄️ ChromaDB<br/>per-user)]
    end
    subgraph ASK["💬 Answering"]
        Q[❓ Question<br/>text or 🎙️ voice] --> T[🌐 NLLB-200<br/>translate if Indic]
        T --> R[🔎 Retrieve top chunks<br/>+ IndicBERT re-rank]
        G --> R
        R --> L[🤖 Qwen2.5-1.5B<br/>CTranslate2]
        L --> S[✅ Answer + sources]
    end
    style IN fill:#EEF2FF,stroke:#4F46E5
    style IDX fill:#ECFEFF,stroke:#06B6D4
    style ASK fill:#F0FDF4,stroke:#22C55E
```

---

## 🚀 Quick Start

### 🪟 Windows (one click)

1. Install **[Python 3.12](https://www.python.org/downloads/release/python-3129/)** and tick **"Add Python to
   PATH"**. PaddleOCR supports Python 3.9 to 3.12.
2. Double-click **`START_HERE_Windows.bat`**.
3. Download the models once (see [Models](#-models)).
4. Open **http://127.0.0.1:5000**, register, upload a document, and start asking. 🎉

### 🍎 macOS / 🐧 Linux

```bash
bash start_here_mac_linux.sh
```

### 🔧 Manual setup

```powershell
git clone https://github.com/OmBhutkar/VaultMind-Private-Document-Q-A-Assistant.git
cd VaultMind-Private-Document-Q-A-Assistant
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install paddlepaddle -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
.venv\Scripts\python tools\download_models.py
.venv\Scripts\python app.py
```

### 🐳 Docker

```bash
docker build -t vaultmind .
docker run -p 5000:5000 -v ./models:/app/models vaultmind
```

---

## 📦 Models

The models are **not stored in this repository**, because they are about 14 GB. Download them once into
`models/`:

```powershell
.venv\Scripts\python tools\download_models.py            # every model (≈ 9 GB of downloads)
.venv\Scripts\python tools\download_models.py --check    # see what is already there
.venv\Scripts\python tools\download_models.py --only bge-m3,voice
```

| Part | Model | Runtime | Folder |
|---|---|---|---|
| 🔍 OCR | PaddleOCR PP-OCRv5/v6 | PaddlePaddle | `models/paddlex/` |
| 🧠 Embeddings (main) | `BAAI/bge-m3` | ONNX Runtime, int8 | `models/bge-m3-onnx/` |
| 🧠 Embeddings (backup) | `intfloat/multilingual-e5-small` | Sentence-Transformers | `models/multilingual-e5-small/` |
| 🇮🇳 Indic re-ranking | IndicBERT v2 | PyTorch | `models/indicbert-v2/` |
| 🌐 Translation | `facebook/nllb-200-distilled-600M` | CTranslate2 | `models/nllb-200-distilled-600m-ct2-int8/` |
| 🤖 Answers (LLM) | `Qwen/Qwen2.5-1.5B-Instruct` | CTranslate2, int8 | `models/qwen2.5-1.5b-ct2-int8/` |
| 🎙️ Voice | `Systran/faster-whisper-small` | CTranslate2 | `models/faster-whisper-small/` |

📘 There are step-by-step commands for every model in **[MODELS_DOWNLOAD_GUIDE.md](MODELS_DOWNLOAD_GUIDE.md)**.

> 💡 The app starts even before every model is downloaded. Until BGE-M3 is exported it uses the e5 embeddings.

---

## ⚙️ Configuration

Copy `.env.example` to `.env` and change only what you need:

| Variable | Default | What it does |
|---|---|---|
| `SECRET_KEY` | random | Signs the login cookie. Set it so logins survive a restart |
| `LLM_PROVIDER` | `ctranslate2` | `ctranslate2`, `transformers`, or `none` (answers without an LLM) |
| `MODELS_DIR` | `models` | Where the models live |
| `RAG_TOP_K` | `5` | Chunks read per question |
| `LLM_CONTEXT_CHARS` | `3000` | How much text the LLM reads: the speed vs accuracy setting |
| `TRANSLATION_ENABLED` | `1` | Translate Indian-language questions |
| `MAX_UPLOAD_MB` | `25` | Upload size limit |

The full list is in [`.env.example`](.env.example).

---

## 🧪 Testing

```powershell
.venv\Scripts\python -m pytest tests -q                                   # the full suite (700+ tests)
.venv\Scripts\python -m pytest tests/test_isolation.py -v                 # users never see each other's data
.venv\Scripts\python -m pytest tests/test_multilingual_ocr.py -m real_ocr  # real OCR on 35 sample images
```

---

## 📁 Project Structure

```text
📦 VaultMind
├── 🐍 app.py                  Flask app: routes, login, upload, chat
├── ⚙️ config.py               All settings (read from .env)
├── 🧩 modules/                OCR pipeline, classifier, embeddings, vector store, RAG, LLM, translation
├── 🔍 ocr/                    PaddleOCR engine with per-line language routing
├── 📖 readers/                Word, Excel, PowerPoint, HTML, e-mail, e-book and text readers
├── 🇮🇳 indicbert/              Indian-language re-ranking
├── 🎙️ voice/                  Speech to text
├── 🔔 alerts/                 Due dates, reminders, calendar export
├── 💬 chat_history/ · chat_actions/ · answer_cache/ · knowledge/
├── 📑 pdf_export/ · ♻️ recycle_bin/ · 🔎 source_preview/
├── 🎨 templates/ · static/    Pages, styles, scripts
├── 🛠️ tools/                  Model download and BGE-M3 export
├── 🧪 tests/                  700+ tests, with sample images in 25+ languages
└── 📚 docs/                   Technical guide
```

---

## 📚 Documentation

| Document | What's inside |
|---|---|
| 📘 [docs/TECHNICAL_GUIDE.md](docs/TECHNICAL_GUIDE.md) | How everything is built, performance numbers, isolation, formats |
| 🔍 [ocr/README.md](ocr/README.md) | Multilingual OCR design and troubleshooting |
| 📦 [MODELS_DOWNLOAD_GUIDE.md](MODELS_DOWNLOAD_GUIDE.md) | Downloading every model |
| 🚀 [READ_ME_FIRST.txt](READ_ME_FIRST.txt) | The simplest "how do I start it" steps |

---

## ⚠️ Notes

- The translation model **NLLB-200** is licensed **CC-BY-NC-4.0 (non-commercial)**. For commercial use, choose
  another model with `TRANSLATION_MODEL`.
- PaddleOCR has no models for Bengali, Gujarati, Punjabi or Malayalam. Those pages are flagged "needs review".

---

<div align="center">

### 👨‍💻 Made by **[Om Bhutkar](https://github.com/OmBhutkar)**

⭐ **If you like this project, give it a star!** ⭐

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:06B6D4,100:4F46E5&height=100&section=footer" width="100%"/>

</div>
