# IndicBERT — the Indian-language stage of the document pipeline

[IndicBERT v2](https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only) is a language
model by AI4Bharat (IIT Madras), trained on **23 Indian languages + English**. It's a
BERT-base encoder (~278M parameters, 1.1 GB, MIT licence) and runs fully locally on CPU.
After the one-time download, no internet connection, token, or external API is used.

## Where it sits in the pipeline

```
 image / PDF
     │
     ▼
 1. PaddleOCR ─────────── reads the text off the page
     │
     ▼
 2. IndicBERT stage ───── processes Indian-language text
     │                     • language detection (every document is tagged)
     │                     • one consistent Unicode form, so a word always looks the same
     │                     • sub-word splitting for keyword search
     ▼
 3. Embedding model ───── e5 turns each chunk into a vector  ──►  ChromaDB
     │
  question ──► same IndicBERT stage ──► retrieval:
     │           e5 semantic search  +  keyword search (words + IndicBERT sub-words)
     │           └─► IndicBERT re-ranks the top results for Indian-language questions
     ▼
 4. Local LLM ─────────── writes the answer from the retrieved text only
                          (then checked against it; see modules/grounding.py)
```

## What IndicBERT does in the app

| Stage | What | Code | Needs the model? |
|---|---|---|---|
| Ingestion + questions | **Language detection**: every document is tagged with its language(s) | `indicbert/scripts.py` | No (rule-based, from each letter's Unicode script) |
| Ingestion + questions | **Tokenization for all Indian scripts**: whole words in any of the 12 scripts; Hindi/Marathi question words ignored like English ones | `modules/query_processing.py` | No |
| Retrieval | **Sub-word keyword terms**: IndicBERT's word pieces as extra search terms | `query_processing.indic_subword_terms` | Yes |
| Retrieval | **Contextual re-ranking**: the top results for an Indian-language question are re-scored by how well each covers the question's words *in context* (BERTScore-style matching with IndicBERT) | `modules/retrieval.indicbert_rerank`, `indicbert/service.match_scores` | Yes |
| Demo | Fill-in-the-blank prediction (e.g. an OCR-misread word), sentence vectors | `indicbert/service.py` | Yes |

How much each retrieval signal actually helps is **measured, not assumed**. Run
`py -m indicbert.evaluate` to reproduce the results below.

## Measured results

The benchmark (`eval_data.py`) has 18 OCR-style documents in Hindi, Marathi, Tamil,
Bengali, Telugu and English, built like a real vault: several insurance policies, bills
and prescriptions share field names and names. It has 42 questions, 35 in Indian
languages. *hit@1* = the right document is ranked first.

| Search setup | Clean text | With OCR errors¹ | Indian-language questions, with OCR errors¹ |
|---|---|---|---|
| Keywords only | 79% | 50% | 54% |
| Keywords + IndicBERT sub-words | 86% | 60% | 66% |
| e5 semantic search only | 93% | 83% | 83% |
| e5 + IndicBERT re-ranking | 93% | 88% | 89% |
| Hybrid: e5 + keywords (the app before IndicBERT) | 100% | 79% | 77% |
| **Hybrid + IndicBERT sub-words + re-ranking (the app now)** | **100%** | **86%** | **86%** |

¹ 15% of Indian-script characters dropped or misread, a typical level for real scans.
The difference between setups is widest with OCR errors, because IndicBERT's contextual
matching still recognises a word with a missing vowel sign, while exact matching doesn't.
Re-ranking adds about 0.5 s per Indian-language question on a 4-core laptop CPU. English
questions skip it. Heavier re-rank weights than the default 0.3 did *worse*, so IndicBERT
works as a correction on top of the hybrid search, not as the main ranker.

## What it is *not* for

- **Not the answer generator.** IndicBERT is an *encoder*: it reads and compares text but
  doesn't write any. Answers come from the local LLM and the verbatim extractive
  answerer, both grounded in the retrieved text.
- **Not a replacement for the embedding model.** e5 stays the vector-search model: it's
  trained so similar meanings get similar vectors, and IndicBERT's raw vectors aren't
  (the notebook shows the comparison). IndicBERT adds a signal on top.
- **Task-specific skills need fine-tuning.** Classifying Indian-language documents or
  extracting names/dates (NER) is what IndicBERT is designed to be *fine-tuned* for,
  which needs labelled examples. See the last section of the notebook.

## Install (one time)

```
py -m indicbert.download_model          # Windows
python3 -m indicbert.download_model     # macOS / Linux
```
Downloads the model to `models/indicbert-v2/` (~1.1 GB). No account or token needed.
Restart the app. IndicBERT then re-ranks Indian-language questions silently: it prints
nothing to the terminal. The chat's "How this was answered" panel shows "IndicBERT
re-ranking" / "IndicBERT sub-words" when it took part.

Settings (in `.env`):

| Setting | Default | Meaning |
|---|---|---|
| `INDICBERT_ENABLED` | `1` | `0` switches IndicBERT off (everything still works; Indian-language search then uses whole words only) |
| `INDICBERT_RERANK_WEIGHT` | `0.5` | How much the re-ranking counts against the hybrid score. `0` turns re-ranking off |
| `INDICBERT_RERANK_TOP_N` | `8` | How many top results it re-scores |

The older, smaller IndicBERT v1 (`ai4bharat/indic-bert`, ALBERT, 12 languages, 135 MB)
also works. It's gated on Hugging Face, so click *Agree* on its page, put
`HF_TOKEN=hf_...` in `.env`, and set `INDICBERT_REPO=ai4bharat/indic-bert` and
`INDICBERT_MODEL_DIR=models/indic-bert` before downloading.

## Files

| File | What it is |
|---|---|
| `service.py` | Loads the local model lazily: `tokenize`, `match_scores`, `embed`, `fill_mask`, `subword_pieces` |
| `scripts.py` | Rule-based language detection |
| `download_model.py` | The one-time download + sanity check |
| `eval_data.py` / `evaluate.py` | Multilingual retrieval benchmark and the script that scores each retrieval setup |
| `IndicBERT_Demo.ipynb` | Walk-through notebook with live outputs, for demos |

## Run the notebook

Open `IndicBERT_Demo.ipynb` in VS Code and pick the project's `.venv` as the kernel, or
re-run it from the command line:
```
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace indicbert\IndicBERT_Demo.ipynb
```
