# Vaidh: a local evidence workspace for lawyers

Search a legal library, check claims against the documents, and turn a meeting transcript into minutes, with **every result linked back to its source**. Runs on CPU with no paid API and no login.

Built for the Exploration Lab (IIT Kanpur) Applied AI Developer assignment.

## Features
- **Documents:** native text extraction with a quality check that falls back to OCR (English and Hindi), rule-based entities with click-to-source, duplicate detection by content, versioned corrections.
- **Search:** BM25, dense embeddings and hybrid (reciprocal rank fusion) with strict court, date and type filters, plus a small knowledge graph whose every edge carries its supporting passage.
- **Reranking:** fine-tuned cross-encoder, with an ablation on hard negatives.
- **Evidence review:** field-by-field comparison of two documents and claim checking.
- **Meetings:** fine-tuned DistilRoBERTa labels 12 speech roles, then builds minutes that say "not stated" instead of guessing.
- **Client isolation:** one client's files, caches and minutes are never visible to another.

## How it fits together
```mermaid
flowchart LR
  F[PDFs] --> X[Extract / OCR] --> C[Chunks with offsets]
  C --> S[BM25] & D[Dense ONNX]
  S & D --> H[Hybrid RRF] --> G[Graph expansion] --> R[Reranker] --> A[Answer with source links]
  T[Transcript] --> M[Role classifier] --> N[Minutes]
```
Training runs in Google Colab (`train/`); models are exported to ONNX and run locally with `onnxruntime`.

## Results (10 public test questions, passage level)
| Method | Recall@5 | MRR@5 |
|---|---|---|
| BM25 | 0.50 | 0.40 |
| Dense | 0.40 | 0.25 |
| Hybrid | 0.50 | 0.32 |
| Hybrid + reranker (with hard negatives) | 0.60 | 0.55 |
| Hybrid + reranker (without hard negatives) | 0.60 | 0.53 |

- Meeting role macro-F1: **0.04 untrained → 0.83 fine-tuned** (337 held-out spans, synthetic data).
- BM25 as a precomputed sparse matrix: **44.5 ms → 0.62 ms** per query with identical top-5.
- OCR character error rate: 0.009 (English scan), 0.094 (Hindi scan).

## Honest limitations
- Hybrid does not beat BM25 at passage level.
- The reranker ablation is inconclusive: validation was saturated and the test set is only 10 questions.
- The knowledge graph did not change retrieval scores.
- Entity and claim-check rules were tuned on the supplied samples, so their perfect scores are in-sample.

Details are in [docs/Technical_Report.pdf](docs/Technical_Report.pdf).

## Run it
The assignment's dataset is **not included** in this repository. You need your own copy of the `Applied_AI_Student_Pack`.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
$env:VAIDH_PACK = "C:\path\to\Applied_AI_Student_Pack"
streamlit run app.py
```
Python 3.11. The models download from this repo's [Releases](../../releases) on first start. The dense index is built with `train/build_dense.py` and OCR output with `train/ocr_scans.py` (see `colab/`).

## Built with
Streamlit, onnxruntime, rank-bm25, PyMuPDF, networkx, PyTorch and Transformers (training), EasyOCR (training). Base models: `bge-small-en-v1.5`, `ms-marco-MiniLM-L-6-v2`, `distilroberta-base`.

**AI assistance:** much of the code and documentation was written with Claude Code (Anthropic).

*Sample data is synthetic or public. This is not legal advice.*
