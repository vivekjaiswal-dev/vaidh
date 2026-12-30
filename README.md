# Vaidh: a local evidence workspace for lawyers

**Live demo: https://vaidh-legal.streamlit.app** (free hosting: if it has gone to sleep, click wake up and give it a minute or two)

Search a legal library, check claims against the documents, and turn a meeting transcript into minutes, with **every result linked back to its source**. Runs on CPU with no paid API.

A personal project: one place to search case law, check what a document really says and keep meeting follow-ups straight.

## Try it
The demo has two kinds of sign-in. Use the one-click buttons, or these demo accounts:

| Role | Email | Password | Sees |
|---|---|---|---|
| Lawyer | `lawyer@vaidh.demo` | `lawyer-demo` | Both matters, research, review, model quality, security checks |
| Client | `client.a@vaidh.demo` or `client.b@vaidh.demo` | `client-demo` | Only their own documents and meeting notes, plus the law library |

These accounts are public and for demonstration only; this is not production authentication.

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
- Entity and claim-check rules were tuned on the sample documents, so their perfect scores are in-sample.

## Run it
The sample documents are not part of this repository; the [live demo](https://vaidh-legal.streamlit.app) runs with them. To run your own copy, put your data in `pack/data/` (or point `VAIDH_PACK` at its parent folder).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Python 3.11. The models download from this repo's [Releases](../../releases) on first start. Scripts for training, the dense index and OCR are in `train/`.

## Built with
Streamlit, onnxruntime, rank-bm25, PyMuPDF, networkx, PyTorch and Transformers (training), EasyOCR (training). Base models: `bge-small-en-v1.5`, `ms-marco-MiniLM-L-6-v2`, `distilroberta-base`.

*Sample data is synthetic or public. This is not legal advice.*

## Author
Vivek Jaiswal: [Portfolio](https://vivekjaiswal.vercel.app) · [GitHub](https://github.com/vivekkash2125-star) · [LinkedIn](https://www.linkedin.com/in/vivek-jaiswal-86060b2bb/)
