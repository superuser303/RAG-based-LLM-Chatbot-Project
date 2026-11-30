---
title: Hybrid RAG Chatbot (Nemotron 3.5 Lightning)
emoji: 🤖
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# 🤖 Hybrid RAG Chatbot — Nemotron 3.5 Lightning

A document-grounded **Retrieval-Augmented Generation (RAG)** chatbot built with **Gradio 6**, **Sentence-Transformers**, **NumPy + BM25 Hybrid Search**, and **NVIDIA Nemotron 3.5 Lightning**.

Upload multiple PDFs, build a hybrid semantic + lexical index with page-level metadata, and ask questions with live token streaming and verifiable source citations.

---

## ✨ Features

* **Hybrid Search (Dense + Lexical):** Combines L2-normalized dense embeddings (`all-MiniLM-L6-v2` via NumPy cosine similarity) with keyword matching (`BM25Okapi`) merged via **Reciprocal Rank Fusion (RRF)**.
* **Page-Level Source Citations:** Indexes PDFs page-by-page (`filename.pdf · p. X · chunk Y`) and instructs the LLM to cite exact sources and page numbers.
* **Automatic LLM Failover:** Streams responses via Hugging Face `InferenceClient` (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`) as the primary backend, automatically falling back to **OpenRouter** if the primary provider hits rate limits or downtime.
* **Python 3.15 Compatible:** Uses pure NumPy matrix operations for exact cosine similarity search—requiring zero `faiss-cpu` C++ wheel dependencies.
* **Retrieval Debugger:** Built-in accordion panel showing retrieved chunks and cosine similarity scores for every query.

---

## 🏗️ Architecture

1. **Ingestion & Chunking (`build_index`):** Extracts text page-by-page using `pypdf` and splits content into overlapping 500-word chunks (`100`-word overlap).
2. **Dual Indexing:** Encodes chunks locally into 384-dimensional normalized vectors (`float32`) and builds a `BM25Okapi` token index in memory.
3. **RRF Hybrid Retrieval (`retrieve`):** Scores candidate chunks using both cosine similarity (filtered by `MIN_COSINE_SCORE = 0.20`) and BM25 lexical rank, merging the top `k = 4` passages.
4. **Grounded Streaming Generation (`stream_nemotron`):** Injects retrieved context into the system prompt and streams answers token-by-token into the Gradio chat interface.

---

## 🚀 Quickstart (Local / VS Code)

### 1. Clone & Create Virtual Environment
```bash
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv .venv
