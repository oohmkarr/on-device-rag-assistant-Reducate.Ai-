# On-Device Local RAG Assistant (AICTE Model Curriculum)

A fully local, privacy-first Retrieval-Augmented Generation (RAG) question-answering assistant built over the **AICTE Model Curriculum for B.Tech in AI & Data Science** (`aicte_curriculum.pdf`). It runs **100% on-device** with zero cloud calls, zero paid APIs, and explicit page-level citations for every answer.

> **Demo & Pitch Video (Part D):** `[Paste your Google Drive / Loom / YouTube link here]`

---

## Architecture Overview

```text
aicte_curriculum.pdf
        │
        ▼
[ingest.py] ──► Chunking (500 chars) + Embeddings (all-MiniLM-L6-v2) ──► FAISS Vector Index
                                                                                 │
User Question ──► Embed Query ──► Top-K Similarity Search ───────────────────────┘
                                          │
                                          ▼
                          Strict Grounding Prompt + Context Chunks
                                          │
                                          ▼
                            Ollama (qwen3:1.7b, local)
                                          │
                                          ▼
                   Grounded Answer + Page Citations (or Clean Refusal)
