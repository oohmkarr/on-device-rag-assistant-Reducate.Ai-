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
```

---

## Tech Stack

* **LLM (Local):** `qwen3:1.7b` via [Ollama](https://ollama.com/) (<4B parameters, runs offline)
* **Embeddings:** `all-MiniLM-L6-v2` (Hugging Face `sentence-transformers`)
* **Vector Store:** FAISS (`faiss-cpu`)
* **Language & Environment:** Python (Anaconda), VS Code, Windows
* **Evaluation & Scoring:** Python scripts + Microsoft Excel

---

## Repository Structure

```text
on-device-rag-assistant/
├── ingest.py                                      # Parses PDF, chunks text, builds local FAISS index
├── app.py                                         # Interactive local Q&A CLI with page citations
├── eval.py                                        # Runs 25-question benchmark & logs latency/RAM
├── requirements.txt                               # Python dependencies
├── README.md                                      # Project guide, results & setup
├── ONE_PAGE_NOTE.md                               # Tools used, time spent & Week 1 roadmap
├── .gitignore                                     # Excludes local indexes, caches & large files
├── part_b_evaluation/
│   ├── eval_baseline_chunk500.csv                 # Run 1 raw results (chunk=500, K=4)
│   └── eval_chunk1000.csv                         # Run 2 raw results (K=6)
└── part_c_universities/
    └── part_c_25_private_indian_universities.csv  # Scored & ranked 25 Indian private universities
```

---

## Quick Start (Run in Under 10 Minutes)

### 1. Prerequisites
* **Python 3.10+** (or Anaconda)
* **Ollama** installed and running locally

### 2. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/on-device-rag-assistant.git
cd on-device-rag-assistant
```

### 3. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 4. Pull the Local LLM
```bash
ollama pull qwen3:1.7b
```

### 5. Build the Local Vector Index
Place `aicte_curriculum.pdf` in the project root, then run:
```bash
python ingest.py
```
This generates the local FAISS index (`index.faiss`) and chunk store (`chunks.pkl`).

### 6. Run the Assistant
```bash
python app.py
```
Ask any question about the curriculum. Every response returns the answer along with the exact source page numbers—or `"This information is not in the document."` if the context does not contain the answer.

### 7. Reproduce the 25-Question Evaluation (Optional)
```bash
python eval.py
```

---

## Part B: Evaluation Results (25 Test Questions)

Evaluated on **25 hand-written questions**: **10 Easy**, **10 Hard**, and **5 Unanswerable** (out-of-document). Each run logged top similarity score, retrieved pages, response time (latency), RAM usage, manual accuracy (`0/1`), and hallucination (`Yes/No`).

### Before vs. After Comparison

| Metric | Baseline (`chunk=500, K=4`) | Run 2 (`eval_chunk1000`, `K=6`) | Change |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | **15/25 (60.0%)** | **14/25 (56.0%)** | **-4.0%** |
| **Hallucination Rate** | **8/25 (32.0%)** | **9/25 (36.0%)** | **+4.0%** |
| **Unanswerable Refusal Rate** | **5/5 (100.0%)** | **5/5 (100.0%)** | 0.0% |
| **Avg Response Time (Latency)** | **1.05 s** *(median 0.95 s)* | **1.55 s** *(1.21 s warm; median 1.07 s)* | +0.50 s |
| **Response Time Range** | 0.21 s – 3.26 s | 0.33 s – 9.82 s *(Q1 cold start)* | — |
| **Peak / Mean RAM Used** | **512.7 MB / 511.7 MB** | **513.0 MB / 511.7 MB** | +0.3 MB |

### Category-Wise Breakdown

| Category | Baseline Acc | Run 2 Acc | Baseline Hallucinations | Run 2 Hallucinations | Avg Latency (Base → Run 2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Easy (10 Qs)** | 6/10 (60.0%) | 6/10 (60.0%) | 4/10 (40.0%) | 4/10 (40.0%) | 0.92 s → 1.89 s |
| **Hard (10 Qs)** | 4/10 (40.0%) | 3/10 (30.0%) | 4/10 (40.0%) | 5/10 (50.0%) | 1.59 s → 1.81 s |
| **Unanswerable (5 Qs)** | 5/5 (100.0%) | 5/5 (100.0%) | 0/5 (0.0%) | 0/5 (0.0%) | 0.25 s → 0.36 s |

> Raw per-question audit logs: [`eval_baseline_chunk500.csv`](part_b_evaluation/eval_baseline_chunk500.csv) and [`eval_chunk1000.csv`](part_b_evaluation/eval_chunk1000.csv).

### Key Takeaway
Increasing retrieved context from **`K=4` to `K=6`** on the same index slightly **reduced accuracy (-4.0%)** and **increased latency (+0.50 s)** because extra table fragments distracted the small `1.7B` model (e.g., Q18 confused 16 total semester credits with 3 Project Work credits). Meanwhile, the strict grounding prompt achieved **5/5 (100%) clean refusals** in **0.25–0.36 s** with zero hallucinations across both runs.

### Top 3 Failure Modes & What I Would Fix Next
1. **Flattened Table Misalignment (Easy Q3, Q4, Q9):** Plain-text PDF extraction stripped row/column alignment, causing impossible L-T-P credit splits and miscategorized courses.
   * *Fix:* Switch to table-aware extraction (`pdfplumber` or `Docling`).
2. **Wrong-Number Pickup Under Larger Context (Hard Q18 in Run 2):** With `K=6`, `qwen3:1.7b` grabbed semester totals instead of course-specific credits.
   * *Fix:* Keep `TOP_K = 4` and add a lightweight reranker to filter noisy chunks.
3. **Course-Category & Lab Hallucinations (Easy Q6, Hard Q13, Q19, Q20):** Under sparse retrieval, the model substituted electives for core courses or invented Python/R labs for basic sciences.
   * *Fix:* Add **Hybrid Search (BM25 + FAISS)** so exact course codes (`BS104`, `EEC401`) retrieve reliably.

## Quick Start & Execution Commands (Run in Under 10 Minutes)

### 1. Navigate to the Project Folder
Open PowerShell (or VS Code terminal) and move into the project directory:
```powershell
cd "re.educate.ai"
ls
```

### 2. Install Python Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Pull the Local LLM via Ollama
Make sure [Ollama](https://ollama.com/) is installed and running locally, then pull the model:
```powershell
ollama pull qwen3:1.7b
```

### 4. Build the Local Vector Index (Part A)
Ensure `aicte_curriculum.pdf` is in the project folder, then run:
```powershell
python ingest.py
```
This parses the PDF, creates chunks, embeds them with `all-MiniLM-L6-v2`, and saves `index.faiss` and `chunks.pkl` locally.

### 5. Run the Local RAG Assistant (Part A)
```powershell
python app.py
```
Ask any question about the curriculum. Every response includes the grounded answer and the exact source page numbers—or a clean refusal if the information is not in the document.

### 6. Run the 25-Question Evaluation (Part B)
```powershell
python eval.py
```

### 7. Anaconda Fallback (Windows)
If `python` does not point to your Anaconda environment, replace `python` in the commands above with:
```powershell
C:/Users/omkar/anaconda3/python.exe ingest.py
C:/Users/omkar/anaconda3/python.exe app.py
C:/Users/omkar/anaconda3/python.exe eval.py
```
---

## Part C: 25 Private Indian Universities Scoring

Using public data, 25 private Indian universities were scored (`1–5` scale) on five weighted features to identify the best fits for an AI-enabled campus:

* **Tech / AI Readiness (25%):** Dedicated AI/ML, Data Science, or CSE departments, labs, and research output.
* **Student Scale & Reach (20%):** Overall UG/PG student enrollment footprint.
* **Industry / Placement Focus (20%):** Publicly reported placement track record and recruiter density.
* **Decision Speed / Accessibility (20%):** Private/deemed governance agility for piloting campus tools.
* **NAAC / NIRF Reputation (15%):** Accreditation and national ranking visibility.

### Top 5 Ranked Universities

| Rank | University | City / State | Weighted Score (/100) | Why It Ranks in the Top 5 |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **BITS Pilani (incl. Goa/Hyderabad)** | Pilani, RJ | **92.0** | Tier-1 AI/engineering readiness (5/5), elite placements (5/5), and top reputation (5/5). |
| **1** | **VIT (Vellore Institute of Technology)** | Vellore, TN | **92.0** | Matches BITS on tech readiness (5/5) & reputation (5/5) with unmatched student scale (5/5). |
| **3** | **PES University** | Bengaluru, KA | **89.0** | Direct Bengaluru tech ecosystem pipeline with 5/5 AI readiness and 5/5 placements. |
| **4** | **KIIT University** | Bhubaneswar, OD | **87.0** | Leading large-scale Eastern private university (5/5 scale & reputation, 4/5 across all others). |
| **5** | **MIT World Peace University (MIT-WPU)** | Pune, MH | **85.0** | Large Pune tech campus (5/5 scale) with strong private-governance agility (5/5 decision speed). |

> Full 25-university dataset: [`part_c_25_private_indian_universities.csv`](part_c_universities/part_c_25_private_indian_universities.csv).

---

## One-Page Note (Tools, Time Spent & Week 1 Plan)

* **Tools Used:** Python (Anaconda), VS Code, Ollama (`qwen3:1.7b`), Hugging Face (`all-MiniLM-L6-v2`), FAISS vector index, `aicte_curriculum.pdf`, Microsoft Excel.
* **Time Spent:**
  * Part A (Build local RAG pipeline & scripts): ~4–5 hours
  * Part B (25-question test set, manual scoring, Run 2 comparison & analysis): ~3–4 hours
  * Part C (25 private Indian universities research & weighted scoring sheet): ~2 hours
  * Part D (Demo recording, README cleanup & final packaging): ~1–2 hours
* **What I Would Build in Week One With You:**
  1. Replace plain-text PDF parsing with **table-aware extraction** (`pdfplumber` or `Docling`) to eliminate credit-table hallucinations.
  2. Add **Hybrid Search (BM25 + FAISS)** so exact course codes and policy
