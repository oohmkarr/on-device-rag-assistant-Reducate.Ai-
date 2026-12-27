import os
import csv
import time
import pickle
import psutil
import faiss
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

INDEX_PATH = "index.faiss"
META_PATH = "chunks.pkl"
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "qwen3:1.7b"
TOP_K = 6
OUTPUT_CSV = "eval_chunk1000.csv"

QUESTIONS = [
    # Easy (10)
    ("Easy", "How many total credits are required to complete the B.Tech program in AI & Data Science?"),
    ("Easy", "What is the full title of this AICTE Model Curriculum document?"),
    ("Easy", "Which subjects are included in the Basic Science Courses (BSC) category?"),
    ("Easy", "What is the typical credit distribution between theory and lab/practical courses in Semester 1?"),
    ("Easy", "What are the core objectives of the induction program for first-year students?"),
    ("Easy", "List any three Professional Core Courses (PCC) mentioned in the curriculum."),
    ("Easy", "What is the recommended duration of the mandatory summer internship or project?"),
    ("Easy", "Which programming language is primarily introduced in the Programming for Problem Solving course?"),
    ("Easy", "What are the credit hours for Engineering Graphics / Design?"),
    ("Easy", "What is the minimum passing or credit requirement mentioned for the B.Tech degree?"),
    # Hard (10)
    ("Hard", "Compare the total credits allocated to Professional Core Courses (PCC) versus Professional Elective Courses (PEC) across the entire degree."),
    ("Hard", "Which courses act as prerequisites for Machine Learning or Deep Learning, and in which semester are they typically taught?"),
    ("Hard", "Summarize the progression of mathematics courses from Semester 1 to Semester 4."),
    ("Hard", "List all the Open Elective Courses (OEC) options recommended for AI & Data Science students along with their suggested semesters."),
    ("Hard", "How does the curriculum integrate ethics, data privacy, or societal impact into its courses?"),
    ("Hard", "Which exact textbooks are recommended for the Database Management Systems (DBMS) course?"),
    ("Hard", "What are the course outcomes (COs) listed for the Artificial Intelligence or Data Structures & Algorithms course?"),
    ("Hard", "How many total credits are dedicated strictly to Project Work / Major Project in the final year?"),
    ("Hard", "Identify three courses that specifically include Python, R, or TensorFlow/PyTorch in their lab syllabus."),
    ("Hard", "If a student wants to specialize in Natural Language Processing (NLP), which sequence of core and elective courses should they take?"),
    # Unanswerable (5)
    ("Unanswerable", "What is the annual tuition fee for B.Tech AI & Data Science at private universities in Mumbai?"),
    ("Unanswerable", "What is the hostel fee and mess charge at IIT Bombay?"),
    ("Unanswerable", "Who is the current Chairman of AICTE in 2026?"),
    ("Unanswerable", "What was the average placement package for B.Tech AI & DS graduates in India in 2025?"),
    ("Unanswerable", "Which GPU model is required by AICTE for student laptops in this course?"),
]


def retrieve(query, embedder, index, chunks, top_k=TOP_K):
    q_emb = embedder.encode([query], normalize_embeddings=True)
    q_emb = np.array(q_emb, dtype="float32")
    scores, indices = index.search(q_emb, top_k)
    return [
        {"score": float(s), "page": chunks[i]["page"], "text": chunks[i]["text"]}
        for s, i in zip(scores[0], indices[0]) if i != -1
    ]


def generate_answer(query, hits):
    context = "\n\n".join([f"[Page {c['page']}]\n{c['text']}" for c in hits])
    prompt = f"""You are a helpful academic assistant.
Answer the user's question ONLY using the provided context below.
Always cite the page number(s) like (Page X).
If the answer is not in the context, reply exactly: "This information is not in the document."

Context:
{context}

Question: {query}
Answer:"""
    res = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
        think=False
    )
    return res["message"]["content"].strip()


def main():
    print("Loading embedder and FAISS index...")
    embedder = SentenceTransformer(EMBED_MODEL)
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        chunks = pickle.load(f)

    proc = psutil.Process(os.getpid())
    rows = []
    total_time = 0.0

    for i, (category, q) in enumerate(QUESTIONS, 1):
        t0 = time.time()
        hits = retrieve(q, embedder, index, chunks, TOP_K)
        ans = generate_answer(q, hits)
        elapsed = time.time() - t0
        total_time += elapsed
        mem_mb = proc.memory_info().rss / (1024 * 1024)
        pages = ", ".join(str(h["page"]) for h in hits)

        print(f"[{i:02d}/25] {category:12s} | {elapsed:.2f}s | Score: {hits[0]['score']:.3f} | Pages: {pages}")
        rows.append({
            "ID": i,
            "Category": category,
            "Question": q,
            "Answer": ans,
            "Top_Score": round(hits[0]["score"], 3),
            "Pages_Retrieved": pages,
            "Latency_Sec": round(elapsed, 2),
            "RAM_MB": round(mem_mb, 1),
            "Manual_Score_0_or_1": "",
            "Hallucinated_Yes_No": ""
        })

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone! Saved {OUTPUT_CSV} | Avg Latency: {total_time / len(QUESTIONS):.2f}s")


if __name__ == "__main__":
    main()