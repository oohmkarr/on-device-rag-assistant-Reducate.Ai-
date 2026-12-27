import os
import time
import pickle
import psutil
import faiss
import numpy as np
import ollama
import streamlit as st
from sentence_transformers import SentenceTransformer

INDEX_PATH = "index.faiss"
META_PATH = "chunks.pkl"
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "qwen3:1.7b"
TOP_K = 4

st.set_page_config(page_title="On-Device AI Assistant", layout="wide")
st.title("On-Device Document Q&A Assistant")
st.caption(f"Model: `{LLM_MODEL}` (local via Ollama) | Embeddings: `{EMBED_MODEL}` | 100% offline")


@st.cache_resource
def load_resources():
    embedder = SentenceTransformer(EMBED_MODEL)
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        chunks = pickle.load(f)
    return embedder, index, chunks


def retrieve(query: str, embedder, index, chunks, top_k: int = TOP_K):
    q_emb = embedder.encode([query], normalize_embeddings=True)
    q_emb = np.array(q_emb, dtype="float32")
    scores, indices = index.search(q_emb, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results.append({
                "score": float(score),
                "page": chunks[idx]["page"],
                "text": chunks[idx]["text"]
            })
    return results


def generate_answer(query: str, retrieved_chunks: list, strict_mode: bool = True):
    context = "\n\n".join(
        [f"[Page {c['page']}]\n{c['text']}" for c in retrieved_chunks]
    )
    if strict_mode:
        prompt = f"""You are a helpful academic assistant.
Answer the user's question ONLY using the provided context below.
Always cite the page number(s) like (Page X).
If the answer is not in the context, reply exactly: "This information is not in the document."

Context:
{context}

Question: {query}
Answer:"""
    else:
        prompt = f"""Use the context below to answer the question.

Context:
{context}

Question: {query}
Answer:"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
        think=False
    )
    return response["message"]["content"]


if not (os.path.exists(INDEX_PATH) and os.path.exists(META_PATH)):
    st.error("Index not found. Run `ingest.py` first!")
    st.stop()

embedder, index, chunks = load_resources()

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-K passages", 1, 8, TOP_K)
    strict_mode = st.checkbox("Strict grounding (anti-hallucination prompt)", value=True)
    st.divider()
    mem_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    st.metric("App RAM Usage", f"{mem_mb:.1f} MB")

query = st.text_input("Ask a question about the document:")

if st.button("Ask") and query.strip():
    start_time = time.time()
    hits = retrieve(query, embedder, index, chunks, top_k=top_k)
    answer = generate_answer(query, hits, strict_mode=strict_mode)
    elapsed = time.time() - start_time

    st.subheader("Answer")
    st.write(answer)

    col1, col2 = st.columns(2)
    col1.metric("Response Time", f"{elapsed:.2f} s")
    col2.metric("Top Similarity Score", f"{hits[0]['score']:.3f}")

    st.subheader("Source Passages Used")
    for h in hits:
        with st.expander(f"Page {h['page']} (Similarity: {h['score']:.3f})"):
            st.write(h["text"])