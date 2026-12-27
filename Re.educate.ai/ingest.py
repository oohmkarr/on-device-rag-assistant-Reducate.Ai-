import os
import pickle
import fitz  # PyMuPDF
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

PDF_PATH = "aicte_curriculum.pdf"
INDEX_PATH = "index.faiss"
META_PATH = "chunks.pkl"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBED_MODEL = "all-MiniLM-L6-v2"


def extract_and_chunk(pdf_path: str, chunk_size: int, overlap: int):
    doc = fitz.open(pdf_path)
    chunks = []
    for page_idx, page in enumerate(doc):
        text = page.get_text("text").strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if len(chunk_text) > 40:
                chunks.append({
                    "page": page_idx + 1,
                    "text": chunk_text
                })
            start += chunk_size - overlap
    return chunks


def main():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"Put your 40+ page PDF at {PDF_PATH}")

    print("1. Extracting and chunking PDF...")
    chunks = extract_and_chunk(PDF_PATH, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"   Created {len(chunks)} chunks.")

    print(f"2. Embedding with {EMBED_MODEL}...")
    model = SentenceTransformer(EMBED_MODEL)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    print("3. Building FAISS index...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print("Done! Saved index.faiss and chunks.pkl.")


if __name__ == "__main__":
    main()