
from __future__ import annotations
import os, argparse, pickle, re
from typing import List, Dict, Any
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss, numpy as np
from tqdm import tqdm
from policyqa.utils import split_text_into_chunks

def read_pdf_with_pages(path: str) -> List[Dict[str, Any]]:
    reader = PdfReader(path)
    pages = []
    for i, p in enumerate(reader.pages, start=1):  # 1-based page numbers
        text = p.extract_text() or ""
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()
        pages.append({"page": i, "text": text})
    return pages

def build_chunks(pages, chunk_size=900, chunk_overlap=150):
    chunks = []
    for pg in pages:
        for ch in split_text_into_chunks(pg["text"], chunk_size, chunk_overlap):
            chunks.append({"text": ch, "page": pg["page"], "section": None})
    return chunks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, help="Path to the policy PDF")
    ap.add_argument("--outdir", default="vectorstore", help="Output folder for FAISS index + metadata")
    ap.add_argument("--chunk-size", type=int, default=900)
    ap.add_argument("--chunk-overlap", type=int, default=150)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    pages = read_pdf_with_pages(args.pdf)
    chunks = build_chunks(pages, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)

    model_name = os.environ.get("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    model = SentenceTransformer(model_name)

    texts = [c["text"] for c in chunks]
    embs = model.encode(texts, normalize_embeddings=True)
    embs = np.array(embs).astype("float32")

    index = faiss.IndexFlatIP(embs.shape[1])  # cosine similarity via inner product on normalized vectors
    index.add(embs)

    faiss_path = os.path.join(args.outdir, "index.faiss")
    meta_path = os.path.join(args.outdir, "meta.pkl")
    faiss.write_index(index, faiss_path)

    with open(meta_path, "wb") as f:
        pickle.dump(chunks, f)

    print(f"Saved index to {faiss_path} and metadata to {meta_path}.")
    print(f"Total chunks: {len(chunks)}")

if __name__ == "__main__":
    main()
