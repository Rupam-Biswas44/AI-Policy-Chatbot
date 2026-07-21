
from __future__ import annotations
import os, pickle, numpy as np
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
import faiss

EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

class VectorStore:
    def __init__(self, index_path: str, meta_path: str):
        self.index_path = index_path
        self.meta_path = meta_path
        self.model = SentenceTransformer(EMBED_MODEL_NAME)
        self.index = None
        self.meta = None

    def load(self):
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "rb") as f:
            self.meta = pickle.load(f)

    def embed(self, texts: List[str]) -> np.ndarray:
        return np.array(self.model.encode(texts, normalize_embeddings=True))

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        qv = self.embed([query]).astype("float32")
        D, I = self.index.search(qv, k)
        out = []
        for rank, (i, d) in enumerate(zip(I[0], D[0])):
            if i == -1: 
                continue
            m = self.meta[i]
            out.append({
                "rank": rank+1,
                "score": float(d),
                "text": m["text"],
                "page": m.get("page"),
                "section": m.get("section"),
            })
        return out
