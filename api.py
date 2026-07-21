import os
import re
import pickle
import base64
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import docx
from pptx import Presentation

from policyqa.rag import VectorStore
from policyqa.memory import Memory
from policyqa.utils import highlight_sentences, split_text_into_chunks

# Open API part — set OPENAI_API_KEY in your environment or .env file
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

client = None
if OPENAI_API_KEY:
    from openai import OpenAI
    client = OpenAI()

app = FastAPI(title="DocumentQA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global State
vector_store = None
memory = Memory()

# Ensure data dirs exist
os.makedirs("data", exist_ok=True)
os.makedirs("vectorstore", exist_ok=True)

# Load existing vector store on startup
index_path = "vectorstore/index.faiss"
meta_path = "vectorstore/meta.pkl"
if os.path.exists(index_path) and os.path.exists(meta_path):
    vector_store = VectorStore(index_path, meta_path)
    vector_store.load()


def extract_text(file_path: str, ext: str) -> List[Dict[str, Any]]:
    pages = []
    ext = ext.lower()
    
    if ext == ".pdf":
        reader = PdfReader(file_path)
        for i, p in enumerate(reader.pages, start=1):
            text = p.extract_text() or ""
            text = re.sub(r"\s+", " ", text).strip()
            pages.append({"page": i, "text": text})
    elif ext == ".docx":
        doc = docx.Document(file_path)
        text = "\n".join([p.text for p in doc.paragraphs])
        text = re.sub(r"\s+", " ", text).strip()
        pages.append({"page": 1, "text": text})
    elif ext == ".pptx":
        prs = Presentation(file_path)
        for i, slide in enumerate(prs.slides, start=1):
            text = []
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text.append(shape.text)
            full_text = " ".join(text)
            full_text = re.sub(r"\s+", " ", full_text).strip()
            pages.append({"page": i, "text": full_text})
    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
            text = re.sub(r"\s+", " ", text).strip()
            pages.append({"page": 1, "text": text})
            
    return pages


def process_document(file_path: str, filename: str, ext: str, outdir: str = "vectorstore"):
    pages = extract_text(file_path, ext)
    
    chunks = []
    for pg in pages:
        for ch in split_text_into_chunks(pg["text"], 900, 150):
            chunks.append({"text": ch, "page": pg["page"], "source": filename})
            
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]
    embs = model.encode(texts, normalize_embeddings=True)
    embs = np.array(embs).astype("float32")
    
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    
    os.makedirs(outdir, exist_ok=True)
    faiss_path = os.path.join(outdir, "index.faiss")
    meta_path = os.path.join(outdir, "meta.pkl")
    faiss.write_index(index, faiss_path)
    with open(meta_path, "wb") as f:
        pickle.dump(chunks, f)
        
    return faiss_path, meta_path


def synthesize_answer(query: str, hits: List[Dict[str, Any]], use_llm: bool) -> str:
    context_parts = []
    for h in hits:
        source_cite = h.get('source', '')
        cite = f"({source_cite} p. {h.get('page', '?')})"
        context_parts.append(f"[{h['rank']}] {h['text']} {cite}")
    context = "\n\n".join(context_parts)

    if use_llm and OPENAI_API_KEY and client:
        prompt = f"""You are a professional system assistant answering queries based on an indexed document.
Use ONLY the provided CONTEXT. If the answer is not present, declare it explicitly.
Always cite source documents and page numbers based on the context.

Query: {query}

CONTEXT:
{context}

Response (professional, concise, cited):
"""
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role":"user","content":prompt}],
                temperature=0.2,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f"**SYSTEM WARNING: LLM Error [{e}].**\n\nFalling back to Extractive Engine.\n\n" + synthesize_answer(query, hits, use_llm=False)
    else:
        stitched = []
        for h in hits:
            s = highlight_sentences(query, h["text"])
            source_cite = h.get('source', '')
            cite = f"({source_cite} p. {h.get('page', '?')})"
            if s:
                stitched.append(f"{s} {cite}")
        if not stitched:
            return "No relevant information found in the indexed corpus."
        joined = " ".join(stitched)
        
        # Simple truncation for extractive fallback
        if len(joined) > 1300:
            joined = joined[:1300] + " ..."
        return joined


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_llm: bool = True

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    global vector_store
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".pdf", ".docx", ".pptx", ".txt"]:
        raise HTTPException(status_code=400, detail="Unsupported file format")
    
    temp_path = os.path.join("data", file.filename)
    with open(temp_path, "wb") as f:
        f.write(await file.read())
        
    f_path, m_path = process_document(temp_path, file.filename, ext)
    
    vector_store = VectorStore(f_path, m_path)
    vector_store.load()
    
    return {"message": f"Document '{file.filename}' successfully indexed.", "chunks_indexed": len(vector_store.metadata)}

@app.post("/query")
def execute_query(req: QueryRequest):
    global memory, vector_store
    if vector_store is None:
        raise HTTPException(status_code=400, detail="Vector store offline. Please upload a document.")
        
    resolved_query = memory.resolve_followup(req.query)
    topic = memory.infer_topic(resolved_query)
    
    hits = vector_store.search(resolved_query, k=req.top_k)
    answer = synthesize_answer(resolved_query, hits, use_llm=req.use_llm)
    
    memory.add_turn(user_msg=req.query, assistant_msg=answer, topic=topic)
    
    # We can convert numpy types in hits to native float for JSON serialization if needed
    for h in hits:
        h['score'] = float(h['score'])
        
    return {
        "original_query": req.query,
        "resolved_query": resolved_query,
        "answer": answer,
        "hits": hits,
        "topic": topic
    }

@app.get("/stats")
def get_stats():
    global vector_store, memory
    status = "ONLINE" if vector_store else "OFFLINE"
    chunks = len(vector_store.metadata) if vector_store and hasattr(vector_store, 'metadata') else 0
    return {
        "status": status,
        "indexed_chunks": chunks,
        "topic": memory.last_topic or "None"
    }

@app.post("/purge")
def purge_memory():
    global memory
    memory = Memory()
    return {"message": "Memory purged."}
