import os, streamlit as st, textwrap
from typing import List, Dict, Any
from policyqa.rag import VectorStore
from policyqa.memory import Memory
from policyqa.utils import highlight_sentences, split_text_into_chunks
import json
import base64
import pandas as pd
import tempfile
import re
import pickle
import faiss, numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import docx
from pptx import Presentation

st.set_page_config(page_title="DocumentQA System Dashboard", page_icon="⚙️", layout="wide")

# Open API part — set OPENAI_API_KEY in your environment or a .env file
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

client = None
if OPENAI_API_KEY:
    from openai import OpenAI
    client = OpenAI()

def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode()
    except FileNotFoundError:
        return ""

img_base64 = get_base64_image("chat5.jpg")

if img_base64:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{img_base64}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        section[data-testid="stSidebar"] {{
            background-color: rgba(20, 20, 20, 0.85) !important;
            border-right: 1px solid #333;
        }}
        div[data-testid="metric-container"] {{
            background-color: rgba(30, 30, 30, 0.7);
            border: 1px solid #444;
            padding: 10px;
            border-radius: 8px;
        }}
        .system-panel {{
            background-color: rgba(25, 25, 25, 0.9);
            padding: 20px;
            border-radius: 10px;
            border: 1px solid #333;
            margin-bottom: 20px;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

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
        text = "\\n".join([p.text for p in doc.paragraphs])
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

with st.sidebar:
    st.title("⚙️ System Control")
    st.markdown("---")
    st.subheader("Document Management")
    uploaded_file = st.file_uploader("Upload Document", type=["pdf", "docx", "pptx", "txt"])
    if st.button("Process & Index Document", type="primary"):
        if uploaded_file is not None:
            with st.spinner("Extracting & Indexing Document..."):
                ext = os.path.splitext(uploaded_file.name)[1]
                os.makedirs("data", exist_ok=True)
                temp_path = os.path.join("data", uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                f_path, m_path = process_document(temp_path, uploaded_file.name, ext)
                
                # Reload vector store
                vs = VectorStore(f_path, m_path)
                vs.load()
                st.session_state.vs = vs
                st.success(f"Document '{uploaded_file.name}' successfully indexed and loaded!")
        else:
            st.error("Please upload a document first.")
            
    st.markdown("---")
    st.subheader("Query Configuration")
    top_k = st.slider("Retrieval Breadth (Top-K)", min_value=3, max_value=15, value=5, step=1)
    use_llm = st.toggle("Enable LLM Synthesis Engine", value=bool(OPENAI_API_KEY))
    
    st.markdown("---")
    st.subheader("Data Sources")
    index_path = st.text_input("FAISS Index Path", value="vectorstore/index.faiss")
    meta_path = st.text_input("Metadata Path", value="vectorstore/meta.pkl")
    
    st.markdown("---")
    if st.button("Purge System Memory", type="secondary"):
        st.session_state.mem = Memory()
        st.session_state.history = []
        st.success("Memory purged successfully.")

# Initialize session state
if "vs" not in st.session_state:
    st.session_state.vs = None
if "mem" not in st.session_state:
    st.session_state.mem = Memory()
if "history" not in st.session_state:
    st.session_state.history = []  

# Load vector store silently
if st.session_state.vs is None and os.path.exists(index_path) and os.path.exists(meta_path):
    vs = VectorStore(index_path, meta_path)
    vs.load()
    st.session_state.vs = vs

# Top Metrics Row
st.title("DocumentQA Analytics Dashboard")
m1, m2, m3, m4 = st.columns(4)
vs_status = "ONLINE" if st.session_state.vs else "OFFLINE"
chunks_count = len(st.session_state.vs.metadata) if st.session_state.vs and hasattr(st.session_state.vs, 'metadata') else 0
llm_engine = "GPT-4o-mini" if use_llm else "Extractive / BM25"

m1.metric("Vector Store Status", vs_status)
m2.metric("Indexed Chunks", chunks_count)
m3.metric("Synthesis Engine", llm_engine)
m4.metric("Queries Processed", len(st.session_state.history))

st.markdown("<br>", unsafe_allow_html=True)

# Main Tabbed Interface
tab_search, tab_logs, tab_explorer = st.tabs(["🔍 Search & Analysis", "🗂️ Query Logs", "📊 Document Explorer"])

def synthesize_answer(query: str, hits: List[Dict[str, Any]], use_llm: bool) -> str:
    context_parts = []
    for h in hits:
        source_cite = h.get('source', '')
        cite = f"({source_cite} p. {h.get('page', '?')})"
        context_parts.append(f"[{h['rank']}] {h['text']} {cite}")
    context = "\\n\\n".join(context_parts)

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
            return f"**SYSTEM WARNING: LLM Error [{e}].**\\n\\nFalling back to Extractive Engine.\\n\\n" + synthesize_answer(query, hits, use_llm=False)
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
        return textwrap.shorten(joined, width=1300, placeholder=" ...")

with tab_search:
    st.markdown('<div class="system-panel">', unsafe_allow_html=True)
    with st.form("query_form"):
        col_input, col_btn = st.columns([5, 1])
        with col_input:
            prompt = st.text_input("Enter Query Parameters:", placeholder="e.g., What are the short-term financial objectives?")
        with col_btn:
            st.markdown("<br>", unsafe_allow_html=True)
            submit_query = st.form_submit_button("Execute Query", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if submit_query and prompt.strip():
        if st.session_state.vs is None:
            st.error("SYSTEM HALTED: Vector Store is OFFLINE.")
        else:
            with st.spinner("Processing query across vector space..."):
                mem = st.session_state.mem
                resolved_query = mem.resolve_followup(prompt)
                topic = mem.infer_topic(resolved_query)
                
                hits = st.session_state.vs.search(resolved_query, k=top_k)
                answer = synthesize_answer(resolved_query, hits, use_llm=use_llm)
                
                mem.add_turn(user_msg=prompt, assistant_msg=answer, topic=topic)
                st.session_state.history.append({"query": prompt, "resolved": resolved_query, "answer": answer, "hits": hits})
    
    # Display the most recent result in a split pane view
    if st.session_state.history:
        latest = st.session_state.history[-1]
        
        st.markdown("### Analysis Results")
        res_col1, res_col2 = st.columns([2, 1])
        
        with res_col1:
            st.markdown("#### Synthesized Output")
            st.info(latest["answer"])
            
            st.markdown("#### Query Context Resolution")
            st.code(f"Original Input : {latest['query']}\\nResolved Query : {latest['resolved']}")
            
        with res_col2:
            st.markdown("#### Retrieved Context Nodes")
            for h in latest["hits"]:
                source_str = h.get('source', '')
                with st.expander(f"Node Rank {h['rank']} (Score: {h['score']:.3f}) - {source_str} Pg. {h.get('page','?')}"):
                    st.write(h["text"])

with tab_logs:
    if not st.session_state.history:
        st.info("System logs are empty.")
    else:
        log_data = []
        for i, entry in enumerate(reversed(st.session_state.history)):
            log_data.append({
                "ID": len(st.session_state.history) - i,
                "Input Query": entry["query"],
                "Resolved Query": entry["resolved"],
                "Retrieved Nodes": len(entry["hits"])
            })
        st.dataframe(pd.DataFrame(log_data), use_container_width=True)
        
        st.markdown("---")
        st.subheader("Topic Tracking Memory")
        st.code(f"Current Topic Thread: {st.session_state.mem.last_topic or 'None'}")

with tab_explorer:
    st.markdown("### Vector Store Explorer")
    if st.session_state.vs and hasattr(st.session_state.vs, 'metadata'):
        meta = st.session_state.vs.metadata
        st.write(f"**Total Indexed Chunks:** {len(meta)}")
        
        df_meta = pd.DataFrame(meta)
        if not df_meta.empty:
            cols = ["source", "page", "text"]
            df_meta = df_meta[[c for c in cols if c in df_meta.columns] + [c for c in df_meta.columns if c not in cols]]
            st.dataframe(df_meta, use_container_width=True)
        else:
            st.warning("Metadata structure is empty or invalid.")
    else:
        st.warning("Vector store is not loaded or metadata is inaccessible.")
