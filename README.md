# 💬 AI DocumentQA System

A blazing-fast, full-stack AI document analysis system. Upload any English document (PDF, DOCX, PPTX, TXT) and ask questions about it. Answers are powered by **semantic search (FAISS + Sentence Transformers)** and optionally enhanced by **OpenAI GPT-4o-mini**.

Built with a modern **FastAPI backend** and a **React (Vite) frontend** featuring a premium dark cyberpunk UI.

---

## 🚀 Features

* **Multi-format document ingestion:** Upload PDF, DOCX, PPTX, or TXT files directly from the web UI.
* **Semantic Vector Search:** Powered by FAISS and Sentence Transformers for fast and accurate retrieval.
* **GPT-4o-mini Synthesis:** Optionally enable OpenAI's GPT-4o-mini to generate clean, cited answers (toggle on/off).
* **Extractive Fallback Engine:** Local inference without any API calls when OpenAI is disabled.
* **Built-in Conversation Memory:** The system resolves follow-up questions automatically.
* **Animated Premium Dark UI:** Cyberpunk-style glassmorphism React frontend with neon accents and micro-animations.
* **System Telemetry Dashboard:** Live metrics for Vector Store status, indexed nodes, and engine mode.
* **Source Node Viewer:** Transparently see which document chunks were retrieved and their confidence scores.

---

## 🗂️ Architecture

```
RagAI/
├── api.py            # FastAPI backend (REST API)
├── ingest.py         # (Legacy) CLI ingestion script
├── app.py            # (Legacy) Streamlit prototype - no longer used
├── policyqa/         # Core RAG modules (VectorStore, Memory, Utils)
├── data/             # Uploaded documents stored here
├── vectorstore/      # FAISS index and metadata
└── frontend/         # React (Vite) SPA frontend
    ├── src/
    │   ├── App.jsx   # Main React component
    │   └── index.css # Premium dark cyberpunk CSS
    └── public/
        └── ai_background.png  # Animated AI background image
```

---

## 📦 Installation

### 1. Backend (FastAPI)

```bash
# (Recommended) Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate   # macOS / Linux

# Install dependencies
pip install -r requirements.txt
pip install openai fastapi uvicorn python-multipart python-docx python-pptx
```

### 2. Frontend (React / Vite)

```bash
cd frontend
npm install
```

---

## 🔑 OpenAI Setup

Set your API key as an environment variable, or replace directly in `api.py`:

```bash
export OPENAI_API_KEY="sk-proj-..."
```

---

## ▶️ Running the System

### Step 1: Start the FastAPI Backend
```bash
uvicorn api:app --reload --port 8000
```
The API will be available at `http://localhost:8000`.

### Step 2: Start the React Frontend
```bash
cd frontend
npm run dev
```
Open the UI at `http://localhost:5173`.

---

## 💡 How to Use

1. Open `http://localhost:5173` in your browser.
2. In the sidebar, upload any **PDF, DOCX, PPTX, or TXT** document.
3. Click **"INITIATE UPLOAD"** to index the document.
4. Once the Vector Store shows **ONLINE**, type your query in the **COMMAND_INTERFACE**.
5. Hit **EXECUTE** to retrieve the answer with page citations.
6. Toggle **INFERENCE_ENGINE** in the sidebar to switch between GPT-4o-mini and local extractive mode.

---

## 📘 Example

**Query:** What are the government's short-term financial objectives?

**Answer (GPT-4o-mini):** The government's short-term objectives include stabilizing inflation and reducing external debt (financial_policy.pdf p. 12).