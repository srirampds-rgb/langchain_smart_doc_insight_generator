# 🧠 Personal Knowledge Explorer

A **semantic document search engine** built with Streamlit and LangChain — no LLM, no chatbot. Upload your own PDFs and instantly find the most relevant passages using vector similarity search.

---

## 💡 Concept

Upload your documents (Resume, Notes, Research Papers, Articles) → the app builds a **local FAISS semantic index** → search it with natural language queries → get the most relevant chunks ranked by similarity score.

> ✅ No OpenAI key required · ✅ Fully local · ✅ No RAG / chatbot complexity

---

## 🎯 Use Cases

| Document      | Example Query                          |
|---------------|----------------------------------------|
| Resume        | *"What are my key skills?"*            |
| Study notes   | *"Explain AI basics from my notes"*    |
| Finance docs  | *"Find info about investment strategy"* |
| Research PDFs | *"What methodology was used?"*         |

---

## 🏗️ Pipeline

```
Upload PDF(s)
    ↓
PyPDFLoader
    ↓
RecursiveCharacterTextSplitter
    ↓
HuggingFaceEmbeddings (MiniLM-L6-v2)
    ↓
FAISS Vector Store
    ↓
User Query
    ↓
similarity_search_with_score (Top-K)
    ↓
Display chunks with relevance score + keyword highlight
```

---

## 🚀 Quick Start

```bash
# 1 — Clone the repo
git clone <your-repo-url>
cd langchain_smart_doc_insight_generator

# 2 — Create & activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac / Linux

# 3 — Install dependencies
pip install -r requirements.txt

# 4 — Run the app
streamlit run app.py
```

---

## 🔥 Features

| Feature                   | Details                                              |
|---------------------------|------------------------------------------------------|
| 📄 Multi-file upload       | Upload & merge multiple PDFs into one knowledge base |
| 🔍 Semantic search         | MiniLM sentence embeddings + FAISS L2 similarity     |
| 📊 Similarity scores       | Distance-based relevance badge (High / Medium / Low) |
| ✨ Keyword highlighting     | Query words highlighted in matching chunks           |
| 💾 Save / Load FAISS index | Persist the vector store to disk for reuse           |
| ⚙️  Tunable settings       | Top-K, chunk size, overlap — all adjustable in sidebar |

---

## 📁 Project Structure

```
langchain_smart_doc_insight_generator/
│
├── app.py               ← Main Streamlit application
├── requirements.txt     ← Python dependencies
├── README.md
└── faiss_index/         ← (auto-created) Saved FAISS index
```

---

## 📦 Tech Stack

| Library                   | Role                          |
|---------------------------|-------------------------------|
| `streamlit`               | Web UI                        |
| `langchain-community`     | PyPDFLoader, FAISS wrapper    |
| `langchain-text-splitters`| RecursiveCharacterTextSplitter|
| `langchain-huggingface`   | HuggingFaceEmbeddings         |
| `faiss-cpu`               | Vector similarity search      |
| `sentence-transformers`   | MiniLM-L6-v2 model            |
| `pypdf`                   | PDF parsing                   |

---

## 🖼️ Screenshot

> Run `streamlit run app.py` and open `http://localhost:8501`

---

*Built as part of SE Practice — LangChain Semantic Search project.*
