# 🏥 Medicare RAG API

A production-style Retrieval-Augmented Generation (RAG) system built using **FastAPI**, **LangChain**, **FAISS**, **Ollama**, and **BAAI/bge-base-en-v1.5** embeddings.

The system answers questions from the Medicare handbook by retrieving the most relevant document chunks and generating grounded responses using a local LLM.

---

# Features

- PDF document ingestion using **PyMuPDF**
- Dynamic chunk sizing based on document characteristics
- Semantic embeddings using **BAAI/bge-base-en-v1.5**
- FAISS vector database for efficient similarity search
- Local LLM inference using **Ollama (mistral:latest)**
- FastAPI REST API
- Swagger API documentation
- Source page tracking
- Confidence score generation
- Production-style modular architecture

---

# Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | FastAPI |
| LLM | Ollama (mistral:latest) |
| Framework | LangChain |
| Embeddings | BAAI/bge-base-en-v1.5 |
| Vector Database | FAISS |
| PDF Processing | PyMuPDF |
| Language | Python 3.11+ |

---

# Project Structure

```text
rag-medicare-assignment/
│
├── app/
│   ├── pdf_loader.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── generator.py
│   └── __init__.py
│
├── data/
│   └── medicare.pdf
│
├── vector_db/
│   ├── index.faiss
│   └── index.pkl
│
├── ingest.py
├── main.py
├── requirements.txt
└── README.md
```

---

# System Architecture

```text
                    Medicare PDF
                         │
                         ▼
                  PyMuPDF Loader
                         │
                         ▼
                Dynamic Chunking
                         │
                         ▼
        BAAI/bge-base-en-v1.5 Embeddings
                         │
                         ▼
                      FAISS Index
                         │
                         ▼
                Semantic Retrieval
                         │
                         ▼
             Ollama (mistral:latest)
                         │
                         ▼
                    FastAPI API
```

---

# Installation

## Clone Repository

```bash
git clone <repository-url>
cd rag-medicare-assignment
```

## Create Virtual Environment

Windows

```bash
python -m venv venv

venv\Scripts\activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Build Vector Database

```bash
python ingest.py
```

---

# Start Ollama

```bash
ollama serve
```

Pull model (first time only)

```bash
ollama pull mistral:latest
```

---

# Run API

```bash
uvicorn main:app --reload
```

Swagger UI

```
http://127.0.0.1:8000/docs
```

---

# API

## POST /query

Request

```json
{
  "question":"What is Medicare?"
}
```

Response

```json
{
  "question": "What is Medicare?",
  "answer": "...",
  "source_page": 120,
  "confidence_score": 0.6442,
  "chunk_size": 650
}
```

---

# Design Decisions

### Why Dynamic Chunking?

Instead of using a fixed chunk size, the system automatically selects an appropriate chunk size based on the average page length of the document. This improves retrieval quality across documents of varying densities.

### Why BGE Embeddings?

BAAI/bge-base-en-v1.5 provides high-quality semantic embeddings and performs well for retrieval-based applications.

### Why FAISS?

FAISS enables efficient similarity search over dense vector embeddings and is suitable for local RAG systems.

### Why Ollama?

Ollama allows fully local inference without external API dependencies, improving privacy and reducing operational cost.

---

# Future Improvements

- Hybrid Search (BM25 + Dense Retrieval)
- Re-ranking
- Streaming Responses
- Multi-document Support
- Conversation Memory
- Metadata Filtering
- Authentication & Authorization
- Docker & Kubernetes Deployment

---

# Author

Koshlesh Wandhe

AI / ML Engineer