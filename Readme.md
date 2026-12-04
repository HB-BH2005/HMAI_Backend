# HMAI (Help Me AI) — Agent Service

**HMAI** is an enterprise conversational AI agent built with **LangGraph**, **LangChain**, and **FastAPI**. It features persistent multi-turn conversational memory, real-time PDF retrieval-augmented generation (RAG) with local embeddings, internet web search, Tavily deep research, and structured **NDJSON streaming telemetry** tailored for automated evaluation platforms (e.g. ToumAI QA Platform, Langfuse).

---

## Key Features

1. **Robust Multi-Key Failover & Model Fallback**:
   - Automatic rotation across multiple Groq API keys (`GROQ_API_KEY`, `GROQ_API_KEY_2`, `GROQ_API_KEYS`) using LangChain's `.with_fallbacks(...)`.
   - Seamless failover across backup models (`openai/gpt-oss-120b` → `qwen/qwen3.8-27b` → `openai/gpt-oss-20b` → `qwen/qwen3.6-27b`).
   - Zero downtime or 429 token-quota failures during heavy evaluations.

2. **Instant Ingestion & ChromaDB Vector Search**:
   - Immediate chunking and embedding upon PDF upload.
   - Vector storage using HuggingFace `sentence-transformers/all-MiniLM-L6-v2`.
   - Chunk-level metadata (filename, page number, chunk ID, full text) streamed to the QA platform for granular RAG metrics.

3. **Hybrid Tool & Document Summarization**:
   - **Google Gemini Flash Integration**: Uses Gemini Flash for large full-document PDF summarization (1M token context window) bypassing token-per-minute constraints.
   - **Tavily Deep Search**: Multi-query deep research engine.
   - **DuckDuckGo Realtime Search**: Live web queries without rate limits.

4. **NDJSON Streaming Protocol Contract**:
   - Emits structured streaming events: `start`, `token`, `tool_start`, `tool_end`, `rag_context`, `model_end`, `run_end`, `error`.
   - Authoritative runtime payload with TTFT, E2E Latency, input/output tokens, tools used, and RAG contexts.

---

## Project Structure

```text
hmai/
├── app/
│   ├── api.py                   # FastAPI app, NDJSON streaming & document ingestion routes
│   ├── agent.py                 # LangGraph ReAct agent, prompt middleware & tool definitions
│   ├── config.py                # Multi-key management & directory paths
│   │
│   ├── memory/                  # Persistence layer
│   │   ├── checkpointer.py      # AsyncSqliteSaver for multi-turn sessions
│   │   ├── conversations.py     # SQLite conversation CRUD
│   │   └── documents.py         # Document registry and storage manager
│   │
│   ├── models/                  # LLM Models & Failover Chains
│   │   └── llm.py               # ChatGroq primary model with dynamic fallback runnables
│   │
│   ├── rag/                     # RAG Engine
│   │   ├── embeddings.py        # HuggingFace local embeddings
│   │   ├── ingest.py            # PDF text extraction, chunking & immediate Chroma indexing
│   │   ├── loader.py            # PyPDF loader
│   │   └── vectorstore.py       # Chroma vectorstore collection manager
│   │
│   └── tools/                   # Agent Tools
│       ├── rag.py               # Semantic document retrieval (retrieve_document)
│       ├── document_reader.py   # Document summarizer (summarize_document with Gemini Flash)
│       ├── documents.py         # Document listing (list_conversation_documents)
│       ├── web_search.py        # DuckDuckGo live search
│       └── deep_search.py       # Tavily comprehensive deep research
│
├── requirements.txt             # Python dependencies
├── .env                         # API keys & configuration
└── Readme.md                    # Project documentation
```

---

## Setup & Configuration

### 1. Clone the repository



```powershell
git clone <your-repository-url>
cd hmai
```

The app creates its SQLite tables and `app/documents/` folder when it starts. Chroma uses `app/chroma_db/` as its persistence directory and creates a new local store if that directory is missing. A new store is empty, so upload your PDFs again to build its index.

### 2. Virtual Environment & Dependencies
```powershell
# Windows
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure `.env`
```env
# Primary & Secondary Groq API Keys (for auto-failover)
GROQ_API_KEY=gsk_primary_key_here
GROQ_API_KEY_2=gsk_secondary_key_here
MODEL_NAME=openai/gpt-oss-120b

# Google Gemini API Key (for large PDF document summaries)
GEMINI_API_KEY=your_gemini_api_key_here

# Tavily API Key (optional, for deep research)
TAVILY_API_KEY=your_tavily_api_key_here
```

---

## Running the Agent

```powershell
uvicorn app.api:app --host 127.0.0.1 --port 8001 --reload
```

- **Base URL**: `http://127.0.0.1:8001`
- **Swagger Documentation**: `http://127.0.0.1:8001/docs`

---

## Testing

```powershell
pytest tests/ -v
```
