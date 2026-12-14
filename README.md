# SmartDocs Agent 2.0 – Agentic AI Company Knowledge Assistant

SmartDocs Agent 2.0 is an **Agentic AI Company Knowledge Assistant** built with **LangGraph**, **LangChain**, **FAISS**, **Sentence Transformers**, **Groq Llama 3.1**, and **Streamlit**.

Employees can upload internal company documents (PDF, TXT, DOCX), ask natural-language questions, request summaries, extract key topics, and ask follow-up questions using conversation memory—while receiving source-grounded answers and safe fallbacks when information is not in the documents.

---

## 1. Key Features (Implemented)

- **Multi-Format Document Ingestion**: Upload and index PDF, TXT, and DOCX files (`PyPDFLoader`, `TextLoader`, `Docx2txtLoader`) with automatic temporary file cleanup and input validation.
- **LangGraph Agentic Workflow**: Multi-node stateful graph with question classification, FAISS retrieval, tool execution, answer generation, answer validation, and conditional routing/retry.
- **Agent Tools (LangChain `@tool`)**:
  - `document_search`: Searches uploaded documents and returns relevant passages with source metadata.
  - `document_summarization`: Generates concise, grounded bullet-point summaries.
  - `keyword_extraction`: Extracts key topics, policies, terms, and named entities.
- **Conversation Memory**: Uses LangGraph `MemorySaver` keyed by `thread_id` so follow-up questions resolve prior context, with a **New Conversation** button to isolate unrelated chats.
- **Answer Validation & Safe Fallback**: Verifies that generated answers are grounded in retrieved chunks; retries retrieval with a wider `k` if needed, or returns a safe fallback when documents lack the answer.
- **Evaluation Module**: 24-question benchmark (`evaluation/dataset.json`) across 3 sample company documents measuring retrieval relevance, answer correctness, unsupported-question refusal, and response latency.
- **Production Readiness**: Centralized logging, safe API key loading (`.env` or Streamlit Secrets), secret masking, and clean modular separation.

---

## 2. Architecture & LangGraph Workflow

1. **Question Classification (`classify_question`)**: Uses recent conversation history to rewrite follow-up questions into standalone queries and classifies intent (`general_qa`, `document_search`, `summarization`, or `keyword_extraction`).
2. **Document Retrieval (`retrieve_documents`)**: Queries the FAISS vector store using `all-MiniLM-L6-v2` embeddings and returns top-`k` chunks with source metadata.
3. **Conditional Tool Routing (`route_after_retrieval`)**: Routes to `document_search_tool`, `summarization_tool`, `keyword_extraction_tool`, directly to `generate_answer` (for `general_qa`), or `fallback_response` if no chunks were found.
4. **Answer Generation (`generate_answer`)**: Calls Groq (`llama-3.1-8b-instant`) with retrieved chunks, tool output, and chat history.
5. **Answer Validation (`validate_answer`) & Retry (`route_after_validation`)**: Checks whether the answer is supported by the retrieved context. If insufficient on the first try, it retries retrieval with expanded `k`; otherwise it routes to `fallback_response` or `END`.

```mermaid
flowchart TD
    A["classify_question"] --> B["retrieve_documents"]
    B -->|summarization| C["summarization_tool"]
    B -->|keyword_extraction| D["keyword_extraction_tool"]
    B -->|document_search| E["document_search_tool"]
    B -->|general_qa| F["generate_answer"]
    B -->|no docs found| H["fallback_response"]
    C --> F
    D --> F
    E --> F
    F --> G["validate_answer"]
    G -->|supported| I(["END"])
    G -->|retry| B
    G -->|insufficient| H
    H --> I
```

### How Conversation Memory Works

Conversation state (`messages`) is managed by LangGraph's `add_messages` reducer and persisted per session using `MemorySaver` (`thread_id` in `config["configurable"]["thread_id"]`).
- Follow-up questions (e.g., *"Can they carry those forward?"*) are rewritten into standalone queries using recent messages before FAISS retrieval.
- Clicking **🔄 New Conversation** in the sidebar generates a new `thread_id` and clears the UI chat history so unrelated conversations never mix.
- **Restart behavior**: Because `MemorySaver` is in-memory, conversation checkpoints are cleared when the Streamlit server restarts (and can be swapped for a disk-backed checkpointer such as `SqliteSaver` if cross-restart persistence is needed).

---

## 3. Tech Stack

- **Frontend:** Streamlit
- **Orchestration:** LangGraph (`StateGraph`, `MemorySaver`, conditional edges)
- **LLM & Tools:** Groq (`llama-3.1-8b-instant` via `langchain-groq`), LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-text-splitters`)
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Store:** FAISS (`faiss-cpu`)
- **Document Loaders:** `pypdf`, `docx2txt`, `TextLoader`
- **Testing:** `pytest`

---

## 4. Project Structure

```text
Smartdocs-agent/
├── app.py                          # Streamlit UI & session orchestration
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── .gitignore
├── README.md
├── agent/
│   ├── graph.py                    # StateGraph definition & MemorySaver
│   ├── state.py                    # AgentState TypedDict
│   ├── nodes.py                    # Classification, retrieval, tools, generation, validation
│   └── routing.py                  # Conditional edge routing functions
├── tools/
│   ├── document_search.py          # LangChain @tool for FAISS search
│   ├── summarization.py            # LangChain @tool for document summarization
│   └── keyword_extraction.py       # LangChain @tool for keyword/entity extraction
├── services/
│   ├── document_loader.py          # PDF/TXT/DOCX loading, temp cleanup, chunking
│   ├── embeddings.py               # SentenceTransformer embeddings
│   └── vector_store.py             # FAISS creation & retrieval
├── evaluation/
│   ├── dataset.json                # 24-question evaluation benchmark
│   ├── evaluator.py                # Evaluation runner & report generator
│   ├── README.md                   # Evaluation guide
│   └── sample_docs/                # Sample HR, IT Security, and Onboarding docs
├── utils/
│   ├── logging_config.py           # Centralized Python logging
│   └── helpers.py                  # Input validation, safe API key & error handling
└── tests/
    └── test_smartdocs.py           # Unit & integration tests
```

---

## 5. Setup & Installation

### Prerequisites
- Python 3.10+
- A Groq API key from [console.groq.com](https://console.groq.com/)

### Local Setup

```bash
git clone https://github.com/YashaswiniKurabet/Smartdocs-agent.git
cd Smartdocs-agent

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### Environment Variable Setup

Copy `.env.example` to `.env` and add your Groq API key:

```bash
cp .env.example .env
```

Edit `.env`:
```env
GROQ_API_KEY=your_actual_groq_api_key
GROQ_MODEL=llama-3.1-8b-instant
LOG_LEVEL=INFO
```

---

## 6. Running the Application, Tests & Evaluation

### Run Streamlit App
```bash
streamlit run app.py
```

### Run Unit & Integration Tests
```bash
pytest -v
```

### Run Evaluation Module
```bash
# Full evaluation (requires GROQ_API_KEY)
python -m evaluation.evaluator --mode full

# Offline retrieval-only evaluation (no API key required)
python -m evaluation.evaluator --mode retrieval
```

---

## 7. Sample Questions to Try

- **Factual Q&A:** *"How many paid annual leave days do full-time employees receive?"*
- **Follow-up (Memory):** *"Can they carry those forward?"*
- **Summarization Tool:** *"Summarize the company HR and leave policy."*
- **Keyword Extraction Tool:** *"Extract key security topics and terms from the IT security SOP."*
- **Document Search Tool:** *"Search the security SOP for rules about VPN and USB drives."*
- **Unsupported Question (Safe Fallback):** *"What is the CEO's annual salary?"*

---

## 8. Deployment (Streamlit Community Cloud)

1. Push your branch/repository to GitHub.
2. Create a new app on [share.streamlit.io](https://share.streamlit.io/) pointing to `app.py`.
3. Add `GROQ_API_KEY` in **App Settings → Secrets**:
   ```toml
   GROQ_API_KEY = "your_actual_groq_api_key"
   ```

---

## 9. Current Limitations & Future Improvements

### Current Limitations
- Conversation memory (`MemorySaver`) and the FAISS index are stored in-memory and reset when the application restarts.
- Evaluation's full LLM-based answer correctness and unsupported-response checks require an active `GROQ_API_KEY`.

### Planned Future Improvements
- Persistent vector store (saved FAISS index or Chroma/Qdrant) and SQLite/Postgres LangGraph checkpointer (`SqliteSaver`).
- Hybrid BM25 + semantic retrieval and reranking for large multi-document corpora.
- Optional FastAPI backend for multi-client API access.

---

## 10. License

This project is licensed under the [MIT License](LICENSE).
