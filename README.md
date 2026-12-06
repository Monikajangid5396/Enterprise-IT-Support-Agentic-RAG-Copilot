# Enterprise IT Support Agentic RAG Copilot

An end-to-end **Forward Deployed Engineer (FDE)** Agentic RAG product for internal enterprise IT support built with **LangGraph, FastAPI, Groq, FastEmbed, Pinecone, Tavily, HTML/CSS/JS, and Streamlit**.

---

## 1. Project Overview

Internal IT teams maintain VPN guides, password policies, MFA rules, software rules, and service desk runbooks. Employees still open repetitive tickets because static search returns noisy results and standard chatbots hallucinate or miss current vendor outages.

This copilot:
1. Routes greetings/casual chat directly without unnecessary retrieval.
2. Searches trusted private company knowledge in Pinecone first.
3. Grades whether retrieved private evidence is sufficient (`good` vs `weak`).
4. Falls back to Tavily public web search only when private evidence is insufficient.
5. Rewrites weak queries and retries (bounded by `MAX_RETRIES`) to avoid infinite loops.
6. Returns grounded answers with citations and step-by-step LangGraph decision traces.
7. Lets admins upload new company documents (`.pdf`, `.txt`, `.md`, `.docx`) via an authenticated endpoint.

---

## 2. Architecture

```text
Employee / User
   ├── Built-in Web UI (FastAPI Jinja2 HTML/CSS/JS at GET /)
   └── Streamlit UI (streamlit_app.py → BACKEND_URL)
          │
          ▼  POST /api/chat | POST /api/ingest
┌───────────────────────────────┐
│        FastAPI Backend        │  app/main.py + app/api/routes.py
└──────────────┬────────────────┘
               │
               ▼
┌───────────────────────────────┐
│   LangGraph Agentic Workflow  │  app/rag/workflow.py
│  Route → KB → Grade → Web/    │
│  Rewrite → Grounded Answer    │
└──────┬───────────────┬────────┘
       │               │
       ▼               ▼
┌─────────────┐ ┌──────────────┐
│ Pinecone KB │ │ Tavily Search│
│ FastEmbed   │ │ Web Fallback │
│ (384-dim)   │ └──────┬───────┘
└──────┬──────┘        │
       └───────┬───────┘
               ▼
        ┌─────────────┐
        │  Groq LLM   │  openai/gpt-oss-20b
        └─────────────┘
```

---

## 3. Features

- **Agentic Routing & Self-Correction:** LangGraph state machine (`Route → Retrieve → Grade → Web Fallback → Rewrite & Retry → Generate`).
- **Low-Memory CPU Embeddings:** Uses `FastEmbedEmbeddings` (`BAAI/bge-small-en-v1.5`, 384 dimensions) with ONNX Runtime instead of PyTorch/Sentence-Transformers, dramatically lowering RAM usage for free-tier cloud containers.
- **Namespace-Safe Vector Storage:** Uses `company-it-kb-fastembed` in Pinecone so legacy namespaces (such as `company-it-kb`) remain untouched, and never deletes existing indexes on dimension mismatch.
- **Dual Frontend Support:** Includes both the built-in FastAPI Web UI (`/`) and an interactive Streamlit frontend (`streamlit_app.py`).
- **Authenticated Document Ingestion:** `POST /api/ingest` protected with constant-time `X-Admin-Key` verification, 10 MB upload cap, file-type validation, and empty-content checks.
- **SQLite Query Audit:** Logs questions, final source, and decision traces in `data/audit.db`.

---

## 4. Technology Stack

| Layer | Technology | Details |
|---|---|---|
| Agent Orchestration | LangGraph | Stateful routing, grading, query rewriting, retry guard |
| LLM | Groq (`langchain-groq`) | Default `openai/gpt-oss-20b` (optional `ChatOpenAI` fallback) |
| Embeddings | FastEmbed (`fastembed==0.9.1`) | `BAAI/bge-small-en-v1.5` (384-dim, ONNX CPU) |
| Vector Database | Pinecone (`pinecone==7.3.0`) | Cosine index (`384` dims), namespace `company-it-kb-fastembed` |
| External Search | Tavily (`langchain-tavily`) | Web fallback when private KB evidence is weak |
| Backend API | FastAPI + Uvicorn | REST endpoints, Swagger `/docs`, static HTML/CSS/JS UI |
| Standalone UI | Streamlit | `streamlit_app.py` (connects via `BACKEND_URL`) |
| Audit Storage | SQLite | Query & trace logging (`data/audit.db`) |
| Containerization | Docker (`python:3.11-slim`) | Pre-cached FastEmbed model, single-worker low-RAM config |

---

## 5. Project Structure

```text
Enterprise-IT-Support-Agentic-RAG-Copilot/
├── app/
│   ├── api/routes.py           # /api/health, /api/chat, /api/ingest
│   ├── core/config.py          # Pydantic settings from .env / environment
│   ├── core/logging.py         # Logging configuration
│   ├── rag/state.py            # LangGraph AgentState + structured outputs
│   ├── rag/vectorstore.py      # FastEmbed (384-dim) + Pinecone namespace handling
│   ├── rag/workflow.py         # LangGraph workflow & Groq LLM integration
│   ├── services/audit.py       # SQLite audit trail
│   ├── services/ingestion.py   # PDF, TXT, MD, DOCX loaders + chunking
│   └── main.py                 # FastAPI app, templates, static mount
├── data/sample_kb/             # Sample IT handbook and service desk runbook
├── static/                     # Built-in web UI CSS and JS
├── templates/index.html        # Built-in web UI template
├── tests/test_app_and_rag.py   # Automated offline & E2E RAG test suite
├── .env.example                # Environment variable placeholders
├── Dockerfile                  # Python 3.11 slim image for Render/Docker
├── render.yaml                 # Render Docker Blueprint (free plan)
├── ingest_sample_kb.py         # Ingest sample KB into Pinecone
├── requirements.txt            # Backend Python dependencies
├── requirements-frontend.txt   # Streamlit frontend dependencies
├── run.py                      # Local FastAPI dev runner (127.0.0.1:8080)
└── streamlit_app.py            # Standalone Streamlit frontend
```

---

## 6. Installation Instructions

### Backend Setup
```powershell
git clone https://github.com/Monikajangid5396/Enterprise-IT-Support-Agentic-RAG-Copilot.git
cd Enterprise-IT-Support-Agentic-RAG-Copilot

python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Frontend (Streamlit) Setup
Install in a separate environment or locally if running the Streamlit UI:
```powershell
pip install -r requirements-frontend.txt
```

---

## 7. Environment Variables

Copy `.env.example` to `.env` (never commit `.env`):

| Variable | Required | Default / Example | Purpose |
|---|---|---|---|
| `GROQ_API_KEY` | Yes | `gsk_...` | Groq LLM API key |
| `GROQ_MODEL` | No | `openai/gpt-oss-20b` | Groq chat model |
| `PINECONE_API_KEY` | Yes | `pcsk_...` | Pinecone API key |
| `PINECONE_INDEX_NAME` | No | `fde-it-support-rag` | Pinecone 384-dim index name |
| `PINECONE_NAMESPACE` | No | `company-it-kb` | Automatically resolves to `company-it-kb-fastembed` |
| `EMBEDDING_MODEL` | No | `BAAI/bge-small-en-v1.5` | FastEmbed 384-dim model |
| `TAVILY_API_KEY` | Yes | `tvly-...` | Tavily web search API key |
| `ADMIN_API_KEY` | Yes | `<strong-secret>` | Required for `POST /api/ingest` (`X-Admin-Key`) |
| `APP_ENV` | No | `development` | Set `production` on Render (enforces non-default `ADMIN_API_KEY`) |
| `OPENAI_API_KEY` | No | — | Optional fallback LLM if `GROQ_API_KEY` is unset |
| `BACKEND_URL` | Frontend only | `http://localhost:8081` | FastAPI backend URL for `streamlit_app.py` |

---

## 8. Local Backend Setup

1. Ingest the sample IT knowledge base into `company-it-kb-fastembed`:
   ```powershell
   python ingest_sample_kb.py
   ```
2. Start FastAPI (uses port `8080` by default in `run.py`, or specify another port such as `8082` if `8080` is busy):
   ```powershell
   uvicorn app.main:app --host 127.0.0.1 --port 8080
   ```
3. Open:
   - Built-in UI: `http://127.0.0.1:8080`
   - Swagger Docs: `http://127.0.0.1:8080/docs`
   - Health Check: `http://127.0.0.1:8080/api/health`

---

## 9. Local Frontend Setup (Streamlit)

Point `BACKEND_URL` to your running FastAPI server (`http://localhost:8081` for the Docker container, or `http://127.0.0.1:8080` / `8082` for local uvicorn):

```powershell
$env:BACKEND_URL="http://localhost:8081"
streamlit run streamlit_app.py
```

---

## 10. Docker Setup

Build the Python 3.11 image:
```powershell
docker build -t enterprise-it-copilot:test .
```

Run the container with `.env` (using host port `8081` if `8080` is already in use):
```powershell
docker run -d --name enterprise-it-copilot-test --env-file .env -p 8081:8080 enterprise-it-copilot:test
```

Verify:
- Health: `http://localhost:8081/api/health`
- Docs: `http://localhost:8081/docs`
- Built-in UI: `http://localhost:8081/`

---

## 11. API Documentation

- `GET /` — Serves the built-in HTML/CSS/JS web interface.
- `GET /api/health` — Returns service health (`{"status": "ok", "service": "..."}`).
- `POST /api/chat` — Runs the LangGraph Agentic RAG pipeline.
- `POST /api/ingest` — Protected by `X-Admin-Key`; accepts `.pdf`, `.txt`, `.md`, `.docx` (max 10 MB), chunks text, generates 384-dim FastEmbed vectors, and upserts to Pinecone namespace `company-it-kb-fastembed`.

---

## 12. Sample API Requests

### Health Check
```bash
curl http://localhost:8081/api/health
```

### Chat Query
```bash
curl -X POST http://localhost:8081/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I connect to the company VPN?"}'
```

### Document Ingestion (Admin Only)
```bash
curl -X POST http://localhost:8081/api/ingest \
  -H "X-Admin-Key: YOUR_ADMIN_API_KEY" \
  -F "file=@data/sample_kb/company_it_handbook.md"
```

---

## 13. Document Ingestion Workflow

1. Client sends multipart file + `X-Admin-Key` header to `POST /api/ingest`.
2. Backend verifies `ADMIN_API_KEY` (rejects default keys when `APP_ENV=production`), checks file extension (`.pdf`, `.txt`, `.md`, `.docx`), and enforces the 10 MB limit.
3. `load_file` extracts text and `chunk_documents` splits text into 900-char chunks (120 overlap).
4. `FastEmbedEmbeddings` (`BAAI/bge-small-en-v1.5`) encodes chunks into 384-dim vectors and upserts them into Pinecone namespace `company-it-kb-fastembed`.

---

## 14. End-to-End Testing Instructions

Run offline checks (imports, FastEmbed 384-dim embeddings, ingestion/chunking, zero PyTorch/HF imports):
```powershell
python tests/test_app_and_rag.py --offline
```

Run full end-to-end tests against a configured backend (e.g., `http://127.0.0.1:8082`):
```powershell
python tests/test_app_and_rag.py --e2e --base-url http://127.0.0.1:8082
```

---

## 15. Free Cloud Deployment Instructions

### Recommended Free-Tier Stack
- **FastAPI Backend:** **Render** (Free Web Service using `Docker` runtime via `render.yaml`)
- **Streamlit Frontend:** **Streamlit Community Cloud** (Free tier connected to `streamlit_app.py`)
- **Vector DB:** **Pinecone** (Free Starter Serverless)
- **LLM & Web Search:** **Groq** & **Tavily** (Free developer tiers)

> [!NOTE]
> Render's free instance provides **512 MB RAM** and spins down after 15 minutes of inactivity (causing ~30–60s cold starts), with ephemeral local disk (`data/audit.db` and `uploads/` reset on redeploy). FastEmbed uses ~269–301 MB peak RSS locally, leaving headroom under 512 MB, though very large PDFs or concurrent requests can still approach the limit.

### Step 1: Deploy Backend on Render
1. Push your verified changes to GitHub (`main` branch).
2. In Render Dashboard: **New + → Blueprint** (or **Web Service**) → connect this GitHub repo.
3. Render reads `render.yaml` (`runtime: docker`, `plan: free`, `healthCheckPath: /api/health`).
4. Fill in the secret environment variables (`GROQ_API_KEY`, `TAVILY_API_KEY`, `PINECONE_API_KEY`, `ADMIN_API_KEY`).
5. Once deployed, verify `https://<your-render-service>.onrender.com/api/health`.

### Step 2: Deploy Frontend on Streamlit Community Cloud
1. Go to https://share.streamlit.io/ → **New app**.
2. Select repository `Monikajangid5396/Enterprise-IT-Support-Agentic-RAG-Copilot`, branch `main`, main file `streamlit_app.py`.
3. Under **Advanced settings → Secrets** (or App settings), add:
   ```toml
   BACKEND_URL = "https://<your-render-service>.onrender.com"
   ```
   *(Note: Streamlit Community Cloud automatically installs `requirements.txt` if present; if you want a lightweight frontend-only install, deploy from a frontend branch or point dependencies to `requirements-frontend.txt`.)*
4. Deploy and test chat, agent trace, and admin document upload in the Streamlit UI.
