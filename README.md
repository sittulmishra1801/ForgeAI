# ⚡ ForgeAI — OceanAI GenAI Agent Factory

> **OceanAI – Jr. GenAI Engineer Campus Recruitment Assignment**  
> *"The Agent That Builds Agents"*

ForgeAI is a local assignment implementation of an AI Agent Factory. It synthesises, evaluates, and optimises RAG agents from a brief and uploaded documents. The mocked test suite passes; a live Gemini run still requires an API key and has not been validated in this workspace. This project is not yet hardened for public production deployment.

---

## 🌟 What ForgeAI Does

| Stage | What Happens |
|-------|-------------|
| **Intake** | Analyses the brief, inspects documents, asks ≤ 5 clarifying questions |
| **Groundability Guard** | Verifies documents contain sufficient evidence for the agent's scope |
| **Agent Generator** | Creates a full declarative agent (system prompt, retrieval config, tools) |
| **Eval Generator** | Auto-generates ≥ 20 grounded test cases across 5 categories |
| **Judge** | Scores each case on groundedness, factual correctness, refusal, and hallucination |
| **Critic + Optimiser** | Applies targeted fixes for up to 3 iterations, logged honestly |
| **Final Report** | Transparent scorecard with before/after metrics and remaining failures |
| **Runnable Agent** | Fully functional chat interface grounded in uploaded documents |

---

## 🏗️ Architecture

```
AgentForge/
├── app/
│   ├── main.py                  # FastAPI app factory
│   ├── config.py                # Pydantic-settings configuration
│   ├── models.py                # All Pydantic domain schemas
│   ├── logging_config.py        # Structured logging
│   ├── api/
│   │   └── routes.py            # All FastAPI endpoints
│   ├── intake/
│   │   └── interviewer.py       # Req. 1 — Intake Interviewer
│   ├── grounding/
│   │   └── guard.py             # Req. 2 — Groundability Guard
│   ├── agent_generator/
│   │   └── generator.py         # Req. 3 — Agent Generator + Prompt Tournament
│   ├── document_processing/
│   │   ├── loader.py            # PDF / CSV / TXT extraction + security validation
│   │   └── chunker.py           # Sentence-aware chunking
│   ├── retrieval/
│   │   ├── embeddings.py        # Sentence-Transformers + hash fallback
│   │   └── vector_store.py      # FAISS vector store (build / save / load / search)
│   ├── tool_registry/
│   │   ├── registry.py          # Tool attachment logic
│   │   └── tools.py             # csv_lookup, calculator, current_date, public_http_api
│   ├── evaluation/
│   │   └── generator.py         # Req. 4 — Evaluation Dataset Generator
│   ├── judge/
│   │   └── evaluator.py         # Req. 5 — Hybrid Judge (deterministic + LLM)
│   ├── optimizer/
│   │   └── loop.py              # Req. 6 — Critic & Optimiser Loop (max 3 iterations)
│   ├── reporting/
│   │   └── reporter.py          # Req. 7 — Final Report + Markdown export
│   ├── chat_runner/
│   │   └── runner.py            # Req. 8 — Grounded Chat Runner
│   ├── llm/
│   │   └── client.py            # Gemini API client (structured + text generation)
│   ├── storage/
│   │   └── db.py                # SQLite project, version, and artifact storage
│   └── services/
│       └── factory_service.py   # High-level orchestrator for all pipeline stages
│
├── frontend/
│   ├── app.py                   # Premium Streamlit UI (dark OceanAI theme)
│   └── api_client.py            # Thin HTTP client wrapper for the FastAPI backend
│
├── tests/
│   ├── conftest.py              # Shared fixtures + deterministic MockLLMClient
│   ├── test_documents_and_retrieval.py
│   ├── test_factory_pipeline.py
│   ├── test_advanced_features.py
│   └── test_api_endpoints.py
│
├── demo_runs/
│   ├── prepare_demo_docs.py     # Generates realistic demo corpora
│   └── run_demos.py             # Runs both mandatory demonstrations
│
├── data/                        # Runtime data (auto-created)
│   ├── uploads/
│   └── processed/
│
├── cli.py                       # CLI chat runner (list / chat)
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Mandatory Requirement Coverage

| # | Requirement | Module | Status |
|---|-------------|--------|--------|
| 1 | Intake Interviewer (≤ 5 questions) | `app/intake/interviewer.py` | ✅ |
| 2 | Groundability Guard | `app/grounding/guard.py` | ✅ |
| 3 | Agent Generator (prompt + retrieval + tools) | `app/agent_generator/generator.py` | ✅ |
| 4 | Evaluation Generator (≥ 20 cases, 5 categories) | `app/evaluation/generator.py` | ✅ |
| 5 | Hybrid Judge (deterministic + LLM) | `app/judge/evaluator.py` | ✅ |
| 6 | Critic & Optimiser Loop (max 3 iterations) | `app/optimizer/loop.py` | ✅ |
| 7 | Honest Reporting | `app/reporting/reporter.py` | ✅ |
| 8 | Runnable Agent (chat + retrieval + tool use) | `app/chat_runner/runner.py` | ✅ |
| 9 | Two demo workflows | `demo_runs/` | Offline mock runs generated; live Gemini runs pending |

## 🚀 Advanced Features Implemented

| Feature | Description | Status |
|---------|-------------|--------|
| **Feature 1** | Prompt Tournament — 2-3 candidates evaluated on stratified slice | ✅ |
| **Feature 2** | Budget & Latency Enforcement — token/cost/time limits, configurable | ✅ |
| **Feature 3** | Human Checkpoint — optional requirements approval before build | ✅ |
| **Feature 4** | Factory vs. Human Baseline Comparison | ✅ |
| **Feature 5** | Regression Testing — detects document changes, re-runs eval | ✅ |
| **Feature 6** | Streamlit UI + deployment guidance | Implemented locally; not deployed or production hardened |

---

## ⚙️ Setup Instructions

### Prerequisites

- Python 3.11 or 3.12 (Python 3.13 works but FAISS requires Visual C++ on Windows)
- A Google Gemini API key — get one free at [Google AI Studio](https://aistudio.google.com/)

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AgentForge.git
cd AgentForge
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Windows FAISS note:** If `faiss-cpu` fails to import with a DLL error, install the Microsoft Visual C++ Redistributable from [here](https://aka.ms/vs/17/release/vc_redist.x64.exe) and restart.

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and select a provider. For Gemini, configure:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

To use OpenRouter instead, set `LLM_PROVIDER=openrouter`, configure `OPENROUTER_API_KEY`, and set `OPENROUTER_MODEL` to a model ID available to your account. Choose the model from OpenRouter's model catalog; ForgeAI does not silently substitute models. Keep API keys only in the ignored local `.env` file or your deployment's secret manager.

All other settings have sensible defaults. Configurable Gemini models:

```env
GEMINI_FACTORY_MODEL=gemini-3.7-flash      # Used for intake, grounding, agent gen, eval gen, optimiser
GEMINI_AGENT_MODEL=gemini-3.7-flash        # Used for chat runner inference
GEMINI_JUDGE_MODEL=gemini-3.7-flash        # Used for LLM-based judge scoring
```

LLM requests retry only transient provider or network failures, using capped exponential backoff and any available `Retry-After` value. `LLM_MAX_RETRIES` is the maximum number of attempts (including the first attempt), and `LLM_TIMEOUT_SECONDS` sets the per-request timeout. For Gemini, select a supported model with the `GEMINI_*_MODEL` variables; for OpenRouter, set `OPENROUTER_MODEL`. Restart the backend after changing provider or model settings.

---

## ▶️ Running the Application

### Start the FastAPI backend

```bash
# From the AgentForge directory, with .venv activated
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

The backend starts at `http://127.0.0.1:8000`  
Interactive API docs: `http://127.0.0.1:8000/docs`

### Start the Streamlit frontend

In a **second terminal** (same directory, same venv):

```bash
streamlit run frontend/app.py
```

The UI opens at `http://localhost:8501`

---

## 🎮 Running the Two Mandatory Demonstrations

### Prerequisites

Ensure the backend is **not** required for demo runs — they call `FactoryService` directly.

### Live demo (requires credentials and a model for the selected provider)

```bash
# Run both demos end-to-end using live Gemini API
python -m demo_runs.run_demos
```

### Offline mock demo (no API key needed)

```bash
# Runs the factory flow with a deterministic test double. Scores are for plumbing checks only,
# not evidence of live Gemini quality or valid assignment performance.
python -m demo_runs.run_demos --dry-run-mock
```

Demo corpora are generated locally from synthetic sample content. Offline mock artifacts are saved to the paths below. The test double has HR-oriented canned fixtures, so the spare-parts mock results only verify that the pipeline executes; they are not a procurement evaluation.
- `demo_runs/demo_1_hr_policy/artifacts/` — HR Policy Assistant
- `demo_runs/demo_2_spare_parts/artifacts/` — Spare Parts Procurement Assistant

Each artifact directory contains (mock runs must not be presented as live model evaluations):
- `final_report.json` — Complete evaluation report
- `final_report.md` — Human-readable Markdown report
- `agent_definition.json` — Generated agent configuration
- `eval_dataset.json` — Auto-generated evaluation cases
- `scorecards.json` — Per-iteration scoring
- `iteration_logs.json` — Optimisation log
- `run_metadata.json` — live Gemini vs. offline mock provenance and score interpretation

---

## 🧪 Running Automated Tests

> **Note:** Tests run fully offline using the deterministic `MockLLMClient` — no API key required.

```bash
# Run the full test suite
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ -v --tb=short --cov=app --cov-report=term-missing
```

Latest local result: **15 passed** using the mocked client. No paid Gemini calls are made by these tests. Test categories:

| File | What It Tests |
|------|--------------|
| `test_documents_and_retrieval.py` | PDF extraction, CSV, chunking, FAISS retrieval, tools |
| `test_factory_pipeline.py` | End-to-end factory workflow, intake, groundability, eval gen, judge, optimizer |
| `test_advanced_features.py` | Iteration cap, human checkpoint, baseline comparison, regression, budget enforcement |
| `test_api_endpoints.py` | FastAPI endpoints via TestClient, full lifecycle |

---

## 💬 CLI Chat Runner

After generating an agent through the UI or demo runs, you can chat via CLI:

```bash
# List all stored agents
python cli.py list

# Chat with a specific agent
python cli.py chat <project_id>
```

---

## 🌐 Deployment

### Local (default)

Follow the setup instructions above. Both processes run locally.

### Docker (starter example only)

This example has no authentication, HTTPS, persistent volume, health check, or multi-user isolation. Do not expose it publicly without adding those controls.

```dockerfile
# Backend
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Streamlit Community Cloud

1. Push to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Connect the repo, set `frontend/app.py` as the main file.
4. Add the selected provider key (`GEMINI_API_KEY` or `OPENROUTER_API_KEY`) and `BACKEND_URL` as secrets.
5. Deploy the FastAPI backend separately (e.g., Render, Railway, Fly.io).

### Render (FastAPI backend)

1. Create a new **Web Service** on [render.com](https://render.com).
2. Set build command: `pip install -r requirements.txt`
3. Set start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. Add the selected provider and credentials, such as `LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY`, and `OPENROUTER_MODEL`.

---

## 🔑 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/api/health` | Health check + model config |
| `GET`  | `/api/stats` | Aggregate statistics |
| `GET`  | `/api/projects` | List all projects |
| `POST` | `/api/projects` | Create project |
| `GET`  | `/api/projects/{id}` | Get project detail |
| `DELETE` | `/api/projects/{id}` | Delete project |
| `GET`  | `/api/projects/{id}/versions` | Version history |
| `POST` | `/api/projects/{id}/documents` | Upload documents |
| `DELETE` | `/api/projects/{id}/documents/{filename}` | Remove document |
| `POST` | `/api/projects/{id}/intake` | Run intake analysis |
| `POST` | `/api/projects/{id}/clarifications` | Submit clarification answers |
| `PUT`  | `/api/projects/{id}/requirements` | Approve/update requirements |
| `POST` | `/api/projects/{id}/build` | Run full build + eval + optimise pipeline |
| `POST` | `/api/projects/{id}/baseline-compare` | Compare vs manual baseline |
| `POST` | `/api/projects/{id}/regression-test` | Run regression test |
| `POST` | `/api/projects/{id}/chat` | Chat with agent |
| `DELETE` | `/api/projects/{id}/chat` | Clear chat history |
| `GET`  | `/api/projects/{id}/export/markdown` | Export final report as Markdown |

Full interactive docs: `http://127.0.0.1:8000/docs`

---

## 🛡️ Security Controls

| Control | Implementation |
|---------|---------------|
| No hardcoded API keys | Environment variables only via `pydantic-settings` |
| File type validation | Whitelist of `.pdf .txt .csv .md .json` only |
| File size limits | Configurable `MAX_UPLOAD_FILE_MB` (default 15 MB) |
| Path traversal prevention | `sanitize_filename()` in `document_processing/loader.py` |
| Uploaded files not executed | Documents are read as text/bytes only |
| API rate limit handling | Tenacity retry with exponential backoff in `llm/client.py` |
| Budget enforcement | Token and cost limits halt the optimiser early |
| Structured output validation | Pydantic models validate all LLM-generated JSON |
| Safe tool execution | Calculator evaluates a restricted AST (no `eval`); HTTP tool accepts relative paths under its configured base URL |

---

## 🏆 Demo Descriptions

### Demo 1 — HR Policy Assistant

**Brief:** Internal HR assistant for OceanAI employees answering questions about leave policies, benefits, hybrid work rules, L&D stipends, and expense rules from uploaded PDFs.

**Documents:** `oceanai_leave_policy_2026.pdf`, `oceanai_benefits_and_conduct.pdf`

**Demonstrates:** Multi-document retrieval, parental leave cross-document synthesis, out-of-scope refusal (salary bands), Factory vs. Human Baseline Comparison (Feature 4).

### Demo 2 — Spare Parts Procurement Assistant

**Brief:** Procurement assistant for plant engineers answering questions about spare part SKUs, pricing, stock, supplier terms, MOQs, and approval thresholds.

**Documents:** `spare_parts_catalog.csv`, `supplier_terms_and_slas.pdf`

**Demonstrates:** CSV lookup tool, calculator tool, cross-document retrieval (CSV + PDF), structured procurement data handling, out-of-scope refusal (competitor pricing).

---

## ⚠️ Known Limitations

| Limitation | Notes |
|-----------|-------|
| FAISS DLL on Windows | Requires Visual C++ Redistributable; install from Microsoft |
| Sentence-Transformers first run | Downloads ~90 MB model on first use; subsequent runs use cache |
| Live Gemini eval time | Full pipeline takes 3–8 minutes depending on document count and model latency |
| Live provider evaluation | Live model behavior and scores are unverified until the selected provider is configured and the live demos are run. |
| Demo source material | Demo corpora are synthetic examples generated by `demo_runs/prepare_demo_docs.py`, not actual OceanAI policies or supplier records. |
| Public deployment security | No authentication, rate limiting, TLS termination, or multi-user access controls are configured. Keep the service local until these are added. |
| Streamlit state | Page state resets on browser refresh; project data is persisted in `data/forgeai.db` |
| Plotly in Streamlit | Some advanced animations unavailable; standard charts work correctly |

---

## 📄 License

No license file is included yet.

---

*Built for the OceanAI Jr. GenAI Engineer Campus Recruitment Assignment.*  
*Stack: Python · FastAPI · Streamlit · Google Gemini API · FAISS · Sentence-Transformers · Pydantic*
