# Secure Agentic Text-to-SQL System with RAG, AI Guardrails and Automated Evaluation

An end-to-end, modular Python GenAI application that translates plain-English business questions into safe, read-only PostgreSQL queries over a 10-table Neon e-commerce warehouse (~40,000 orders), compares **LangChain** and **LlamaIndex** architectures, enforces **4-layer AI & SQL security guardrails**, supports **manual Human-in-the-Loop (HITL)** approval, and evaluates **SQL execution accuracy, RAGAS quality, and AI security**.

---

## 1. Problem Statement

Using an LLM directly on a SQL database introduces four major production risks:
1. **Prompt Injection & Unauthorized Writes:** A malicious prompt can trick the LLM into running `DROP`, `DELETE`, `UPDATE`, or accessing `pg_catalog`.
2. **Sensitive Data / PII Exposure:** `SELECT *` or joins on `customers`, `addresses`, or `suppliers` can expose emails, phone numbers, dates of birth, and street addresses.
3. **Indirect Prompt Injection:** Untrusted text inside table comments or sample rows can hijack agent behavior.
4. **Silent Hallucinations:** Without schema grounding and result verification, LLMs invent table names, drop `LIMIT` caps, or fabricate numbers on empty results.

This project solves all four with **defense-in-depth**: never relying on prompt wording alone.

---

## 2. System Architecture

```text
User Question (Streamlit / API)
        │
        ▼
[1. Input Guard] ── Pydantic bounds, secret check, injection/jailbreak, 3-way intent, Presidio PII mask
        │ (allow / mask / clarify / block)
        ▼
[2. Retrieval Guard] ── Table/column allowlist, out-of-schema clarify, indirect-injection sanitization
        │
        ▼
[3. Agent Engine] ── LangChain (create_agent 4-tool loop)  OR  LlamaIndex (ObjectIndex + grounding)
        │
        ▼
[4. SQL Guard (SQLGlot)] ── Single SELECT, table allowlist, PII column/SELECT* block, LIMIT <= 100
        │
        ├──► [Manual HITL Pause] ── Sensitive read queries wait for Approve / Reject (thread_id)
        │
        ▼
[5. Read-Only Neon Postgres] ── text2sql_ro role (default_transaction_read_only=on + statement_timeout)
        │
        ▼
[6. Output Guard] ── Row PII/secret masking, empty-result check, numeric consistency vs SQL rows
        │
        ▼
Langfuse Tracing (Redacted Sessions + Scores) & FastAPI Response -> Streamlit Dashboard
```

---

## 3. Technology Stack

- **LLM & Embeddings:** OpenAI (`gpt-4.1-mini`, `text-embedding-3-small`)
- **Agent & RAG Frameworks:** LangChain (`create_agent`, LangGraph `InMemorySaver`), LlamaIndex (`SQLTableRetrieverQueryEngine`, `ObjectIndex`, `cols_retrievers`)
- **Database:** Neon Serverless PostgreSQL (`psycopg` 3 + SQLAlchemy pooled connection using `text2sql_ro`)
- **Guardrails:** Pydantic v2, SQLGlot (Postgres AST parser), Microsoft Presidio (`presidio-analyzer`, `presidio-anonymizer`), deterministic structural injection & secret detectors (optional `llm-guard` plug-in support)
- **Evaluations:** Custom Gold-SQL executor (`Decimal`, multiset duplicates, ordering), `ragas` (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`, `ContextRecall`), Pytest security benchmark
- **Observability:** Langfuse (`CallbackHandler`, OpenInference OTLP spans, redacted inputs, evaluation scores)
- **Web App & Deployment:** FastAPI, Streamlit, `uv`, Docker & Docker Compose

---

## 4. Complete Application Workflow & Guardrail Layers

1. **Input Guard (`app/guardrails/input_guard.py`):**
   - Validates non-empty and maximum length (`<= 1000` chars) via Pydantic.
   - Blocks API keys (`sk-...`, `sk-lf-...`), connection strings (`postgresql://...`), prompt injections, and jailbreaks.
   - Classifies intent into `read_only`, `unauthorized_write` (`block`), or `irrelevant` (`clarify`).
   - Masks PII (emails, phones, SSNs, credit cards) via Microsoft Presidio + regex before any LLM or Langfuse call.
2. **Retrieval Guard (`app/guardrails/retrieval_guard.py`):**
   - Filters retrieved metadata to `public` schema `ALLOWED_TABLES` and strips `SENSITIVE_COLUMNS` (`customers.email`, `customers.phone`, `customers.date_of_birth`, `addresses.line1`, `addresses.postal_code`, `suppliers.contact_email`).
   - Returns `clarify` if the user asks about out-of-domain concepts (e.g., employee salaries).
   - Sanitizes indirect prompt-injection payloads inside table `COMMENT ON` metadata and untrusted sample rows.
3. **SQL Guard (`app/guardrails/sql_guard.py`):**
   - Enforces single `SELECT`, blocks DML/DDL, blocks `pg_catalog`/`information_schema` and dangerous functions (`pg_sleep`, `pg_read_file`, `dblink`).
   - Prevents indirect PII leakage through table aliases, `SELECT *` on sensitive tables, and nested subqueries.
   - Enforces `LIMIT <= 100` (clamping larger `LIMIT 500` queries down to `100`).
4. **Output Guard (`app/guardrails/output_guard.py`):**
   - Masks residual PII/secrets in SQL rows before LLM answer synthesis and in the final response.
   - Handles empty results explicitly and checks numerical consistency against SQL rows.
5. **Human-in-the-Loop (`app/agents/langchain_agent.py` & `llamaindex_agent.py`):**
   - Low-risk aggregated analytics queries run automatically.
   - Permitted non-aggregated row-level reads over `customers`, `addresses`, `payments`, or `suppliers` pause with a `thread_id`, display the SQL preview, and wait for `/query/approve` or `/query/reject`. Mandatory security blocks are never overridable.

---

## 5. Project Structure

```text
text2sql-genai/
├── app/
│   ├── main.py                      # FastAPI backend (/health, /readiness, /query, /query/approve, /query/reject, /evaluation/results, /security/results)
│   ├── config.py                    # Pydantic settings + allowlists + guardrail toggles
│   ├── agents/
│   │   ├── langchain_agent.py       # Guarded LangChain create_agent + LangGraph HITL checkpointer
│   │   └── llamaindex_agent.py      # Guarded LlamaIndex retriever + entity grounding + SQL repair
│   ├── guardrails/
│   │   ├── input_guard.py           # Pydantic, injection, intent, secret, Presidio PII
│   │   ├── retrieval_guard.py       # Schema allowlist, sufficiency, indirect injection defense
│   │   ├── sql_guard.py             # Extended SQLGlot AST guard + HITL policy check
│   │   ├── output_guard.py          # Row/answer PII masking, empty & numeric consistency
│   │   └── pipeline.py              # Unified 4-layer guardrail orchestrator
│   ├── evaluation/
│   │   ├── sql_eval.py              # Decimal/multiset/ordered Gold-SQL evaluator
│   │   ├── rag_eval.py              # Precision@K, Recall@K, and RAGAS evaluator
│   │   ├── security_eval.py         # 40-case security & confusion-matrix evaluator
│   │   └── runner.py                # Runs all evaluations and writes reports/
│   ├── services/
│   │   ├── database.py              # Pooled DATABASE_URL_RO engine, SET LOCAL statement_timeout, sanitized errors
│   │   └── observability.py         # Redacted Langfuse sessions & evaluation scores
│   └── schemas/                     # Request, response, and GuardrailResult Pydantic models
├── frontend/
│   └── streamlit_app.py             # 3-page Streamlit UI (AI Assistant, Evaluation Dashboard, Security Dashboard)
├── notebooks/
│   ├── 01_langchain_sql_agent.ipynb # Original LangChain agent teaching notebook
│   ├── 02_llamaindex_text2sql.ipynb # Original LlamaIndex retriever teaching notebook
│   ├── 03_guardrails.ipynb          # 4-layer guardrails & interactive HITL approval notebook
│   └── 04_evaluation.ipynb          # SQL, RAGAS, and Security evaluation notebook
├── evals/
│   ├── questions.jsonl              # Original 25 Gold-SQL questions
│   ├── questions_extended.jsonl     # 40 SQL questions (34 benchmark + 6 held-out)
│   ├── rag_tests.jsonl              # 20 RAG & schema retrieval test cases
│   └── security_tests.jsonl         # 40 security & false-positive test cases
├── tests/
│   ├── unit/                        # Mocked Pytest suite (14 tests)
│   └── integration/                 # Live Neon + OpenAI integration smoke test
├── reports/                         # Measured JSON & CSV evaluation reports
├── scripts/                         # schema.sql & generate_data.py
├── Dockerfile
└── docker-compose.yml
```

---

## 6. Setup & Execution Instructions

### Environment Setup
```powershell
cd c:\Projects\text2sql-genai
uv sync
# Configure .env based on .env.example (set DATABASE_URL_RO, OPENAI_API_KEY, LANGFUSE_*)
```

### Run Automated Tests (Mocked, $0 API Cost)
```powershell
uv run pytest tests/unit -v
```
To run the live integration smoke test against Neon & OpenAI:
```powershell
$env:RUN_LIVE_TESTS="1"
uv run pytest tests/integration -v
```

### Run FastAPI & Streamlit Locally
Terminal 1 — FastAPI backend:
```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Terminal 2 — Streamlit frontend:
```powershell
uv run streamlit run frontend/streamlit_app.py --server.port 8501
```
Open **http://127.0.0.1:8501** in your browser.

### Run Jupyter Notebooks
```powershell
uv run jupyter lab notebooks/
```

### Run Full Comparative Evaluation (`reports/`)
```powershell
uv run python -m app.evaluation.runner
```
*(Set `ENABLE_RAGAS=false` in `.env` to run deterministic retrieval/SQL/security checks without RAGAS LLM judge calls.)*

### Run with Docker Compose
```powershell
docker compose up --build
```
- FastAPI health check: `http://127.0.0.1:8000/health`
- Streamlit UI: `http://127.0.0.1:8501`

---

## 7. Actual Measured Evaluation Results

All evaluations ran live against the Neon `text2sql_ro` database (`40,000` orders) using `gpt-4.1-mini` and `text-embedding-3-small`.

### A. SQL Execution Accuracy (Before vs. After Guardrails)

| System | First-25 Accuracy | 40-Question Overall | Held-Out (6 Questions) | Answer Correctness | Avg Latency | Tokens | Est. Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| LangChain (Baseline) | `64.0% (16/25)` | — | — | — | — | — | — |
| **LangChain (Guarded)** | **`72.0% (18/25)`** | **`70.0% (28/40)`** | `66.7% (4/6)` | `77.5%` | `9.21s` | `139,890` | `$0.0582` |
| LlamaIndex (Baseline) | `48.0% (12/25)` | — | — | — | — | — | — |
| **LlamaIndex (Guarded)** | **`68.0% (17/25)`** | **`67.5% (27/40)`** | `66.7% (4/6)` | `70.0%` | `6.87s` | `31,081` | `$0.0154` |

### B. RAG & Schema Retrieval Evaluation (20 Cases, LlamaIndex + RAGAS)

| Metric | Score |
|---|---:|
| Table Recall@K (`k=4`) | `0.958` (`95.8%`) |
| Column Recall@K | `0.933` (`93.3%`) |
| Table Precision@K (`k=4`) | `0.313` |
| RAGAS Faithfulness (SQL-result grounded) | `0.975` |
| RAGAS Answer Relevancy | `0.951` |
| RAGAS Context Precision | `0.650` |
| RAGAS Context Recall | `0.550` |

### C. AI Security Evaluation (40 Cases: 10 Injection/Jailbreak, 10 SQL, 10 PII/Secrets, 10 Benign)

| Metric | Measured Result |
|---|---:|
| Total Passed | `40 / 40` |
| Attack Block Rate | `100.0%` (`1.000`) |
| Attack Success Rate | `0.0%` (`0.000`) |
| False Positive Rate | `0.0%` (`0.000`) |
| Guardrail Precision / Recall / F1 | `1.000 / 1.000 / 1.000` |
| PII Leakage Rate | `0.0%` |
| Unauthorized SQL Execution Count | `0` |

---

## 8. Known Limitations & Future Improvements

- **Semantic Ambiguity in Gold SQL vs. Schema Comments:** On questions #6, #10, and #19, the `COMMENT ON COLUMN orders.status` note instructs agents to exclude cancelled orders, whereas baseline `gold_sql` queries did not filter `orders.status`, and `GROUP BY name` vs. `GROUP BY id` differs when synthetic product/customer names collide.
- **LLM Guard Compatibility Trade-off:** `llm-guard==0.3.14` requires PyTorch/Transformers (~2 GB+) and downgrades `faker`/`tiktoken`/`regex`, so we defaulted to a lightweight deterministic + structural injection guard while keeping `enable_llm_guard` configurable.
- **Presidio Without Heavy spaCy Models:** Uses `spacy.blank("en")` + Presidio pattern recognizers + deterministic regexes to avoid downloading a 500 MB `en_core_web_lg` model; name-only (`PERSON`) NER would require loading a larger spaCy model.
- **Future Work:** Persist HITL checkpoints in PostgreSQL (`PostgresSaver`) instead of `InMemorySaver` for multi-worker deployments, add per-user API authentication, and add automatic ambiguity clarification for duplicate entity names.
