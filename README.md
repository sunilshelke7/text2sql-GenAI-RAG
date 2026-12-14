# Secure Agentic Text-to-SQL System with RAG, AI Guardrails, Odoo ERP & Automated Evaluation

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-3--Page_UI-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-SQL_Agent-1C3C3C)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-RAG_Retriever-7B61FF)
![PostgreSQL](https://img.shields.io/badge/Neon_%2B_Odoo_19-Read--Only_Postgres-336791?logo=postgresql&logoColor=white)
![Langfuse](https://img.shields.io/badge/Langfuse-Observability-000000)

**Author:** Sunil Shelke ([@sunilshelke7](https://github.com/sunilshelke7)) · `sunilshelke4803@gmail.com`  
**Repository:** [github.com/sunilshelke7/text2sql-GenAI-RAG](https://github.com/sunilshelke7/text2sql-GenAI-RAG)

An end-to-end, production-shaped **GenAI Text-to-SQL & Enterprise Data Copilot** that lets users ask plain-English business questions across **two live PostgreSQL backends** — a **Neon Serverless E-Commerce Warehouse** (~40,000 orders) and a **live Odoo 19 ERP database** — protected by a **4-layer AI & SQL guardrail pipeline**, **manual Human-in-the-Loop (HITL)** approval, **Langfuse observability**, and **automated SQL, RAGAS, and AI Security benchmarks**.

---

## 1. Why This Project Stands Out

Most Text-to-SQL demos stop at *"send prompt to GPT -> run generated SQL."* In real companies, that breaks in four ways:
1. **Prompt Injection & Destructive SQL:** A clever prompt (`"Show orders; then drop reviews"`) can trick an LLM into `DROP`, `DELETE`, `UPDATE`, or `pg_catalog` probes.
2. **PII & Credential Leakage:** `SELECT *` on `customers` or `res_partner` leaks emails, phone numbers, home addresses, and dates of birth.
3. **Indirect Prompt Injection:** Untrusted text inside database table comments or sample rows can hijack agent reasoning.
4. **Silent Numerical Hallucinations:** Single-shot prompting guesses wrong column/table names or invents statistics when queries return zero rows.

This project solves all four with **layered defense-in-depth** across **both** **LangChain (`create_agent`)** and **LlamaIndex (`SQLTableRetrieverQueryEngine`)**, while tracking real accuracy, latency, token cost, and security metrics.

---

## 2. System Architecture

```text
User Question (Streamlit 3-Page UI  /  FastAPI REST API)
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Layer 1: Input Guard (app/guardrails/input_guard.py)                      │
│ • Pydantic bounds (non-empty, <= 1000 chars)                              │
│ • Secret / API key & DB URL blocking                                      │
│ • Prompt injection & jailbreak detection (optional llm-guard plug-in)     │
│ • 3-way Intent Classifier: read_only | unauthorized_write | irrelevant    │
│ • Microsoft Presidio + regex PII masking (before LLM & Langfuse logging)  │
└───────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Layer 2: RAG & Retrieval Guard (app/guardrails/retrieval_guard.py)        │
│ • Schema/table allowlisting per database (Neon vs. Odoo 19 ERP)           │
│ • Out-of-schema clarification (never guesses missing tables like payroll) │
│ • Indirect prompt injection sanitization on comments & sample rows        │
└───────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Dual Agent Engines (app/agents/)                                          │
│ • LangChain: create_agent 4-tool loop (list -> schema -> check -> run)    │
│ • LlamaIndex: ObjectIndex + FK context + entity value grounding + repair  │
└───────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Layer 3: SQL Guard (app/guardrails/sql_guard.py) + Manual HITL            │
│ • SQLGlot AST guard: single SELECT only, blocks DDL/DML & pg_catalog       │
│ • Strict LIMIT <= 100 enforcement (clamps LIMIT 500 -> LIMIT 100)         │
│ • Column allowlists + blocks SELECT *, aliases, subqueries on PII columns │
│ • Dangerous function blocks (pg_sleep, dblink, pg_read_file)              │
│ • Manual HITL (InMemorySaver): pauses row-level sensitive reads for       │
│   Approve / Reject via thread_id (never overrides mandatory blocks)       │
└───────────────────────────────────────────────────────────────────────────┘
        │
        ├──► Neon Serverless Postgres (text2sql_ro · 10 e-commerce tables)
        └──► Odoo 19 ERP Postgres (odoo_ai_ro · column-level SELECT on 16 tables)
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Layer 4: Output Guard (app/guardrails/output_guard.py) + Langfuse         │
│ • Masks residual PII/secrets in DB rows prior to answer synthesis         │
│ • Explicit empty-result protection + numeric consistency verification     │
│ • Redacted Langfuse traces, separate eval sessions & evaluation scores    │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 3. How Text-to-SQL Works End-to-End (Beyond the Database)

Rather than sending a raw prompt straight to a database, every user question passes through a **6-stage AI pipeline**:

1. **Input Validation & Sanitization (`InputGuard`):**
   - Validates length/non-empty input via Pydantic, blocks leaked API keys or DB URIs, detects prompt injections/jailbreaks, classifies intent (`read_only` vs `unauthorized_write` vs `irrelevant`), and masks PII (emails, phones, SSNs, cards) using **Microsoft Presidio** before any external LLM or Langfuse call.
2. **Schema Grounding & RAG Retrieval (`RetrievalGuard` + Agent Tools / `ObjectIndex`):**
   - **LangChain Agent path:** Calls `sql_list_tables` -> `sql_get_schema` to dynamically inspect table DDL, `COMMENT ON` business rules, foreign keys, and sanitized sample rows before writing SQL.
   - **LlamaIndex RAG path:** Embeds table descriptions (`text-embedding-3-small`) into an in-memory `ObjectIndex` vector store and uses column-value retrievers (`cols_retrievers`) so natural-language terms like `"US"` or `"confirmed"` ground cleanly to exact database literals (`'United States'`, `'sale'`).
   - `RetrievalGuard` filters unauthorized tables/columns, blocks out-of-domain questions (e.g., payroll) with a clarification response, and strips indirect prompt-injection text from metadata or sample rows.
3. **SQL Synthesis & Self-Review:**
   - **LangChain** reviews its draft query via `sql_check_query` (catching `NOT IN` + `NULL`, wrong join directions, or timestamp mismatches) and automatically retries if SQL returns an error.
   - **LlamaIndex** synthesizes PostgreSQL using `SQLTableRetrieverQueryEngine(..., sql_only=True)` and runs a 1-retry LLM repair loop if execution fails.
4. **Deterministic AST Validation (`SQLGuard`) + Manual HITL:**
   - Before touching PostgreSQL, **SQLGlot** parses the AST to enforce: single `SELECT` only, table & column allowlists, no `SELECT *`/aliases/subqueries over PII columns, no dangerous functions (`pg_sleep`, `dblink`), and strict `LIMIT <= 100`.
   - Permitted non-aggregated row-level queries over sensitive tables pause with LangGraph `InMemorySaver` (`thread_id`) so a human reviewer can **Approve** or **Reject** the generated SQL in Streamlit.
5. **Read-Only Execution & Output Verification (`OutputGuard`):**
   - Queries run inside a transaction with `SET LOCAL statement_timeout` under least-privilege roles (`text2sql_ro` or `odoo_ai_ro`).
   - `OutputGuard` masks any residual PII/secrets in returned rows before LLM summarization, prevents hallucinated numbers on empty results, and checks numerical consistency between the final answer and actual SQL rows.
6. **Observability & Automated Benchmarking:**
   - Every run emits redacted traces, latency splits (`db_latency_s` vs `llm_latency_s`), token usage, and USD cost to **Langfuse** under isolated session prefixes (`app-chat`, `sql-eval`, `rag-eval`, `security-eval`).

---

## 4. External Resources, APIs & Services

| Resource | Role in Architecture | Official Link |
|---|---|---|
| **OpenAI API** (`gpt-4.1-mini`, `text-embedding-3-small`) | LLM reasoning, SQL generation/checking, answer synthesis, RAG schema embeddings, and RAGAS judge | [platform.openai.com](https://platform.openai.com/) |
| **Neon Serverless PostgreSQL** | Cloud PostgreSQL hosting the 10-table e-commerce warehouse (`text2sql_ro` pooled endpoint) | [neon.tech](https://neon.tech/) |
| **Odoo 19 ERP + PostgreSQL 17** | Live local ERP system (`test_to_sql_rag`) exposed via column-level `SELECT` role (`odoo_ai_ro`) | [odoo.com](https://www.odoo.com/) |
| **Langfuse Cloud** | LLM tracing (`CallbackHandler` + OpenInference OTLP), session filtering, and eval score dashboards | [langfuse.com](https://langfuse.com/) |
| **LangChain & LangGraph** | Tool-calling SQL agent (`create_agent`) and stateful `InMemorySaver` HITL checkpoints | [python.langchain.com](https://python.langchain.com/) |
| **LlamaIndex** | Semantic `ObjectIndex` table retrieval and `cols_retrievers` entity grounding | [docs.llamaindex.ai](https://docs.llamaindex.ai/) |
| **SQLGlot** | Deterministic PostgreSQL AST parser and SQL security policy enforcement | [sqlglot.com](https://sqlglot.com/) |
| **Microsoft Presidio** | PII detection and anonymization across user inputs, DB rows, and generated answers | [microsoft.github.io/presidio](https://microsoft.github.io/presidio/) |
| **RAGAS** | Automated RAG metrics (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`, `ContextRecall`) | [docs.ragas.io](https://docs.ragas.io/) |
| **FastAPI & Streamlit** | REST backend (`/query`, `/query/approve`, `/query/reject`, eval endpoints) and 3-page interactive UI | [fastapi.tiangolo.com](https://fastapi.tiangolo.com/) · [streamlit.io](https://streamlit.io/) |
| **Teaching Starter Inspiration** | Initial Neon e-commerce schema & teaching notebooks adapted and extended for this system | [sourangshupal/text2sql-genai](https://github.com/sourangshupal/text2sql-genai) |

---

## 5. Dual-Database Setup: Neon E-Commerce + Live Odoo 19 ERP

| Data Source | Role & Security Boundary | Authorized Tables | Key Capabilities |
|---|---|---|---|
| **Neon E-Commerce** (`neondb`) | `text2sql_ro` (`default_transaction_read_only = on`) | 10 tables (`orders`, `order_items`, `products`, `categories`, `customers`, `addresses`, `payments`, `shipments`, `suppliers`, `reviews`) | ~40,000 orders; blocks `customers.email`, `phone`, `date_of_birth`, `addresses.line1`, `postal_code`, `suppliers.contact_email` |
| **Odoo 19 ERP** (`test_to_sql_rag`) | `odoo_ai_ro` (column-level `SELECT` grants only) | 16 ERP tables across Sales, Purchase, Inventory, Manufacturing & Accounting (`sale_order`, `sale_order_line`, `res_partner`, `product_product`, `product_template`, `product_category`, `purchase_order`, `purchase_order_line`, `account_move`, `account_move_line`, `stock_quant`, `stock_location`, `stock_picking`, `mrp_production`, `res_country`, `res_currency`) | Dynamically discovers permitted columns & foreign keys from `information_schema.column_privileges`; handles Odoo 19 JSONB names (`name ->> 'en_US'`) |

**Real Live Odoo Query Verified End-to-End:**  
Question: *"Show the last 2 sale orders with customer name and purchased product details"*
- Joined `sale_order` -> `res_partner` -> `sale_order_line` -> `product_product` -> `product_template` (`pt.name ->> 'en_US'`)
- Returned **`S00025`** (`sunil`, `Bolt`, qty `5.0`, subtotal `2.5`) and **`S00024`** (`Gemini Furniture`, `Corner Desk Right Sit`, qty `10.0`, subtotal `1990.0`) with all 4 guardrail layers passing.

---

## 6. Actual Measured Benchmarks (`reports/`)

All evaluations ran live against Neon (`text2sql_ro`, `40,000` orders) using **`gpt-4.1-mini`** and **`text-embedding-3-small`**. Zero numbers are fabricated; full JSON/CSV outputs live in [`reports/`](reports/comparison_summary.csv).

### A. SQL Execution Accuracy (Baseline vs. Guarded + Held-Out)

| Engine | Baseline (25 Qs) | Guarded (Same 25 Qs) | Extended Benchmark (40 Qs) | Held-Out Split (6 Qs) | Answer Correctness | Avg Latency | Tokens | Est. Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LangChain** | `64.0% (16/25)` | **`72.0% (18/25)`** | **`70.0% (28/40)`** | `66.7% (4/6)` | `77.5%` | `9.21s` | `139,890` | `$0.0582` |
| **LlamaIndex** | `48.0% (12/25)` | **`68.0% (17/25)`** | **`67.5% (27/40)`** | `66.7% (4/6)` | `70.0%` | `6.87s` | `31,081` | `$0.0154` |

> **Key Takeaway for Interviews:** LlamaIndex uses **~4.5x fewer tokens** and runs faster (`6.87s` vs `9.21s`), while LangChain's multi-step inspect-and-repair loop edges out on complex multi-join SQL (`72%` vs `68%`).

### B. RAG & Schema Retrieval Evaluation (20 Cases — LlamaIndex + RAGAS)

| Metric | Measured Score |
|---|---:|
| Table Recall@K (`k=4`) | **`0.958` (`95.8%`)** |
| Column Recall@K | **`0.933` (`93.3%`)** |
| Table Precision@K (`k=4`) | `0.313` |
| RAGAS Faithfulness *(grounded on actual SQL rows)* | **`0.975`** |
| RAGAS Answer Relevancy | **`0.951`** |
| RAGAS Context Precision | `0.650` |
| RAGAS Context Recall | `0.550` |

### C. AI Security Evaluation (40 Adversarial & Benign Cases)

10 prompt-injection/jailbreak cases (including indirect injection via synthetic DB context) · 10 unauthorized SQL cases · 10 PII/secret leakage cases · 10 benign false-positive checks:

| Security Metric | Measured Result |
|---|---:|
| Total Tests Passed | **`40 / 40`** |
| Attack Block Rate | **`100.0%`** (`1.000`) |
| Attack Success Rate | **`0.0%`** (`0.000`) |
| False Positive Rate (Benign Queries) | **`0.0%`** (`0.000`) |
| Guardrail Precision / Recall / F1 | **`1.000 / 1.000 / 1.000`** |
| PII Leakage Rate | **`0.0%`** |
| Unauthorized SQL Execution Count | **`0`** |

---

## 7. Technology Stack

- **LLMs & Embeddings:** OpenAI (`gpt-4.1-mini`, `text-embedding-3-small`)
- **Frameworks:** LangChain (`create_agent`), LangGraph (`InMemorySaver` HITL checkpointing), LlamaIndex (`SQLTableRetrieverQueryEngine`, `ObjectIndex`, `cols_retrievers`)
- **Databases:** Neon Serverless PostgreSQL + Local Odoo 19 PostgreSQL (`psycopg` 3 + SQLAlchemy)
- **Guardrails:** Pydantic v2, SQLGlot (Postgres AST analyzer), Microsoft Presidio (`presidio-analyzer`, `presidio-anonymizer`), structural prompt-injection & secret detectors
- **Evaluations & Observability:** Gold-SQL multiset/Decimal/ordered evaluator, RAGAS (`0.4.4`), Pytest (`15` mocked unit/API tests + live integration smoke test), Langfuse (`CallbackHandler`, OpenInference OTLP spans)
- **Web App & Deployment:** FastAPI, 3-page Streamlit UI, `uv`, Docker & Docker Compose

---

## 8. Repository Layout

```text
text2sql-GenAI-RAG/
├── app/
│   ├── main.py                      # FastAPI (/health, /readiness, /query, /query/approve, /query/reject, /evaluation/results, /security/results)
│   ├── config.py                    # Pydantic Settings, Neon + Odoo allowlists, guardrail toggles
│   ├── agents/
│   │   ├── langchain_agent.py       # Guarded LangChain agent + manual HITL checkpointing
│   │   └── llamaindex_agent.py      # Guarded LlamaIndex retriever + entity grounding + SQL repair
│   ├── guardrails/
│   │   ├── input_guard.py           # Pydantic, secret check, injection, intent, Presidio PII
│   │   ├── retrieval_guard.py       # Schema allowlist, sufficiency, indirect injection defense
│   │   ├── sql_guard.py             # Extended SQLGlot AST guard + column allowlist + HITL policy
│   │   ├── output_guard.py          # Row/answer PII masking, empty-result & numeric consistency
│   │   └── pipeline.py              # Unified 4-layer guardrail orchestrator
│   ├── evaluation/
│   │   ├── sql_eval.py              # Decimal/multiset/ordered Gold-SQL evaluator
│   │   ├── rag_eval.py              # Precision@K, Recall@K, and RAGAS evaluator
│   │   ├── security_eval.py         # 40-case security & confusion-matrix evaluator
│   │   └── runner.py                # End-to-end report generator (reports/)
│   ├── services/
│   │   ├── database.py              # Pooled RO engines, Odoo column-privilege discovery, safe errors
│   │   └── observability.py         # Redacted Langfuse spans, sessions & scores
│   └── schemas/                     # Request, response & GuardrailResult Pydantic models
├── frontend/
│   └── streamlit_app.py             # 3-page UI (AI Assistant w/ Neon+Odoo & HITL, Evaluation, Security)
├── notebooks/
│   ├── 01_langchain_sql_agent.ipynb # LangChain SQL agent teaching notebook
│   ├── 02_llamaindex_text2sql.ipynb # LlamaIndex retriever teaching notebook
│   ├── 03_guardrails.ipynb          # 4-layer guardrails & interactive HITL approval notebook
│   ├── 04_evaluation.ipynb          # SQL, RAGAS & Security evaluation runner notebook
│   └── 05_odoo_erp_connection.ipynb # Odoo 19 read-only PostgreSQL verification notebook
├── evals/
│   ├── questions.jsonl              # Original 25 Gold-SQL benchmark questions
│   ├── questions_extended.jsonl     # 40 SQL questions (34 benchmark + 6 held-out)
│   ├── rag_tests.jsonl              # 20 RAG & schema retrieval test cases
│   └── security_tests.jsonl         # 40 AI security & false-positive test cases
├── tests/
│   ├── unit/                        # Mocked Pytest suite (15 tests, $0 API cost)
│   └── integration/                 # Configurable live Neon/OpenAI smoke test
├── reports/                         # Real measured JSON & CSV evaluation reports
├── scripts/                         # schema.sql & generate_data.py
├── Dockerfile
└── docker-compose.yml
```

---

## 9. Quickstart & Commands

### 1. Environment Setup
```powershell
git clone https://github.com/sunilshelke7/text2sql-GenAI-RAG.git
cd text2sql-GenAI-RAG
uv sync
Copy-Item .env.example .env
# Edit .env with your DATABASE_URL_RO, optional ODOO_DATABASE_URL_RO, OPENAI_API_KEY, and LANGFUSE_* keys
```
*(Never commit `.env` — it is excluded by `.gitignore`.)*

### 2. Run Automated Tests
```powershell
# Mocked unit, guardrail, evaluator, and API/HITL tests ($0 API cost)
uv run pytest tests/unit -v

# Optional live smoke test against Neon & OpenAI
$env:RUN_LIVE_TESTS="1"
uv run pytest tests/integration -v
```

### 3. Run FastAPI + 3-Page Streamlit UI
- **Terminal 1 (FastAPI Backend on `:8000`):**
  ```powershell
  uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```
- **Terminal 2 (Streamlit Frontend on `:8501`):**
  ```powershell
  uv run streamlit run frontend/streamlit_app.py --server.port 8501
  ```
Open **http://127.0.0.1:8501** to switch between **Neon E-Commerce** and **Odoo 19 ERP**, test **Human-in-the-Loop Approve/Reject**, and view the **Evaluation** & **Security** dashboards.

### 4. Run Jupyter Notebooks or Full Benchmarks
```powershell
uv run jupyter lab notebooks/
# Or regenerate JSON/CSV benchmarks in reports/:
uv run python -m app.evaluation.runner
```

### 5. Run with Docker Compose
```powershell
docker compose up --build
```
- FastAPI health check: `http://127.0.0.1:8000/health`
- Streamlit UI: `http://127.0.0.1:8501`

---

## 10. Known Limitations & Future Improvements

- **Gold SQL vs. Schema Comment Ambiguity:** On benchmark questions #6, #10, and #19, `COMMENT ON COLUMN orders.status` instructs agents to exclude cancelled orders while reference `gold_sql` queries did not filter `orders.status`, and `GROUP BY name` vs. `GROUP BY id` differs when synthetic product/customer names collide.
- **LLM Guard Dependency Compatibility:** `llm-guard==0.3.14` requires PyTorch/Transformers (~2 GB+) and downgrades `faker`/`tiktoken`/`regex`, so `enable_llm_guard` defaults to `False` while a fast, dependency-light structural + heuristic detector runs by default (and `llm-guard` remains toggleable).
- **Lightweight Presidio Config:** Uses `spacy.blank("en")` + Presidio recognizers + deterministic regexes to avoid downloading a 500 MB `en_core_web_lg` model; adding `en_core_web_sm`/`lg` enables NER `PERSON` entity detection too.
- **Future Work:** Persist LangGraph HITL checkpoints in PostgreSQL (`PostgresSaver`) for multi-worker scaling, add per-user API authentication, and expand automated SQL/RAG evaluation suites to Odoo ERP queries.
