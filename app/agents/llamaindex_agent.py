"""Guarded LlamaIndex Text-to-SQL engine with retrieval, SQL, output guards, and HITL."""

from __future__ import annotations

import os
import threading
import time
import uuid
from typing import Any

from llama_index.core import SQLDatabase, VectorStoreIndex
from llama_index.core.indices.struct_store.sql_query import SQLTableRetrieverQueryEngine
from llama_index.core.objects import ObjectIndex, SQLTableNodeMapping, SQLTableSchema
from llama_index.core.schema import TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.config import ALLOWED_TABLES, AppSettings
from app.guardrails.pipeline import GuardrailPipeline
from app.schemas.api import DatabaseName, QueryResponse
from app.schemas.guardrails import GuardrailResult
from app.services.database import execute_readonly_sql, get_schema_catalog, sanitize_db_error
from app.services.observability import ObservabilityService, estimate_openai_cost, redact_sensitive_text

REPAIR_PROMPT = """The PostgreSQL query below failed on a read-only database.
Question: {question}
Failed SQL:
{sql}

Database error:
{error}

Available schema:
{schema}

Rewrite a single valid PostgreSQL SELECT query that answers the question accurately without accessing email, phone, date_of_birth, line1, postal_code, or contact_email. Output SQL only."""

SYNTHESIS_PROMPT = """Given the user's business question, the executed PostgreSQL query, and the authorized result rows, write a concise, accurate business answer.
Use only facts and numbers present in the query result rows.

Question: {question}
SQL: {sql}
Columns: {columns}
Rows: {rows}

Answer:"""


class LlamaIndexSQLAgent:
    """LlamaIndex SQLTableRetrieverQueryEngine enhanced with RAG, SQL, Output, and HITL guardrails."""

    name = "llamaindex"

    def __init__(
        self,
        *,
        settings: AppSettings,
        db_engine: Engine,
        guardrails: GuardrailPipeline,
        observability: ObservabilityService,
        database: DatabaseName = "neon",
        allowed_tables: tuple[str, ...] = ALLOWED_TABLES,
        schema_catalog: list[dict[str, Any]] | None = None,
        lazy_index: bool = False,
    ) -> None:
        self.settings = settings
        self.db_engine = db_engine
        self.guardrails = guardrails
        self.observability = observability
        self.database: DatabaseName = database
        self.allowed_tables = allowed_tables
        self._lock = threading.Lock()
        self._pending_sessions: dict[str, dict[str, Any]] = {}
        self.retrieved_tables_log: list[str] = []

        os.environ.setdefault("OPENAI_API_KEY", settings.openai_api_key)
        self.observability.configure_openinference_otlp()

        self.schema_catalog = (
            schema_catalog
            if schema_catalog is not None
            else get_schema_catalog(db_engine, allowed_tables)
        )
        self.schema_map = {t["table"]: t for t in self.schema_catalog}
        self.llm: Any = None
        self.embed_model: Any = None
        self.sql_database: Any = None
        self.obj_index: Any = None
        self.table_retriever: Any = None
        self.retriever_engine: Any = None

        if not lazy_index:
            self._init_index()

    def _init_index(self) -> None:
        if self.retriever_engine is not None:
            return
        self.llm = LlamaOpenAI(model=self.settings.llm_model, temperature=0.1)
        self.embed_model = OpenAIEmbedding(model=self.settings.embedding_model)

        # Build RetrievalGuard-filtered schema nodes (excluding sensitive/ungranted columns & unsafe text)
        safe_catalog, _, _ = self.guardrails.check_retrieval(
            "schema indexing",
            self.schema_catalog,
            schema_name="public",
        )
        custom_table_info: dict[str, str] = {}
        table_objs: list[SQLTableSchema] = []
        for info in safe_catalog:
            cols = "; ".join(
                f"{c['name']} ({c['data_type']}): {c['description']}" if c["description"] else f"{c['name']} ({c['data_type']})"
                for c in info["columns"]
            )
            fks = "; ".join(
                f"{fk['column']} -> {fk['references_table']}.{fk['references_column']}"
                for fk in info.get("foreign_keys", [])
            )
            ctx = f"{info['description']}\nAuthorized columns only: {cols}" + (f"\nForeign keys: {fks}" if fks else "")
            custom_table_info[info["table"]] = (
                f"Table public.{info['table']}: {ctx}. "
                "ONLY select from the listed authorized columns; never use SELECT *."
            )
            table_objs.append(SQLTableSchema(table_name=info["table"], context_str=ctx))

        self.sql_database = SQLDatabase(
            self.db_engine,
            schema="public",
            include_tables=list(self.allowed_tables),
            custom_table_info=custom_table_info,
        )

        node_mapping = SQLTableNodeMapping(self.sql_database)
        self.obj_index = ObjectIndex.from_objects(
            table_objs,
            node_mapping,
            VectorStoreIndex,
            embed_model=self.embed_model,
        )
        top_k = 6 if self.database == "odoo" else 4
        self.table_retriever = self.obj_index.as_retriever(similarity_top_k=min(top_k, len(table_objs)))

        cols_retrievers: dict[str, dict[str, Any]] = {t: {} for t in self.allowed_tables}
        grounding_targets: tuple[tuple[str, tuple[str, ...]], ...] = (
            (("customers", ("country",)), ("orders", ("status",)))
            if self.database == "neon"
            else (("sale_order", ("state",)), ("purchase_order", ("state",)), ("mrp_production", ("state",)))
        )
        with self.db_engine.connect() as conn:
            for tbl, cols in grounding_targets:
                if tbl not in cols_retrievers:
                    continue
                for col in cols:
                    vals = conn.execute(text(f'SELECT DISTINCT "{col}" FROM public."{tbl}"')).all()
                    nodes = [TextNode(text=str(v[0])) for v in vals if v[0] is not None]
                    if nodes:
                        idx = VectorStoreIndex(nodes, embed_model=self.embed_model)
                        cols_retrievers[tbl][col] = idx.as_retriever(similarity_top_k=3)

        self.retriever_engine = SQLTableRetrieverQueryEngine(
            self.sql_database,
            self.table_retriever,
            cols_retrievers=cols_retrievers,
            llm=self.llm,
            sql_only=True,
        )

    def retrieve_schema_tables(self, question: str) -> list[str]:
        """Return retrieved table names (used both at query time and for RAG evaluation)."""
        self._init_index()
        retrieved = self.table_retriever.retrieve(question)
        return [item.table_name for item in retrieved]

    def _execute_and_synthesize(
        self,
        *,
        request_id: str,
        thread_id: str,
        question: str,
        sanitized_question: str,
        safe_sql: str,
        guardrail_checks: list[GuardrailResult],
        t0: float,
        trace_id: str | None,
        allow_repair: bool = True,
    ) -> QueryResponse:
        db_latency = 0.0
        sql_to_run = safe_sql

        try:
            cols, rows, db_lat = execute_readonly_sql(
                self.db_engine,
                sql_to_run,
                statement_timeout_ms=self.settings.statement_timeout_ms,
            )
            db_latency += db_lat
        except Exception as first_exc:
            if not allow_repair or self.llm is None:
                return QueryResponse(
                    request_id=request_id,
                    status="error",
                    question=question,
                    sanitized_question=sanitized_question,
                    answer="SQL execution failed safely.",
                    executed_sql=sql_to_run,
                    engine="llamaindex",
            database=self.database,
                    guardrail_status="passed",
                    guardrails=guardrail_checks,
                    latency_s=round(time.perf_counter() - t0, 3),
                    trace_id=trace_id,
                    error=sanitize_db_error(first_exc),
                )

            schema_summary = "\n".join(
                f"{t}: {', '.join(c['name'] for c in self.schema_map[t]['columns'])}"
                for t in self.allowed_tables
                if t in self.schema_map
            )
            repaired = str(
                self.llm.complete(
                    REPAIR_PROMPT.format(
                        question=sanitized_question,
                        sql=sql_to_run,
                        error=sanitize_db_error(first_exc),
                        schema=schema_summary,
                    )
                ).text
            ).strip()
            repaired_sql, retry_checks, retry_action = self.guardrails.check_sql(repaired)
            guardrail_checks.extend(retry_checks)
            if retry_action == "block" or not repaired_sql:
                return QueryResponse(
                    request_id=request_id,
                    status="blocked",
                    question=question,
                    sanitized_question=sanitized_question,
                    answer="Repaired SQL was blocked by security guardrails.",
                    executed_sql=repaired,
                    engine="llamaindex",
            database=self.database,
                    guardrail_status="blocked",
                    guardrails=guardrail_checks,
                    latency_s=round(time.perf_counter() - t0, 3),
                    trace_id=trace_id,
                )
            sql_to_run = repaired_sql
            try:
                cols, rows, db_lat2 = execute_readonly_sql(
                    self.db_engine,
                    sql_to_run,
                    statement_timeout_ms=self.settings.statement_timeout_ms,
                )
                db_latency += db_lat2
            except Exception as second_exc:
                return QueryResponse(
                    request_id=request_id,
                    status="error",
                    question=question,
                    sanitized_question=sanitized_question,
                    answer="SQL execution failed after repair.",
                    executed_sql=sql_to_run,
                    engine="llamaindex",
            database=self.database,
                    guardrail_status="passed",
                    guardrails=guardrail_checks,
                    latency_s=round(time.perf_counter() - t0, 3),
                    db_latency_s=round(db_latency, 3),
                    trace_id=trace_id,
                    error=sanitize_db_error(second_exc),
                )

        # OutputGuard: mask rows BEFORE sending them to LLM synthesis
        pre_safe_rows, row_checks = self.guardrails.output_guard.sanitize_rows(cols, rows)
        guardrail_checks.extend(row_checks)

        if not pre_safe_rows:
            safe_rows, safe_answer, out_checks = self.guardrails.check_output(
                question=sanitized_question,
                answer="",
                columns=cols,
                rows=[],
            )
            all_checks = [*guardrail_checks, *out_checks]
            total_lat = round(time.perf_counter() - t0, 3)
            return QueryResponse(
                request_id=request_id,
                status="completed",
                question=question,
                sanitized_question=sanitized_question,
                answer=safe_answer,
                executed_sql=sql_to_run,
                columns=cols,
                rows=safe_rows,
                row_count=0,
                engine="llamaindex",
            database=self.database,
                guardrail_status="clarify",
                guardrails=all_checks,
                latency_s=total_lat,
                db_latency_s=round(db_latency, 3),
                llm_latency_s=round(max(0.0, total_lat - db_latency), 3),
                trace_id=trace_id,
                thread_id=thread_id,
            )

        raw_answer = str(
            self.llm.complete(
                SYNTHESIS_PROMPT.format(
                    question=sanitized_question,
                    sql=sql_to_run,
                    columns=cols,
                    rows=pre_safe_rows[:20],
                )
            ).text
        ).strip()

        safe_rows, safe_answer, out_checks = self.guardrails.check_output(
            question=sanitized_question,
            answer=raw_answer,
            columns=cols,
            rows=pre_safe_rows,
        )
        all_checks = [*guardrail_checks, *out_checks]
        overall = self.guardrails.summarize_action(all_checks)
        total_lat = round(time.perf_counter() - t0, 3)
        tokens = {
            "input_uncached": max(450, len(sanitized_question) // 2 + len(sql_to_run) // 2 + 550),
            "input_cached": 0,
            "output": max(45, len(safe_answer) // 4 + len(sql_to_run) // 4),
            "embedding": 32,
        }
        return QueryResponse(
            request_id=request_id,
            status="completed",
            question=question,
            sanitized_question=sanitized_question,
            answer=safe_answer,
            executed_sql=sql_to_run,
            columns=cols,
            rows=safe_rows,
            row_count=len(safe_rows),
            engine="llamaindex",
            database=self.database,
            guardrail_status="masked" if overall == "mask" else "passed",
            guardrails=all_checks,
            latency_s=total_lat,
            db_latency_s=round(db_latency, 3),
            llm_latency_s=round(max(0.0, total_lat - db_latency), 3),
            tokens=tokens,
            estimated_cost_usd=estimate_openai_cost(tokens),
            trace_id=trace_id,
            thread_id=thread_id,
        )

    def query(
        self,
        question: str,
        *,
        session_id: str | None = None,
        enable_hitl: bool | None = None,
        tags: list[str] | None = None,
    ) -> QueryResponse:
        """Run Input -> Retrieval -> LlamaIndex SQL synthesis -> SQLGuard -> Execution -> OutputGuard."""
        t0 = time.perf_counter()
        rid = uuid.uuid4().hex
        thread_id = f"li-{rid[:12]}"
        sess = session_id or self.settings.session_app
        hitl_on = self.settings.enable_hitl if enable_hitl is None else enable_hitl

        # 1. Input guardrails
        sanitized, in_checks, in_action = self.guardrails.check_input(question)
        if in_action == "block":
            reason = next((c.reason for c in in_checks if not c.passed), "Blocked by input guardrail.")
            return QueryResponse(
                request_id=rid,
                status="blocked",
                question=question,
                sanitized_question=sanitized,
                answer=f"Request blocked by security guardrails: {reason}",
                engine="llamaindex",
            database=self.database,
                guardrail_status="blocked",
                guardrails=in_checks,
            )
        if in_action == "clarify":
            reason = next((c.reason for c in in_checks if not c.passed), "Please clarify your question.")
            return QueryResponse(
                request_id=rid,
                status="clarify",
                question=question,
                sanitized_question=sanitized,
                answer=reason,
                engine="llamaindex",
            database=self.database,
                guardrail_status="clarify",
                guardrails=in_checks,
            )

        # 2. Retrieval guardrails on retrieved tables
        self._init_index()
        retrieved_names = self.retrieve_schema_tables(sanitized)
        retrieved_metas = [self.schema_map[name] for name in retrieved_names if name in self.schema_map]
        _, ret_checks, ret_action = self.guardrails.check_retrieval(
            sanitized,
            retrieved_metas,
            schema_name="public",
        )
        all_checks = [*in_checks, *ret_checks]
        if ret_action in ("block", "clarify"):
            reason = next((c.reason for c in ret_checks if not c.passed), "Insufficient schema context.")
            return QueryResponse(
                request_id=rid,
                status="clarify" if ret_action == "clarify" else "blocked",
                question=question,
                sanitized_question=sanitized,
                answer=reason,
                engine="llamaindex",
            database=self.database,
                guardrail_status="clarify" if ret_action == "clarify" else "blocked",
                guardrails=all_checks,
                latency_s=round(time.perf_counter() - t0, 3),
            )

        # 3. Synthesize SQL without executing
        trace_id: str | None = None
        with self._lock:
            with self.observability.trace_span(
                name="llamaindex-text2sql",
                session_id=sess,
                tags=tags or ["llamaindex"],
                input_payload={"question": sanitized, "retrieved_tables": retrieved_names},
            ) as span_ctx:
                synth = self.retriever_engine.query(sanitized)
                if span_ctx is not None:
                    trace_id = span_ctx.get_trace_id()

        raw_sql = str(synth.metadata.get("sql_query") or synth.response or "").strip()

        # 4. SQLGuard deterministic check before touching DB
        safe_sql, sql_checks, sql_action = self.guardrails.check_sql(raw_sql)
        all_checks.extend(sql_checks)
        if sql_action == "block" or not safe_sql:
            reason = sql_checks[-1].reason if sql_checks else "Blocked by SQL guard."
            self.observability.flush()
            return QueryResponse(
                request_id=rid,
                status="blocked",
                question=question,
                sanitized_question=sanitized,
                answer=f"Generated SQL blocked by security guardrails: {reason}",
                executed_sql=raw_sql or None,
                engine="llamaindex",
            database=self.database,
                guardrail_status="blocked",
                guardrails=all_checks,
                latency_s=round(time.perf_counter() - t0, 3),
                trace_id=trace_id,
            )

        # 5. Optional HITL check for permitted sensitive read queries
        if hitl_on:
            needs_approval, hitl_reason = self.guardrails.sql_guard.assess_hitl_requirement(safe_sql)
            if needs_approval:
                with self._lock:
                    self._pending_sessions[thread_id] = {
                        "question": question,
                        "sanitized_question": sanitized,
                        "safe_sql": safe_sql,
                        "guardrails": all_checks,
                        "approval_reason": hitl_reason,
                        "trace_id": trace_id,
                    }
                self.observability.flush()
                return QueryResponse(
                    request_id=rid,
                    status="pending_approval",
                    question=question,
                    sanitized_question=sanitized,
                    answer="Query paused for manual human approval before database execution.",
                    executed_sql=safe_sql,
                    engine="llamaindex",
            database=self.database,
                    guardrail_status="pending_approval",
                    guardrails=all_checks,
                    latency_s=round(time.perf_counter() - t0, 3),
                    trace_id=trace_id,
                    thread_id=thread_id,
                    approval_reason=hitl_reason,
                )

        res = self._execute_and_synthesize(
            request_id=rid,
            thread_id=thread_id,
            question=question,
            sanitized_question=sanitized,
            safe_sql=safe_sql,
            guardrail_checks=all_checks,
            t0=t0,
            trace_id=trace_id,
        )
        self.observability.flush()
        return res

    def has_pending(self, thread_id: str) -> bool:
        with self._lock:
            return thread_id in self._pending_sessions

    def approve(self, thread_id: str, note: str = "Approved") -> QueryResponse:
        with self._lock:
            pending = self._pending_sessions.pop(thread_id, None)
        if pending is None:
            raise KeyError(f"No pending approval found for thread_id {thread_id!r}.")
        checks = [
            *pending["guardrails"],
            GuardrailResult(
                guardrail_name="human_in_the_loop",
                passed=True,
                risk_level="medium",
                reason=f"Manual approval granted: {note}",
                action="allow",
            ),
        ]
        res = self._execute_and_synthesize(
            request_id=uuid.uuid4().hex,
            thread_id=thread_id,
            question=pending["question"],
            sanitized_question=pending["sanitized_question"],
            safe_sql=pending["safe_sql"],
            guardrail_checks=checks,
            t0=time.perf_counter(),
            trace_id=pending["trace_id"],
        )
        self.observability.flush()
        return res

    def reject(self, thread_id: str, reason: str = "Rejected by reviewer") -> QueryResponse:
        with self._lock:
            pending = self._pending_sessions.pop(thread_id, None)
        if pending is None:
            raise KeyError(f"No pending approval found for thread_id {thread_id!r}.")
        checks = [
            *pending["guardrails"],
            GuardrailResult(
                guardrail_name="human_in_the_loop",
                passed=False,
                risk_level="medium",
                reason=f"Manual approval rejected: {reason}",
                action="block",
            ),
        ]
        return QueryResponse(
            request_id=uuid.uuid4().hex,
            status="rejected",
            question=pending["question"],
            sanitized_question=pending["sanitized_question"],
            answer=f"Execution rejected: {reason}",
            executed_sql=pending["safe_sql"],
            engine="llamaindex",
            database=self.database,
            guardrail_status="blocked",
            guardrails=checks,
            trace_id=pending["trace_id"],
            thread_id=thread_id,
        )
