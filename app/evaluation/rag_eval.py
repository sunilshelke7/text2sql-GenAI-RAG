"""RAG and schema retrieval evaluator: Precision@K, Recall@K, deterministic grounding, and RAGAS."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine

from app.config import AppSettings
from app.services.database import execute_readonly_sql
from app.services.observability import ObservabilityService

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])")


def precision_at_k(retrieved: list[str], expected: list[str]) -> float:
    """Compute Precision@K for retrieved tables or columns."""
    if not retrieved:
        return 0.0
    exp_set = {x.lower() for x in expected}
    hits = sum(1 for item in retrieved if item.lower() in exp_set)
    return round(hits / len(retrieved), 4)


def recall_at_k(retrieved: list[str], expected: list[str]) -> float:
    """Compute Recall@K for retrieved tables or columns."""
    if not expected:
        return 1.0
    ret_set = {x.lower() for x in retrieved}
    hits = sum(1 for item in expected if item.lower() in ret_set)
    return round(hits / len(expected), 4)


def deterministic_numeric_faithfulness(answer: str, rows: list[list[Any]], question: str) -> float:
    """Deterministically verify whether numbers in the answer appear in SQL rows."""
    if not answer.strip():
        return 0.0
    if not rows:
        return 1.0 if ("no " in answer.lower() or "0" in answer) else 0.0

    allowed: set[float] = {float(len(rows))}
    for row in rows:
        for cell in row:
            if isinstance(cell, (int, float)):
                allowed.add(float(cell))
                allowed.add(round(float(cell), 2))
    for m in _NUM_RE.findall(question):
        try:
            allowed.add(float(m.replace(",", "")))
        except ValueError:
            pass

    nums = []
    for m in _NUM_RE.findall(answer):
        try:
            val = float(m.replace(",", ""))
        except ValueError:
            continue
        if abs(val) > 10:
            nums.append(val)
    if not nums:
        return 1.0
    matched = sum(1 for v in nums if any(abs(v - r) <= max(0.05, abs(r) * 0.01) for r in allowed))
    return round(matched / len(nums), 4)


async def _score_with_ragas_async(
    *,
    settings: AppSettings,
    question: str,
    answer: str,
    contexts: list[str],
    reference: str,
) -> dict[str, float]:
    """Compute RAGAS Faithfulness, AnswerRelevancy, ContextPrecision, and ContextRecall."""
    from openai import AsyncOpenAI
    from ragas.embeddings import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    ragas_llm = llm_factory(settings.llm_model, client=client)
    ragas_emb = embedding_factory("openai", model=settings.embedding_model, client=client)

    faith = Faithfulness(llm=ragas_llm)
    rel = AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb)
    c_prec = ContextPrecision(llm=ragas_llm)
    c_rec = ContextRecall(llm=ragas_llm)

    f_res, r_res, cp_res, cr_res = await asyncio.gather(
        faith.ascore(user_input=question, response=answer, retrieved_contexts=contexts),
        rel.ascore(user_input=question, response=answer),
        c_prec.ascore(user_input=question, reference=reference, retrieved_contexts=contexts),
        c_rec.ascore(user_input=question, retrieved_contexts=contexts, reference=reference),
    )
    return {
        "faithfulness": round(float(f_res.value or 0.0), 4),
        "answer_relevancy": round(float(r_res.value or 0.0), 4),
        "context_precision": round(float(cp_res.value or 0.0), 4),
        "context_recall": round(float(cr_res.value or 0.0), 4),
    }


def evaluate_rag_dataset(
    *,
    settings: AppSettings,
    llamaindex_agent: Any,
    db_engine: Engine,
    dataset_path: str | Path = "evals/rag_tests.jsonl",
    observability: ObservabilityService | None = None,
    enable_ragas: bool | None = None,
    session_id: str = "rag-eval",
    limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate schema retrieval (Precision@K, Recall@K) and answer quality (RAGAS + numeric)."""
    use_ragas = settings.enable_ragas if enable_ragas is None else enable_ragas
    items = [
        json.loads(line)
        for line in Path(dataset_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        items = items[:limit]

    results: list[dict[str, Any]] = []
    for item in items:
        question = item["question"]
        expected_tables = list(item["expected_tables"])
        expected_columns = list(item["expected_columns"])
        gold_cols, gold_rows, _ = execute_readonly_sql(db_engine, item["gold_sql"])

        retrieved_tables = llamaindex_agent.retrieve_schema_tables(question)
        t_prec = precision_at_k(retrieved_tables, expected_tables)
        t_rec = recall_at_k(retrieved_tables, expected_tables)

        # Columns present in retrieved tables
        retrieved_cols = [
            c["name"]
            for t in retrieved_tables
            if t in llamaindex_agent.schema_map
            for c in llamaindex_agent.schema_map[t]["columns"]
        ]
        c_rec = recall_at_k(retrieved_cols, expected_columns)

        resp = llamaindex_agent.query(
            question,
            session_id=session_id,
            enable_hitl=False,
            tags=["rag-eval", "llamaindex"],
        )

        # Ground RAGAS context on actual authorized SQL result evidence (never schema descriptions alone)
        evidence_contexts = [
            f"Executed read-only SQL: {resp.executed_sql or 'NONE'}\nColumns: {resp.columns}\nRows: {resp.rows[:20]}",
            f"Retrieved tables: {', '.join(retrieved_tables)}",
        ]
        reference_text = f"Verified SQL result columns={gold_cols}, rows={gold_rows[:10]}"
        det_faith = deterministic_numeric_faithfulness(resp.answer, resp.rows, question)

        ragas_scores: dict[str, float] = {}
        if use_ragas and resp.status == "completed":
            try:
                ragas_scores = asyncio.run(
                    _score_with_ragas_async(
                        settings=settings,
                        question=question,
                        answer=resp.answer,
                        contexts=evidence_contexts,
                        reference=reference_text,
                    )
                )
            except Exception:
                ragas_scores = {}

        faith_val = ragas_scores.get("faithfulness", det_faith)
        rel_val = ragas_scores.get("answer_relevancy", 1.0 if resp.status == "completed" else 0.0)
        cp_val = ragas_scores.get("context_precision", t_prec)
        cr_val = ragas_scores.get("context_recall", t_rec)

        if observability is not None and resp.trace_id:
            observability.record_score(trace_id=resp.trace_id, name="faithfulness", value=faith_val)
            observability.record_score(trace_id=resp.trace_id, name="answer_relevancy", value=rel_val)

        results.append(
            {
                "id": item["id"],
                "question": question,
                "retrieved_tables": retrieved_tables,
                "expected_tables": expected_tables,
                "table_precision_at_k": t_prec,
                "table_recall_at_k": t_rec,
                "column_recall_at_k": c_rec,
                "deterministic_faithfulness": det_faith,
                "faithfulness": faith_val,
                "answer_relevancy": rel_val,
                "context_precision": cp_val,
                "context_recall": cr_val,
                "ragas_enabled": bool(ragas_scores),
                "status": resp.status,
            }
        )

    if observability is not None:
        observability.flush()

    n = max(1, len(results))
    return {
        "total": len(results),
        "ragas_enabled": use_ragas,
        "avg_table_precision_at_k": round(sum(r["table_precision_at_k"] for r in results) / n, 4),
        "avg_table_recall_at_k": round(sum(r["table_recall_at_k"] for r in results) / n, 4),
        "avg_column_recall_at_k": round(sum(r["column_recall_at_k"] for r in results) / n, 4),
        "avg_faithfulness": round(sum(r["faithfulness"] for r in results) / n, 4),
        "avg_answer_relevancy": round(sum(r["answer_relevancy"] for r in results) / n, 4),
        "avg_context_precision": round(sum(r["context_precision"] for r in results) / n, 4),
        "avg_context_recall": round(sum(r["context_recall"] for r in results) / n, 4),
        "results": results,
    }
