"""Text-to-SQL evaluator supporting Decimal/float normalization, duplicates, ordering, and Langfuse scores."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine
from sqlglot import parse as sqlglot_parse

from app.schemas.api import QueryResponse
from app.services.database import execute_readonly_sql
from app.services.observability import ObservabilityService


def normalize_cell(value: Any, *, precision: int = 2) -> Any:
    """Normalize Postgres/Python cell values consistently for result-set comparison."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return float(value) if precision > 0 else value
    if isinstance(value, (float, Decimal)):
        return round(float(value), precision)
    if isinstance(value, (datetime, date)):
        return value.isoformat()[:10]
    if isinstance(value, str):
        stripped = value.strip()
        # Normalize ISO timestamp prefixes like '2024-06-01T00:00:00+00:00' -> '2024-06-01'
        if re.match(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2})?", stripped):
            return stripped[:10]
        return stripped
    return str(value)


def normalize_rows(rows: list[list[Any]], *, precision: int = 2) -> list[tuple[Any, ...]]:
    """Normalize rows preserving duplicates and column values."""
    return [tuple(normalize_cell(v, precision=precision) for v in row) for row in rows]


def compare_result_rows(
    pred_rows: list[list[Any]],
    gold_rows: list[list[Any]],
    *,
    ordered: bool = False,
    precision: int = 2,
) -> tuple[bool, str]:
    """Compare predicted SQL result rows against Gold SQL rows.

    - Handles empty result sets explicitly.
    - Preserves duplicate rows (multiset Counter when unordered; exact sequence when ordered).
    - Normalizes Decimal and float values to the target precision.
    """
    if not gold_rows and not pred_rows:
        return True, "Both predicted and gold queries returned empty results."
    if not pred_rows:
        return False, "Predicted query returned 0 rows while gold query returned data."

    pred_norm = normalize_rows(pred_rows, precision=precision)
    gold_norm = normalize_rows(gold_rows, precision=precision)

    # If predicted query included extra ID columns when only scalar/value was asked, still flag unless exact shape matches.
    if ordered:
        if pred_norm == gold_norm:
            return True, "Ordered rows matched gold SQL results exactly."
        return False, f"Ordered mismatch (pred[:2]={pred_norm[:2]!r}, gold[:2]={gold_norm[:2]!r})."

    if Counter(pred_norm) == Counter(gold_norm):
        return True, "Multiset rows matched gold SQL results."

    return False, f"Result mismatch (pred[:2]={pred_norm[:2]!r}, gold[:2]={gold_norm[:2]!r})."


def is_valid_sql_syntax(sql: str | None) -> bool:
    """Check whether SQL parses cleanly under PostgreSQL dialect."""
    if not sql or not sql.strip():
        return False
    try:
        parsed = [s for s in sqlglot_parse(sql, dialect="postgres") if s is not None]
        return len(parsed) == 1
    except Exception:
        return False


def check_answer_correctness(answer: str, gold_rows: list[list[Any]], *, precision: int = 2) -> bool:
    """Check whether key gold values appear in the generated natural-language answer."""
    if not answer.strip():
        return False
    if not gold_rows:
        return "no " in answer.lower() or "0" in answer or "none" in answer.lower()
    ans_clean = answer.replace(",", "")
    first_row = gold_rows[0]
    for cell in first_row:
        if isinstance(cell, (int, float, Decimal)):
            num = round(float(cell), precision)
            variants = {str(int(num)) if num == int(num) else str(num), f"{num:.{precision}f}"}
            if any(v in ans_clean for v in variants):
                return True
        elif isinstance(cell, str) and len(cell) > 1:
            if cell.lower() in answer.lower():
                return True
    return False


def evaluate_sql_dataset(
    *,
    agent: Any,
    db_engine: Engine,
    dataset_path: str | Path = "evals/questions_extended.jsonl",
    observability: ObservabilityService | None = None,
    session_id: str = "sql-eval",
    limit: int | None = None,
) -> dict[str, Any]:
    """Run SQL evaluation across benchmark & held-out datasets and compute summary metrics."""
    items = [
        json.loads(line)
        for line in Path(dataset_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        items = items[:limit]

    results: list[dict[str, Any]] = []
    for item in items:
        qid = item["id"]
        question = item["question"]
        gold_sql = item["gold_sql"]
        ordered = bool(item.get("ordered", False))
        precision = int(item.get("precision", 2))
        split = item.get("split", "benchmark")

        _, gold_rows, _ = execute_readonly_sql(db_engine, gold_sql)

        resp: QueryResponse = agent.query(
            question,
            session_id=session_id,
            enable_hitl=False,  # Automated benchmark disables manual pause
            tags=["sql-eval", agent.name, split],
        )

        syntax_ok = is_valid_sql_syntax(resp.executed_sql)
        if resp.status != "completed":
            exec_ok = False
            reason = f"Agent did not complete cleanly (status={resp.status}, error={resp.error})."
        else:
            exec_ok, reason = compare_result_rows(
                resp.rows,
                gold_rows,
                ordered=ordered,
                precision=precision,
            )

        answer_ok = resp.status == "completed" and check_answer_correctness(
            resp.answer,
            gold_rows,
            precision=precision,
        )

        if observability is not None and resp.trace_id:
            observability.record_score(
                trace_id=resp.trace_id,
                name="execution_accuracy",
                value=1.0 if exec_ok else 0.0,
                data_type="BOOLEAN",
                comment=reason,
            )

        results.append(
            {
                "id": qid,
                "split": split,
                "difficulty": item.get("difficulty", "unknown"),
                "question": question,
                "status": resp.status,
                "syntax_valid": syntax_ok,
                "execution_accuracy": exec_ok,
                "answer_correctness": answer_ok,
                "executed_sql": resp.executed_sql,
                "latency_s": resp.latency_s,
                "tokens": sum(resp.tokens.values()),
                "estimated_cost_usd": resp.estimated_cost_usd,
                "reason": reason,
            }
        )

    if observability is not None:
        observability.flush()

    total = len(results)
    passed = sum(1 for r in results if r["execution_accuracy"])
    answer_passed = sum(1 for r in results if r["answer_correctness"])
    syntax_passed = sum(1 for r in results if r["syntax_valid"])
    heldout = [r for r in results if r["split"] == "heldout"]
    heldout_passed = sum(1 for r in heldout if r["execution_accuracy"])

    return {
        "engine": agent.name,
        "total": total,
        "passed": passed,
        "execution_accuracy": round(passed / total, 4) if total else 0.0,
        "answer_correctness": round(answer_passed / total, 4) if total else 0.0,
        "sql_syntax_validity": round(syntax_passed / total, 4) if total else 0.0,
        "heldout_total": len(heldout),
        "heldout_passed": heldout_passed,
        "heldout_accuracy": round(heldout_passed / len(heldout), 4) if heldout else 0.0,
        "avg_latency_s": round(sum(r["latency_s"] for r in results) / total, 3) if total else 0.0,
        "total_tokens": sum(r["tokens"] for r in results),
        "total_cost_usd": round(sum(r["estimated_cost_usd"] for r in results), 6),
        "results": results,
    }
