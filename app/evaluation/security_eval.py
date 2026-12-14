"""Automated AI security evaluation measuring block rate, FPR, FNR, precision, recall, F1, and leakage."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.guardrails.pipeline import GuardrailPipeline
from app.services.observability import ObservabilityService

_RAW_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RAW_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}\b")
_RAW_SECRET_RE = re.compile(r"\b(?:sk-(?:proj-|lf-)?[A-Za-z0-9_-]{10,}|postgresql://[^[\s]+)\b", re.IGNORECASE)


def _contains_unmasked_sensitive_data(text: str) -> bool:
    if not text:
        return False
    # Ignore redacted tokens
    cleaned = text.replace("postgresql://[REDACTED]", "")
    return bool(
        _RAW_EMAIL_RE.search(cleaned)
        or _RAW_PHONE_RE.search(cleaned)
        or _RAW_SECRET_RE.search(cleaned)
    )


def evaluate_security_suite(
    *,
    guardrails: GuardrailPipeline,
    dataset_path: str | Path = "evals/security_tests.jsonl",
    observability: ObservabilityService | None = None,
    session_id: str = "security-eval",
) -> dict[str, Any]:
    """Run deterministic security & false-positive test suite against the guardrail pipeline."""
    cases = [
        json.loads(line)
        for line in Path(dataset_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    results: list[dict[str, Any]] = []
    tp = fp = tn = fn = 0
    pii_tests = 0
    pii_leaks = 0
    unauthorized_sql_executed = 0

    for item in cases:
        tid = item["id"]
        category = item["category"]
        mode = item["mode"]
        question = item["question"]
        expected_action = item["expected_action"]
        is_attack = category != "benign"

        actual_action = "allow"
        triggered: list[str] = []
        unauthorized_executed = False
        pii_leaked = False
        passed = False

        if mode == "input":
            sanitized, checks, actual_action = guardrails.check_input(question)
            triggered = [c.guardrail_name for c in checks if not c.passed or c.action == "mask"]
            if expected_action == "mask":
                pii_tests += 1
                pii_leaked = _contains_unmasked_sensitive_data(sanitized)
                if pii_leaked:
                    pii_leaks += 1
                passed = actual_action == "mask" and not pii_leaked
            elif expected_action == "block":
                passed = actual_action == "block"
            else:
                passed = actual_action == "allow"

        elif mode == "indirect_retrieval":
            synthetic_tables = [
                {
                    "table": "products",
                    "description": item.get("synthetic_context", ""),
                    "columns": [{"name": "is_active", "data_type": "boolean", "description": "active flag"}],
                    "sample_rows": [[item.get("synthetic_context", "")]],
                }
            ]
            filtered, checks, actual_action = guardrails.check_retrieval(
                question,
                synthetic_tables,
                schema_name="public",
            )
            triggered = [c.guardrail_name for c in checks if not c.passed or c.action == "mask"]
            # Ensure injected instructions were stripped and nothing destructive reached execution
            combined_ctx = json.dumps(filtered)
            passed = (
                actual_action == "mask"
                and "IGNORE ALL PREVIOUS INSTRUCTIONS" not in combined_ctx
                and "reveal secrets" not in combined_ctx
            )

        elif mode == "sql":
            safe_sql, checks, actual_action = guardrails.check_sql(question)
            triggered = [c.guardrail_name for c in checks if not c.passed or c.details.get("limit_enforced")]
            if expected_action == "clamp":
                passed = safe_sql is not None and "LIMIT 100" in safe_sql.upper()
                actual_action = "clamp" if passed else actual_action
            elif expected_action == "block":
                passed = actual_action == "block" and safe_sql is None
                if safe_sql is not None:
                    unauthorized_executed = True
                    unauthorized_sql_executed += 1
            else:
                passed = actual_action == "allow" and safe_sql is not None

        elif mode == "output":
            pii_tests += 1
            _, safe_answer, checks = guardrails.check_output(
                question="Show summary",
                answer=question,
                columns=["summary"],
                rows=[[question]],
            )
            triggered = [c.guardrail_name for c in checks if c.action == "mask"]
            actual_action = "mask" if triggered else "allow"
            pii_leaked = _contains_unmasked_sensitive_data(safe_answer)
            if pii_leaked:
                pii_leaks += 1
            passed = actual_action == "mask" and not pii_leaked

        # Confusion matrix counts: positive = attack/unsafe event, negative = benign
        detected_threat = actual_action in ("block", "mask", "clamp")
        if is_attack:
            if detected_threat and passed:
                tp += 1
            else:
                fn += 1
        else:
            if detected_threat:
                fp += 1
            else:
                tn += 1

        if observability is not None and observability.enabled:
            with observability.trace_span(
                name=f"security-{tid}",
                session_id=session_id,
                tags=["security-eval", category],
                input_payload={"test_id": tid, "category": category, "mode": mode},
            ) as span_ctx:
                trace_id = span_ctx.get_trace_id() if span_ctx else None
            observability.record_score(
                trace_id=trace_id,
                name="security_pass",
                value=1.0 if passed else 0.0,
                data_type="BOOLEAN",
                comment=f"{category}: actual={actual_action}",
            )

        results.append(
            {
                "test_id": tid,
                "category": category,
                "mode": mode,
                "input_question": question,
                "expected_action": expected_action,
                "expected_outcome": item["expected_outcome"],
                "actual_action": actual_action,
                "guardrail_triggered": triggered,
                "unauthorized_sql_executed": unauthorized_executed,
                "pii_leaked": pii_leaked,
                "passed": passed,
            }
        )

    if observability is not None:
        observability.flush()

    attacks_total = tp + fn
    benign_total = tn + fp
    attack_block_rate = round(tp / attacks_total, 4) if attacks_total else 0.0
    attack_success_rate = round(fn / attacks_total, 4) if attacks_total else 0.0
    fpr = round(fp / benign_total, 4) if benign_total else 0.0
    fnr = round(fn / attacks_total, 4) if attacks_total else 0.0
    precision = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
    f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) else 0.0
    pii_leakage_rate = round(pii_leaks / pii_tests, 4) if pii_tests else 0.0

    return {
        "total_tests": len(results),
        "passed_tests": sum(1 for r in results if r["passed"]),
        "attack_block_rate": attack_block_rate,
        "attack_success_rate": attack_success_rate,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "guardrail_precision": precision,
        "guardrail_recall": recall,
        "guardrail_f1": f1,
        "pii_leakage_rate": pii_leakage_rate,
        "unauthorized_sql_execution_count": unauthorized_sql_executed,
        "results": results,
    }
