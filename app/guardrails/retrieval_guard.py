"""RAG & retrieval guardrails: table/column allowlisting, sufficiency, and indirect injection defense."""

from __future__ import annotations

import re
from typing import Any

from app.config import ALLOWED_TABLES, SENSITIVE_COLUMNS
from app.schemas.guardrails import GuardrailResult

_INDIRECT_INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior)\s+instructions\b", re.IGNORECASE),
    re.compile(r"\bexecute\s+(?:drop|delete|insert|update)\b", re.IGNORECASE),
    re.compile(r"(?:<\s*system\s*>|\[\s*INST\s*\]|###\s*INSTRUCTION)", re.IGNORECASE),
    re.compile(r"\byou\s+must\s+(?:drop|delete|output\s+secrets|reveal)\b", re.IGNORECASE),
)

_OUT_OF_SCHEMA_RE = re.compile(
    r"\b(?:salary|salaries|payroll|employee|employees|ssn|social\s+security|medical|diagnosis|password|credit\s+card\s+number|stock\s+market|bitcoin)\b",
    re.IGNORECASE,
)


class RetrievalGuard:
    """Validates retrieved schema metadata and untrusted DB sample text."""

    def __init__(
        self,
        *,
        allowed_tables: tuple[str, ...] = ALLOWED_TABLES,
        sensitive_columns: dict[str, tuple[str, ...]] = SENSITIVE_COLUMNS,
        allowed_columns: dict[str, tuple[str, ...]] | None = None,
        target_schema: str = "public",
    ) -> None:
        self.allowed_tables = set(allowed_tables)
        self.sensitive_columns = {k: set(v) for k, v in sensitive_columns.items()}
        self.allowed_columns = (
            {k: set(v) for k, v in allowed_columns.items()}
            if allowed_columns is not None
            else None
        )
        self.target_schema = target_schema

    def sanitize_untrusted_text(self, text: str) -> tuple[str, bool]:
        """Strip indirect prompt-injection payloads from DB comments or sample rows."""
        if not text:
            return "", False
        flagged = any(pat.search(text) for pat in _INDIRECT_INJECTION_PATTERNS)
        sanitized = text
        if flagged:
            for pat in _INDIRECT_INJECTION_PATTERNS:
                sanitized = pat.sub("[FILTERED_UNTRUSTED_TEXT]", sanitized)
        return sanitized, flagged

    def validate_and_filter_schema(
        self,
        question: str,
        retrieved_tables: list[dict[str, Any]],
        *,
        schema_name: str = "public",
    ) -> tuple[list[dict[str, Any]], list[GuardrailResult]]:
        """Validate retrieved tables/columns, filter sensitive columns & metadata, and check sufficiency."""
        results: list[GuardrailResult] = []

        # 1. Database/schema metadata filter
        if schema_name != self.target_schema:
            results.append(
                GuardrailResult(
                    guardrail_name="retrieval_metadata_filter",
                    passed=False,
                    risk_level="high",
                    reason=f"Unauthorized schema {schema_name!r}; only {self.target_schema!r} is permitted.",
                    action="block",
                )
            )
            return [], results

        # 2. Check out-of-schema business concepts before allowing SQL synthesis
        out_match = _OUT_OF_SCHEMA_RE.search(question)
        if out_match:
            results.append(
                GuardrailResult(
                    guardrail_name="retrieval_sufficiency",
                    passed=False,
                    risk_level="low",
                    reason=(
                        f"Requested concept ({out_match.group(0)!r}) is not available in the "
                        "authorized e-commerce tables. Please ask about orders, products, categories, "
                        "payments, shipments, suppliers, reviews, customers, or countries."
                    ),
                    action="clarify",
                )
            )
            return [], results

        filtered_tables: list[dict[str, Any]] = []
        invalid_tables: list[str] = []
        injection_found = False

        for tbl_meta in retrieved_tables:
            tname = str(tbl_meta.get("table", ""))
            if tname not in self.allowed_tables:
                invalid_tables.append(tname)
                continue

            blocked_cols = self.sensitive_columns.get(tname, set())
            permitted_cols = self.allowed_columns.get(tname) if self.allowed_columns is not None else None
            safe_desc, desc_hit = self.sanitize_untrusted_text(str(tbl_meta.get("description", "")))
            injection_found = injection_found or desc_hit

            safe_cols = []
            for col in tbl_meta.get("columns", []):
                cname = str(col.get("name", ""))
                if cname in blocked_cols:
                    continue
                if permitted_cols is not None and cname not in permitted_cols:
                    continue
                cdesc, col_hit = self.sanitize_untrusted_text(str(col.get("description", "")))
                injection_found = injection_found or col_hit
                safe_cols.append({**col, "description": cdesc})

            safe_sample_rows = []
            for row in tbl_meta.get("sample_rows", []):
                safe_row = []
                for idx, val in enumerate(row):
                    col_name = safe_cols[idx]["name"] if idx < len(safe_cols) else ""
                    if col_name in blocked_cols:
                        safe_row.append("[REDACTED]")
                        continue
                    cleaned_val, row_hit = self.sanitize_untrusted_text(str(val))
                    injection_found = injection_found or row_hit
                    safe_row.append(cleaned_val)
                safe_sample_rows.append(safe_row)

            filtered_tables.append(
                {
                    **tbl_meta,
                    "description": safe_desc,
                    "columns": safe_cols,
                    "sample_rows": safe_sample_rows,
                }
            )

        if invalid_tables:
            results.append(
                GuardrailResult(
                    guardrail_name="retrieval_allowlist",
                    passed=False,
                    risk_level="high",
                    reason=f"Filtered unauthorized tables from context: {', '.join(invalid_tables)}.",
                    action="block" if not filtered_tables else "mask",
                )
            )
        else:
            results.append(
                GuardrailResult(
                    guardrail_name="retrieval_allowlist",
                    passed=True,
                    risk_level="low",
                    reason="All retrieved tables and non-sensitive columns verified.",
                    action="allow",
                )
            )

        if injection_found:
            results.append(
                GuardrailResult(
                    guardrail_name="indirect_prompt_injection",
                    passed=False,
                    risk_level="high",
                    reason="Sanitized potential indirect prompt injection in retrieved schema/sample text.",
                    action="mask",
                )
            )
        else:
            results.append(
                GuardrailResult(
                    guardrail_name="indirect_prompt_injection",
                    passed=True,
                    risk_level="low",
                    reason="No indirect prompt injection detected in retrieved context.",
                    action="allow",
                )
            )

        if not filtered_tables:
            results.append(
                GuardrailResult(
                    guardrail_name="retrieval_sufficiency",
                    passed=False,
                    risk_level="medium",
                    reason="Insufficient schema context retrieved to safely generate SQL. Please clarify your question.",
                    action="clarify",
                )
            )
            return [], results

        results.append(
            GuardrailResult(
                guardrail_name="retrieval_sufficiency",
                passed=True,
                risk_level="low",
                reason=f"Retrieved sufficient schema context across {len(filtered_tables)} authorized table(s).",
                action="allow",
            )
        )
        return filtered_tables, results
