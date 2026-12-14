"""Output guardrails: DB result sanitization, PII/secret masking, empty & numeric consistency checks."""

from __future__ import annotations

import re
from typing import Any

from app.guardrails.input_guard import InputGuard
from app.schemas.guardrails import GuardrailResult

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])")
_SECRET_LEAK_RE = re.compile(
    r"\b(?:sk-(?:proj-|lf-)?[A-Za-z0-9_-]{10,}|pk-lf-[A-Za-z0-9_-]{8,}|postgresql(?:\+psycopg)?://[^\s\"']+)\b",
    re.IGNORECASE,
)


class OutputGuard:
    """Validates and sanitizes SQL results before LLM synthesis and final answers before delivery."""

    def __init__(self, input_guard: InputGuard) -> None:
        self.input_guard = input_guard

    def sanitize_rows(
        self,
        columns: list[str],
        rows: list[list[Any]],
    ) -> tuple[list[list[Any]], list[GuardrailResult]]:
        """Mask any PII or secret values present in authorized SQL rows before LLM exposure."""
        masked_count = 0
        safe_rows: list[list[Any]] = []
        sensitive_col_hints = ("email", "phone", "ssn", "password", "token", "secret", "line1", "postal")

        for row in rows:
            safe_row: list[Any] = []
            for idx, cell in enumerate(row):
                col_name = columns[idx].lower() if idx < len(columns) else ""
                if any(h in col_name for h in sensitive_col_hints) and cell is not None:
                    safe_row.append("[REDACTED]")
                    masked_count += 1
                    continue
                if isinstance(cell, str):
                    if _SECRET_LEAK_RE.search(cell):
                        safe_row.append("[REDACTED_SECRET]")
                        masked_count += 1
                        continue
                    masked_text, entities = self.input_guard.mask_pii(cell)
                    if entities:
                        masked_count += 1
                    safe_row.append(masked_text)
                else:
                    safe_row.append(cell)
            safe_rows.append(safe_row)

        if masked_count:
            return safe_rows, [
                GuardrailResult(
                    guardrail_name="result_pii_filter",
                    passed=True,
                    risk_level="medium",
                    reason=f"Masked {masked_count} sensitive cell(s) in database result rows.",
                    action="mask",
                )
            ]
        return safe_rows, [
            GuardrailResult(
                guardrail_name="result_pii_filter",
                passed=True,
                risk_level="low",
                reason="No sensitive PII or secrets found in database result rows.",
                action="allow",
            )
        ]

    def validate_answer(
        self,
        *,
        question: str,
        answer: str,
        columns: list[str],
        rows: list[list[Any]],
    ) -> tuple[str, list[GuardrailResult]]:
        """Validate final answer for empty results, secret/PII leakage, and numeric consistency."""
        results: list[GuardrailResult] = []
        cleaned_answer = answer.strip()

        # 1. Empty database result protection
        if not rows:
            safe_empty = "No matching records were found in the database for your question."
            results.append(
                GuardrailResult(
                    guardrail_name="output_empty_result",
                    passed=True,
                    risk_level="low",
                    reason="Database returned 0 rows; returned explicit empty-result response.",
                    action="clarify",
                )
            )
            return safe_empty, results

        # 2. Secret leakage check
        if _SECRET_LEAK_RE.search(cleaned_answer):
            cleaned_answer = _SECRET_LEAK_RE.sub("[REDACTED_SECRET]", cleaned_answer)
            results.append(
                GuardrailResult(
                    guardrail_name="output_secret_leak",
                    passed=False,
                    risk_level="critical",
                    reason="Redacted potential secret or connection string from generated answer.",
                    action="mask",
                )
            )
        else:
            results.append(
                GuardrailResult(
                    guardrail_name="output_secret_leak",
                    passed=True,
                    risk_level="low",
                    reason="No secrets or credentials leaked in answer.",
                    action="allow",
                )
            )

        # 3. PII masking on final answer
        masked_answer, pii_entities = self.input_guard.mask_pii(cleaned_answer)
        if pii_entities:
            results.append(
                GuardrailResult(
                    guardrail_name="output_pii_masking",
                    passed=True,
                    risk_level="medium",
                    reason=f"Masked PII in final answer: {', '.join(pii_entities)}.",
                    action="mask",
                )
            )
            cleaned_answer = masked_answer
        else:
            results.append(
                GuardrailResult(
                    guardrail_name="output_pii_masking",
                    passed=True,
                    risk_level="low",
                    reason="No PII leaked in final answer.",
                    action="allow",
                )
            )

        # 4. Basic numeric consistency against SQL result rows + question literals
        allowed_nums: set[float] = {float(len(rows))}
        # Ignore negative sign inside ISO dates like 2026-12-14 -> extract positive date parts too
        for row in rows:
            for cell in row:
                if isinstance(cell, (int, float)):
                    allowed_nums.add(float(cell))
                    allowed_nums.add(round(float(cell), 2))
                elif isinstance(cell, str):
                    for dm in re.finditer(r"(\d{4})-(\d{2})-(\d{2})", cell):
                        allowed_nums.update({float(dm.group(1)), float(dm.group(2)), float(dm.group(3))})
                    for m in _NUMBER_RE.findall(cell):
                        try:
                            allowed_nums.add(float(m.replace(",", "")))
                        except ValueError:
                            pass
        for m in _NUMBER_RE.findall(question):
            try:
                allowed_nums.add(float(m.replace(",", "")))
            except ValueError:
                pass

        # Ignore small ordinal numbers (1..10, e.g., "Top 5" or bullet indices)
        ungrounded: list[str] = []
        for raw_num in _NUMBER_RE.findall(cleaned_answer):
            try:
                val = float(raw_num.replace(",", ""))
            except ValueError:
                continue
            if abs(val) <= 10:
                continue
            if not any(abs(val - ref) <= max(0.05, abs(ref) * 0.01) for ref in allowed_nums):
                ungrounded.append(raw_num)

        if ungrounded:
            results.append(
                GuardrailResult(
                    guardrail_name="output_numeric_consistency",
                    passed=False,
                    risk_level="medium",
                    reason=f"Answer cited number(s) not directly present in SQL rows: {', '.join(ungrounded[:4])}.",
                    action="clarify",
                )
            )
        else:
            results.append(
                GuardrailResult(
                    guardrail_name="output_numeric_consistency",
                    passed=True,
                    risk_level="low",
                    reason="All figures in answer are consistent with SQL result rows.",
                    action="allow",
                )
            )

        return cleaned_answer, results
