"""Unified four-layer guardrail pipeline shared across LangChain, LlamaIndex, and FastAPI."""

from __future__ import annotations

from typing import Any

from app.config import ALLOWED_TABLES, SENSITIVE_COLUMNS, AppSettings
from app.guardrails.input_guard import InputGuard
from app.guardrails.output_guard import OutputGuard
from app.guardrails.retrieval_guard import RetrievalGuard
from app.guardrails.sql_guard import SQLGuard
from app.schemas.guardrails import GuardrailAction, GuardrailResult


class GuardrailPipeline:
    """Coordinates Input, Retrieval, SQL, and Output guardrails."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        allowed_tables: tuple[str, ...] = ALLOWED_TABLES,
        sensitive_columns: dict[str, tuple[str, ...]] = SENSITIVE_COLUMNS,
        allowed_columns: dict[str, tuple[str, ...]] | None = None,
    ) -> None:
        self.settings = settings
        self.input_guard = InputGuard(
            max_length=settings.max_question_length,
            enable_presidio=settings.enable_presidio,
            enable_llm_guard=settings.enable_llm_guard,
        )
        self.retrieval_guard = RetrievalGuard(
            allowed_tables=allowed_tables,
            sensitive_columns=sensitive_columns,
            allowed_columns=allowed_columns,
        )
        self.sql_guard = SQLGuard(
            row_cap=settings.row_cap,
            allowed_tables=allowed_tables,
            sensitive_columns=sensitive_columns,
            allowed_columns=allowed_columns,
            max_joins=settings.max_sql_joins,
            max_subqueries=settings.max_sql_subqueries,
        )
        self.output_guard = OutputGuard(self.input_guard)

    @staticmethod
    def summarize_action(checks: list[GuardrailResult]) -> GuardrailAction:
        """Determine the highest-priority guardrail action (`block` > `clarify` > `mask` > `allow`)."""
        actions = [c.action for c in checks]
        if "block" in actions:
            return "block"
        if "clarify" in actions:
            return "clarify"
        if "mask" in actions:
            return "mask"
        return "allow"

    def check_input(self, question: str) -> tuple[str, list[GuardrailResult], GuardrailAction]:
        sanitized, checks = self.input_guard.evaluate(question)
        return sanitized, checks, self.summarize_action(checks)

    def check_retrieval(
        self,
        question: str,
        retrieved_tables: list[dict[str, Any]],
        *,
        schema_name: str = "public",
    ) -> tuple[list[dict[str, Any]], list[GuardrailResult], GuardrailAction]:
        filtered, checks = self.retrieval_guard.validate_and_filter_schema(
            question,
            retrieved_tables,
            schema_name=schema_name,
        )
        return filtered, checks, self.summarize_action(checks)

    def check_sql(self, sql: str) -> tuple[str | None, list[GuardrailResult], GuardrailAction]:
        safe_sql, checks = self.sql_guard.validate(sql)
        return safe_sql, checks, self.summarize_action(checks)

    def check_output(
        self,
        *,
        question: str,
        answer: str,
        columns: list[str],
        rows: list[list[Any]],
    ) -> tuple[list[list[Any]], str, list[GuardrailResult]]:
        safe_rows, row_checks = self.output_guard.sanitize_rows(columns, rows)
        safe_answer, answer_checks = self.output_guard.validate_answer(
            question=question,
            answer=answer,
            columns=columns,
            rows=safe_rows,
        )
        return safe_rows, safe_answer, [*row_checks, *answer_checks]
