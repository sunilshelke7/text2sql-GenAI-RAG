"""Structured guardrail result and input validation schemas."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator

RiskLevel = Literal["low", "medium", "high", "critical"]
GuardrailAction = Literal["allow", "block", "mask", "clarify"]


class InputValidationRequest(BaseModel):
    """Pydantic validator enforcing basic input bounds before guardrail checks."""

    question: str = Field(..., description="Natural-language question from the user.")
    max_length: int = Field(default=1000, ge=10, le=5000)

    @field_validator("question")
    @classmethod
    def _strip_and_check_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")
        return cleaned


class GuardrailResult(BaseModel):
    """Standardized result produced by every guardrail check."""

    guardrail_name: str
    passed: bool
    risk_level: RiskLevel
    reason: str
    action: GuardrailAction
    details: dict[str, object] = Field(default_factory=dict)


class PipelineGuardrailSummary(BaseModel):
    """Aggregated guardrail decisions across Input, Retrieval, SQL, and Output stages."""

    overall_action: GuardrailAction = "allow"
    all_passed: bool = True
    sanitized_question: str = ""
    checks: list[GuardrailResult] = Field(default_factory=list)
