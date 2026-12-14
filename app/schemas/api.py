"""FastAPI request and response Pydantic schemas."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

from app.schemas.guardrails import GuardrailResult

EngineName = Literal["langchain", "llamaindex"]
DatabaseName = Literal["neon", "odoo"]
QueryStatus = Literal["completed", "pending_approval", "blocked", "clarify", "rejected", "error"]


class QueryRequest(BaseModel):
    """Request payload for POST /query."""

    question: str = Field(..., min_length=1, max_length=2000)
    engine: EngineName = "langchain"
    database: DatabaseName = "neon"
    session_id: str | None = Field(default=None, max_length=120)
    enable_hitl: bool | None = Field(
        default=None,
        description="Optional override for manual approval checks on sensitive read-only queries.",
    )


class QueryApproveRequest(BaseModel):
    """Request payload for POST /query/approve."""

    thread_id: str = Field(..., min_length=1, max_length=120)
    note: str = Field(default="Approved by reviewer", max_length=300)


class QueryRejectRequest(BaseModel):
    """Request payload for POST /query/reject."""

    thread_id: str = Field(..., min_length=1, max_length=120)
    reason: str = Field(default="Rejected by reviewer", max_length=300)


class QueryResponse(BaseModel):
    """Standardized Text-to-SQL response returned to API clients and Streamlit."""

    request_id: str
    status: QueryStatus
    question: str
    sanitized_question: str
    answer: str
    executed_sql: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    engine: EngineName
    database: DatabaseName = "neon"
    guardrail_status: Literal["passed", "masked", "clarify", "blocked", "pending_approval"]
    guardrails: list[GuardrailResult] = Field(default_factory=list)
    latency_s: float = 0.0
    db_latency_s: float = 0.0
    llm_latency_s: float = 0.0
    tokens: dict[str, int] = Field(default_factory=dict)
    estimated_cost_usd: float = 0.0
    trace_id: str | None = None
    thread_id: str | None = None
    approval_reason: str | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    """Response for GET /health."""

    status: str
    service: str
    version: str
    request_id: str


class ReadinessResponse(BaseModel):
    """Response for GET /readiness."""

    status: str
    database_role: str | None = None
    transaction_read_only: str | None = None
    engines_ready: dict[str, bool] = Field(default_factory=dict)
    databases: dict[str, dict[str, Any]] = Field(default_factory=dict)
    request_id: str
