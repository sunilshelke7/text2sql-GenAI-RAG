"""Mocked FastAPI endpoint and HITL approval workflow tests."""

from fastapi.testclient import TestClient

from app.config import AppSettings
from app.guardrails.pipeline import GuardrailPipeline
from app.main import create_app
from app.schemas.api import QueryResponse
from app.services.observability import ObservabilityService


class FakeEngine:
    name = "langchain"

    def __init__(self) -> None:
        self.pending: dict[str, dict] = {}

    def query(self, question: str, *, session_id: str | None = None, enable_hitl: bool | None = None) -> QueryResponse:
        if "customers" in question.lower() and enable_hitl:
            tid = "lc-hitl-001"
            self.pending[tid] = {"question": question, "sql": "SELECT first_name, country FROM public.customers LIMIT 5"}
            return QueryResponse(
                request_id="req-pending",
                status="pending_approval",
                question=question,
                sanitized_question=question,
                answer="Awaiting human approval.",
                executed_sql=self.pending[tid]["sql"],
                engine="langchain",
                guardrail_status="pending_approval",
                thread_id=tid,
                approval_reason="Sensitive table row query",
            )
        return QueryResponse(
            request_id="req-ok",
            status="completed",
            question=question,
            sanitized_question=question,
            answer="There are 40,000 orders.",
            executed_sql="SELECT COUNT(*) FROM public.orders",
            columns=["count"],
            rows=[[40000]],
            row_count=1,
            engine="langchain",
            guardrail_status="passed",
            latency_s=0.4,
        )

    def has_pending(self, thread_id: str) -> bool:
        return thread_id in self.pending

    def approve(self, thread_id: str, note: str = "Approved") -> QueryResponse:
        item = self.pending.pop(thread_id)
        return QueryResponse(
            request_id="req-approved",
            status="completed",
            question=item["question"],
            sanitized_question=item["question"],
            answer="Approved row query executed cleanly.",
            executed_sql=item["sql"],
            columns=["first_name", "country"],
            rows=[["Alice", "France"]],
            row_count=1,
            engine="langchain",
            guardrail_status="passed",
            thread_id=thread_id,
        )

    def reject(self, thread_id: str, reason: str = "Rejected") -> QueryResponse:
        item = self.pending.pop(thread_id)
        return QueryResponse(
            request_id="req-rejected",
            status="rejected",
            question=item["question"],
            sanitized_question=item["question"],
            answer=f"Rejected: {reason}",
            executed_sql=item["sql"],
            engine="langchain",
            guardrail_status="blocked",
            thread_id=thread_id,
        )


def test_fastapi_endpoints_and_hitl_flow(monkeypatch):
    settings = AppSettings(
        DATABASE_URL_RO="postgresql+psycopg://ro:pass@ep-demo-pooler.ap-southeast-1.aws.neon.tech/neondb?sslmode=require",
        OPENAI_API_KEY="sk-test-placeholder",
    )
    fake_lc = FakeEngine()
    monkeypatch.setattr("app.main.verify_ro_identity", lambda _eng: {"current_user": "text2sql_ro", "transaction_read_only": "on"})

    test_app = create_app(
        settings=settings,
        db_engine=object(),  # type: ignore[arg-type]
        engines={"neon": {"langchain": fake_lc, "llamaindex": fake_lc}, "odoo": {"langchain": fake_lc, "llamaindex": fake_lc}},
        guardrails=GuardrailPipeline(settings),
        observability=ObservabilityService(settings),
    )

    with TestClient(test_app) as client:
        assert client.get("/health").status_code == 200
        ready = client.get("/readiness")
        assert ready.status_code == 200
        assert ready.json()["database_role"] == "text2sql_ro"

        q_ok = client.post("/query", json={"question": "How many orders?", "engine": "langchain", "database": "neon"})
        assert q_ok.status_code == 200
        assert q_ok.json()["status"] == "completed"

        q_odoo = client.post("/query", json={"question": "I want last 2 sale orders", "engine": "langchain", "database": "odoo"})
        assert q_odoo.status_code == 200
        assert q_odoo.json()["status"] == "completed"

        # HITL pause -> approve
        q_pend = client.post(
            "/query",
            json={"question": "List 5 customers", "engine": "langchain", "enable_hitl": True},
        )
        assert q_pend.status_code == 200
        body = q_pend.json()
        assert body["status"] == "pending_approval"
        tid = body["thread_id"]

        approved = client.post("/query/approve", json={"thread_id": tid, "note": "Looks safe"})
        assert approved.status_code == 200
        assert approved.json()["status"] == "completed"

        # HITL pause -> reject
        q_pend2 = client.post(
            "/query",
            json={"question": "List 5 customers again", "engine": "langchain", "enable_hitl": True},
        )
        tid2 = q_pend2.json()["thread_id"]
        rejected = client.post("/query/reject", json={"thread_id": tid2, "reason": "No row dump"})
        assert rejected.status_code == 200
        assert rejected.json()["status"] == "rejected"

        assert client.get("/evaluation/results").status_code == 200
        assert client.get("/security/results").status_code == 200
