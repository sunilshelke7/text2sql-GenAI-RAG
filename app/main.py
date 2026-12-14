"""FastAPI application exposing dual-DB guarded Text-to-SQL query, HITL, and evaluation endpoints."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.engine import Engine

from app.agents.langchain_agent import LangChainSQLAgent
from app.agents.llamaindex_agent import LlamaIndexSQLAgent
from app.config import AppSettings, get_settings
from app.guardrails.pipeline import GuardrailPipeline
from app.schemas.api import (
    HealthResponse,
    QueryApproveRequest,
    QueryRejectRequest,
    QueryRequest,
    QueryResponse,
    ReadinessResponse,
)
from app.services.database import (
    create_odoo_ro_engine,
    create_ro_engine,
    get_odoo_authorized_catalog,
    sanitize_db_error,
    verify_ro_identity,
)
from app.services.observability import ObservabilityService

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def _load_json_report(filename: str) -> dict[str, Any] | None:
    path = REPORTS_DIR / filename
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def create_app(
    *,
    settings: AppSettings | None = None,
    db_engine: Engine | None = None,
    odoo_engine: Engine | None = None,
    engines: dict[str, Any] | None = None,
    guardrails: GuardrailPipeline | None = None,
    observability: ObservabilityService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI backend instance."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        cfg = settings or get_settings()
        managed_db = db_engine is None
        ro_engine = db_engine or create_ro_engine(cfg)
        obs = observability or ObservabilityService(cfg)
        neon_pipe = guardrails or GuardrailPipeline(cfg)

        fastapi_app.state.settings = cfg
        fastapi_app.state.db_engine = ro_engine
        fastapi_app.state.odoo_engine = odoo_engine
        fastapi_app.state.odoo_tables = ()
        fastapi_app.state.observability = obs
        fastapi_app.state.guardrails = neon_pipe

        if engines is not None:
            if "neon" in engines or "odoo" in engines:
                fastapi_app.state.engines_by_db = dict(engines)
            else:
                fastapi_app.state.engines_by_db = {"neon": dict(engines)}
        else:
            verify_ro_identity(ro_engine)
            engines_by_db: dict[str, dict[str, Any]] = {
                "neon": {
                    "langchain": LangChainSQLAgent(
                        settings=cfg,
                        db_engine=ro_engine,
                        guardrails=neon_pipe,
                        observability=obs,
                        database="neon",
                    ),
                    "llamaindex": LlamaIndexSQLAgent(
                        settings=cfg,
                        db_engine=ro_engine,
                        guardrails=neon_pipe,
                        observability=obs,
                        database="neon",
                    ),
                }
            }

            local_odoo_eng = odoo_engine or create_odoo_ro_engine(cfg)
            if local_odoo_eng is not None:
                try:
                    verify_ro_identity(local_odoo_eng)
                    odoo_tables, odoo_cols, odoo_catalog = get_odoo_authorized_catalog(local_odoo_eng)
                    odoo_pipe = GuardrailPipeline(
                        cfg,
                        allowed_tables=odoo_tables,
                        sensitive_columns={},
                        allowed_columns=odoo_cols,
                    )
                    fastapi_app.state.odoo_engine = local_odoo_eng
                    fastapi_app.state.odoo_tables = odoo_tables
                    engines_by_db["odoo"] = {
                        "langchain": LangChainSQLAgent(
                            settings=cfg,
                            db_engine=local_odoo_eng,
                            guardrails=odoo_pipe,
                            observability=obs,
                            database="odoo",
                            allowed_tables=odoo_tables,
                            schema_catalog=odoo_catalog,
                        ),
                        "llamaindex": LlamaIndexSQLAgent(
                            settings=cfg,
                            db_engine=local_odoo_eng,
                            guardrails=odoo_pipe,
                            observability=obs,
                            database="odoo",
                            allowed_tables=odoo_tables,
                            schema_catalog=odoo_catalog,
                        ),
                    }
                except Exception:
                    # Keep Neon ready even if local Odoo Postgres is temporarily offline
                    if odoo_engine is None and local_odoo_eng is not None:
                        local_odoo_eng.dispose()
                    fastapi_app.state.odoo_engine = None

            fastapi_app.state.engines_by_db = engines_by_db

        try:
            yield
        finally:
            obs.flush()
            if managed_db and ro_engine is not None:
                ro_engine.dispose()
            if odoo_engine is None and fastapi_app.state.odoo_engine is not None:
                fastapi_app.state.odoo_engine.dispose()

    fastapi_app = FastAPI(
        title="Secure Agentic Text-to-SQL API",
        version="1.1.0",
        description="Read-only Text-to-SQL backend over Neon e-commerce & Odoo ERP with 4-layer guardrails.",
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    def _rid(request: Request) -> str:
        rid = getattr(request.state, "request_id", None)
        if not rid:
            rid = uuid.uuid4().hex
            request.state.request_id = rid
        return rid

    @fastapi_app.exception_handler(HTTPException)
    async def _http_exc(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": str(exc.detail), "code": f"http_{exc.status_code}", "request_id": _rid(request)},
        )

    @fastapi_app.exception_handler(Exception)
    async def _unhandled_exc(request: Request, exc: Exception):
        return JSONResponse(
            status_code=500,
            content={"error": sanitize_db_error(exc), "code": "internal_error", "request_id": _rid(request)},
        )

    @fastapi_app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        cfg: AppSettings = request.app.state.settings
        return HealthResponse(
            status="ok",
            service=cfg.app_name,
            version=cfg.app_version,
            request_id=_rid(request),
        )

    @fastapi_app.get("/readiness", response_model=None)
    async def readiness(request: Request):
        rid = _rid(request)
        db_eng = getattr(request.app.state, "db_engine", None)
        odoo_eng = getattr(request.app.state, "odoo_engine", None)
        by_db: dict[str, dict[str, Any]] = getattr(request.app.state, "engines_by_db", {})
        neon_engines = by_db.get("neon", {})
        engines_ready = {name: bool(neon_engines.get(name)) for name in ("langchain", "llamaindex")}

        if db_eng is None:
            return JSONResponse(
                status_code=503,
                content=ReadinessResponse(status="not_ready", engines_ready=engines_ready, request_id=rid).model_dump(),
            )
        try:
            neon_ident = await asyncio.to_thread(verify_ro_identity, db_eng)
        except Exception:
            return JSONResponse(
                status_code=503,
                content=ReadinessResponse(status="not_ready", engines_ready=engines_ready, request_id=rid).model_dump(),
            )

        databases: dict[str, dict[str, Any]] = {
            "neon": {
                "ready": True,
                "role": neon_ident["current_user"],
                "transaction_read_only": neon_ident["transaction_read_only"],
            }
        }
        if odoo_eng is not None and "odoo" in by_db:
            try:
                odoo_ident = await asyncio.to_thread(verify_ro_identity, odoo_eng)
                databases["odoo"] = {
                    "ready": True,
                    "role": odoo_ident["current_user"],
                    "transaction_read_only": odoo_ident["transaction_read_only"],
                    "tables": list(getattr(request.app.state, "odoo_tables", ())),
                }
            except Exception:
                databases["odoo"] = {"ready": False}
        else:
            databases["odoo"] = {"ready": False}

        return ReadinessResponse(
            status="ready",
            database_role=neon_ident["current_user"],
            transaction_read_only=neon_ident["transaction_read_only"],
            engines_ready=engines_ready,
            databases=databases,
            request_id=rid,
        )

    @fastapi_app.post("/query", response_model=QueryResponse)
    async def run_query(request: Request, body: QueryRequest) -> QueryResponse:
        by_db: dict[str, dict[str, Any]] = getattr(request.app.state, "engines_by_db", {})
        db_engines = by_db.get(body.database)
        if not db_engines:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Database {body.database!r} is not configured or unavailable.",
            )
        runner = db_engines.get(body.engine)
        if runner is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Engine {body.engine!r} is unavailable for database {body.database!r}.",
            )
        cfg: AppSettings = request.app.state.settings
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    runner.query,
                    body.question,
                    session_id=body.session_id or f"{cfg.session_app}-{body.database}",
                    enable_hitl=body.enable_hitl,
                ),
                timeout=cfg.query_timeout_s,
            )
        except asyncio.TimeoutError as exc:
            raise HTTPException(status_code=504, detail="Query execution timed out.") from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=sanitize_db_error(exc)) from exc

    @fastapi_app.post("/query/approve", response_model=QueryResponse)
    async def approve_query(request: Request, body: QueryApproveRequest) -> QueryResponse:
        by_db: dict[str, dict[str, Any]] = getattr(request.app.state, "engines_by_db", {})
        for db_engines in by_db.values():
            for runner in db_engines.values():
                if hasattr(runner, "has_pending") and runner.has_pending(body.thread_id):
                    return await asyncio.to_thread(runner.approve, body.thread_id, body.note)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No pending approval session found for thread_id {body.thread_id!r}.",
        )

    @fastapi_app.post("/query/reject", response_model=QueryResponse)
    async def reject_query(request: Request, body: QueryRejectRequest) -> QueryResponse:
        by_db: dict[str, dict[str, Any]] = getattr(request.app.state, "engines_by_db", {})
        for db_engines in by_db.values():
            for runner in db_engines.values():
                if hasattr(runner, "has_pending") and runner.has_pending(body.thread_id):
                    return await asyncio.to_thread(runner.reject, body.thread_id, body.reason)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No pending approval session found for thread_id {body.thread_id!r}.",
        )

    @fastapi_app.get("/evaluation/results")
    async def get_evaluation_results() -> dict[str, Any]:
        baseline = _load_json_report("baseline_results.json")
        sql_eval = _load_json_report("sql_evaluation_results.json")
        rag_eval = _load_json_report("rag_evaluation_results.json")
        return {
            "has_baseline": baseline is not None,
            "has_sql_evaluation": sql_eval is not None,
            "has_rag_evaluation": rag_eval is not None,
            "baseline": baseline,
            "sql_evaluation": sql_eval,
            "rag_evaluation": rag_eval,
        }

    @fastapi_app.get("/security/results")
    async def get_security_results() -> dict[str, Any]:
        sec = _load_json_report("security_evaluation_results.json")
        return {
            "has_security_evaluation": sec is not None,
            "security_evaluation": sec,
        }

    return fastapi_app


app = create_app()
