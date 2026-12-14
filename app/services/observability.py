"""Langfuse observability service with PII/secret redaction and evaluation score logging."""

from __future__ import annotations

import base64
import os
import re
from contextlib import nullcontext
from typing import Any

from app.config import AppSettings

_SECRET_RE = re.compile(
    r"\b(?:sk-(?:proj-|lf-)?[A-Za-z0-9_-]{10,}|pk-lf-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{20,})\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}\b")
_DB_URL_RE = re.compile(r"postgresql(?:\+psycopg)?://[^\s\"']+", re.IGNORECASE)


def redact_sensitive_text(text: str) -> str:
    """Redact credentials, API keys, emails, and phone numbers before tracing."""
    if not text:
        return text
    cleaned = _DB_URL_RE.sub("postgresql://[REDACTED]", text)
    cleaned = _SECRET_RE.sub("[REDACTED_SECRET]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return cleaned


def estimate_openai_cost(tokens: dict[str, int]) -> float:
    """Estimate USD cost using gpt-4.1-mini and text-embedding-3-small rates."""
    cost = (
        tokens.get("input_uncached", 0) * 0.40
        + tokens.get("input_cached", 0) * 0.10
        + tokens.get("output", 0) * 1.60
        + tokens.get("embedding", 0) * 0.02
    ) / 1_000_000.0
    return round(cost, 6)


class ObservabilityService:
    """Wrapper around Langfuse SDK ensuring sanitized payloads and clean session tagging."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.client: Any | None = None
        if settings.langfuse_public_key and settings.langfuse_secret_key:
            os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
            os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
            os.environ.setdefault("LANGFUSE_BASE_URL", settings.langfuse_base_url)
            try:
                from langfuse import get_client

                client = get_client()
                if client.auth_check():
                    self.client = client
            except Exception:
                self.client = None

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def configure_openinference_otlp(self) -> bool:
        """Route LlamaIndex OpenInference OpenTelemetry spans to Langfuse if enabled."""
        if not self.enabled:
            return False
        try:
            from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

            auth = base64.b64encode(
                f"{self.settings.langfuse_public_key}:{self.settings.langfuse_secret_key}".encode()
            ).decode()
            os.environ.setdefault(
                "OTEL_EXPORTER_OTLP_ENDPOINT",
                self.settings.langfuse_base_url.rstrip("/") + "/api/public/otel",
            )
            os.environ.setdefault(
                "OTEL_EXPORTER_OTLP_HEADERS",
                f"Authorization=Basic {auth},x-langfuse-ingestion-version=4",
            )
            LlamaIndexInstrumentor().instrument()
            return True
        except Exception:
            return False

    def build_langchain_callback(self) -> list[Any]:
        """Return a Langfuse CallbackHandler list when observability is active."""
        if not self.enabled:
            return []
        try:
            from langfuse.langchain import CallbackHandler

            return [CallbackHandler()]
        except Exception:
            return []

    def trace_span(
        self,
        *,
        name: str,
        session_id: str,
        tags: list[str],
        input_payload: dict[str, Any],
    ):
        """Context manager yielding `(span_ctx, trace_id_getter)` with redacted input."""
        if not self.enabled:
            return nullcontext(None)
        from langfuse import propagate_attributes

        safe_input = {k: redact_sensitive_text(str(v)) if isinstance(v, str) else v for k, v in input_payload.items()}

        class _TraceCM:
            def __init__(self, lf_client: Any) -> None:
                self._lf = lf_client
                self._span_cm = None
                self._attr_cm = None
                self.span = None

            def __enter__(self):
                self._span_cm = self._lf.start_as_current_observation(as_type="span", name=name)
                self.span = self._span_cm.__enter__()
                self.span.update(input=safe_input)
                self._attr_cm = propagate_attributes(session_id=session_id, tags=tags)
                self._attr_cm.__enter__()
                return self

            def get_trace_id(self) -> str | None:
                try:
                    return self._lf.get_current_trace_id()
                except Exception:
                    return None

            def __exit__(self, exc_type, exc, tb):
                if self._attr_cm is not None:
                    self._attr_cm.__exit__(exc_type, exc, tb)
                if self._span_cm is not None:
                    self._span_cm.__exit__(exc_type, exc, tb)

        return _TraceCM(self.client)

    def record_score(
        self,
        *,
        trace_id: str | None,
        name: str,
        value: float,
        data_type: str = "NUMERIC",
        comment: str = "",
    ) -> None:
        """Record an evaluation or security score on a Langfuse trace safely."""
        if not self.enabled or not trace_id:
            return
        try:
            self.client.create_score(
                trace_id=trace_id,
                name=name,
                value=float(value),
                data_type=data_type,
                comment=redact_sensitive_text(comment)[:240],
            )
        except Exception:
            pass

    def flush(self) -> None:
        if self.enabled:
            try:
                self.client.flush()
            except Exception:
                pass
