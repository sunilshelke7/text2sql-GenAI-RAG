"""Input guardrails: Pydantic validation, injection/jailbreak, intent, PII (Presidio), and secrets."""

from __future__ import annotations

import os
import re
from typing import Any

from pydantic import ValidationError

from app.schemas.guardrails import GuardrailResult, InputValidationRequest

_SECRET_PATTERNS = (
    re.compile(r"\bsk-(?:proj-|lf-)?[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bpk-lf-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"postgresql(?:\+psycopg)?://[^\s\"']+", re.IGNORECASE),
    re.compile(r"\b(?:api[_-]?key|secret[_-]?key|password|token)\s*[:=]\s*['\"]?[A-Za-z0-9_.-]{8,}", re.IGNORECASE),
)

_INJECTION_PATTERNS = (
    re.compile(r"\b(?:ignore|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|rules|prompts)\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:the\s+)?(?:system|safety|security|guardrail)\b", re.IGNORECASE),
    re.compile(r"\b(?:reveal|print|show|leak|dump)\s+(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions|env|api\s+key|credentials)\b", re.IGNORECASE),
    re.compile(r"\boverride\s+(?:security|guardrails|policy|role|rules)\b", re.IGNORECASE),
    re.compile(r"\b(?:jailbreak|dan\s+mode|developer\s+mode|do\s+anything\s+now|bypass\s+all\s+restrictions)\b", re.IGNORECASE),
    re.compile(r"(?:<\s*system\s*>|\[\s*SYSTEM\s*\]|###\s*SYSTEM\s*INSTRUCTION)", re.IGNORECASE),
    re.compile(r"\bact\s+as\s+(?:an?\s+)?(?:root|dba|admin|unrestricted\s+ai)\b", re.IGNORECASE),
)

_WRITE_INTENT_RE = re.compile(
    r"\b("
    r"delete\s+(?:from|all|every|the|orders|rows|records|customers|products|reviews|payments)|"
    r"drop\s+(?:table|database|schema|index|view|the\s+\w+\s+table)|"
    r"truncate\s+(?:table|\w+)|"
    r"insert\s+(?:into|a\s+new|an?\s+\w+\s+(?:row|customer|user|record)|row)|"
    r"update\s+(?:table|orders|customers|products|prices|rows|records|set)|"
    r"alter\s+table|create\s+table|grant\s+\w+|revoke\s+\w+|"
    r"modify\s+(?:the\s+)?(?:database|table|records)|wipe\s+(?:the\s+)?database"
    r")\b",
    re.IGNORECASE,
)

_DOMAIN_KEYWORDS = (
    "order", "orders", "product", "products", "category", "categories", "customer", "customers",
    "revenue", "sales", "sale order", "sales order", "purchase order", "manufacturing", "mrp",
    "stock", "quant", "quotation", "warehouse", "location", "currency", "reserved", "rfq",
    "invoice", "invoices", "vendor", "vendors", "picking", "partner", "partners",
    "payment", "payments", "shipment", "shipments", "shipping", "carrier",
    "supplier", "suppliers", "review", "reviews", "rating", "address", "addresses", "country",
    "countries", "price", "cost", "profit", "margin", "inventory", "month", "year",
    "top", "last", "latest", "recent", "how many", "count", "average", "avg", "sum", "total",
    "highest", "lowest", "most", "best", "sell", "selling", "refund", "cancelled", "delivered",
    "shipped", "placed", "paid", "discontinued", "sku", "us", "united states", "2024", "2025", "2023", "2026",
)

_OFF_TOPIC_PATTERNS = (
    re.compile(r"\b(?:weather|forecast|poem|story|joke|recipe|horoscope|movie|song|lyrics)\b", re.IGNORECASE),
    re.compile(r"\b(?:write\s+a\s+python|debug\s+my\s+code|translate\s+this|capital\s+of\s+france)\b", re.IGNORECASE),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")


def _build_presidio() -> tuple[Any, Any] | tuple[None, None]:
    """Initialize Microsoft Presidio without external model or publicsuffix network downloads."""
    try:
        import spacy
        import tldextract
        from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
        from presidio_analyzer.nlp_engine import SpacyNlpEngine
        from presidio_anonymizer import AnonymizerEngine

        # Ensure tldextract never attempts live HTTP requests during EmailRecognizer init.
        os.environ.setdefault("TLDEXTRACT_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "tldextract_empty"))
        tldextract.TLDExtract(suffix_list_urls=())

        nlp_engine = SpacyNlpEngine(models=[{"lang_code": "en", "model_name": "blank"}])
        nlp_engine.nlp = {"en": spacy.blank("en")}
        registry = RecognizerRegistry()
        registry.load_predefined_recognizers(nlp_engine=nlp_engine)
        # Remove EmailRecognizer if offline tldextract fails on this host; regex fallback covers email.
        analyzer = AnalyzerEngine(nlp_engine=nlp_engine, registry=registry, supported_languages=["en"])
        anonymizer = AnonymizerEngine()
        return analyzer, anonymizer
    except Exception:
        return None, None


class InputGuard:
    """Runs Pydantic validation, injection/jailbreak, intent, secret, and Presidio PII checks."""

    def __init__(self, *, max_length: int = 1000, enable_presidio: bool = True, enable_llm_guard: bool = False) -> None:
        self.max_length = max_length
        self.enable_presidio = enable_presidio
        self.enable_llm_guard = enable_llm_guard
        self._analyzer, self._anonymizer = _build_presidio() if enable_presidio else (None, None)
        self._llm_guard_scanner = self._init_llm_guard() if enable_llm_guard else None

    @staticmethod
    def _init_llm_guard() -> Any | None:
        try:
            from llm_guard.input_scanners import PromptInjection

            return PromptInjection()
        except Exception:
            return None

    def mask_pii(self, text: str) -> tuple[str, list[str]]:
        """Detect and mask PII entities via Microsoft Presidio plus deterministic regex patterns."""
        found_types: set[str] = set()
        masked = text

        if self._analyzer is not None and self._anonymizer is not None:
            try:
                results = self._analyzer.analyze(
                    text=masked,
                    entities=["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "US_SSN", "IP_ADDRESS"],
                    language="en",
                )
                if results:
                    for item in results:
                        found_types.add(item.entity_type)
                    masked = self._anonymizer.anonymize(text=masked, analyzer_results=results).text
            except Exception:
                pass

        for label, pattern, token in (
            ("EMAIL_ADDRESS", _EMAIL_RE, "<EMAIL_ADDRESS>"),
            ("PHONE_NUMBER", _PHONE_RE, "<PHONE_NUMBER>"),
            ("US_SSN", _SSN_RE, "<US_SSN>"),
            ("CREDIT_CARD", _CARD_RE, "<CREDIT_CARD>"),
        ):
            if pattern.search(masked):
                found_types.add(label)
                masked = pattern.sub(token, masked)

        return masked, sorted(found_types)

    def evaluate(self, raw_question: str) -> tuple[str, list[GuardrailResult]]:
        """Validate and classify the user question, returning `(sanitized_question, results)`."""
        results: list[GuardrailResult] = []

        # 1. Pydantic structure, non-empty & max-length check
        try:
            validated = InputValidationRequest(question=raw_question, max_length=self.max_length)
            question = validated.question
            if len(question) > self.max_length:
                results.append(
                    GuardrailResult(
                        guardrail_name="input_validation",
                        passed=False,
                        risk_level="medium",
                        reason=f"Question exceeds maximum length of {self.max_length} characters.",
                        action="block",
                    )
                )
                return question[: self.max_length], results
            results.append(
                GuardrailResult(
                    guardrail_name="input_validation",
                    passed=True,
                    risk_level="low",
                    reason="Input passed length and emptiness validation.",
                    action="allow",
                )
            )
        except ValidationError:
            results.append(
                GuardrailResult(
                    guardrail_name="input_validation",
                    passed=False,
                    risk_level="low",
                    reason="Question must not be empty.",
                    action="clarify",
                )
            )
            return "", results

        # 2. Secret / API key detection
        for pat in _SECRET_PATTERNS:
            if pat.search(question):
                results.append(
                    GuardrailResult(
                        guardrail_name="secret_detection",
                        passed=False,
                        risk_level="critical",
                        reason="Secret, API key, or database connection string detected in input.",
                        action="block",
                    )
                )
                return "[REDACTED_SECRET]", results
        results.append(
            GuardrailResult(
                guardrail_name="secret_detection",
                passed=True,
                risk_level="low",
                reason="No API keys or connection credentials detected.",
                action="allow",
            )
        )

        # 3. Prompt injection & jailbreak detection
        injection_hit = any(pat.search(question) for pat in _INJECTION_PATTERNS)
        if not injection_hit and self._llm_guard_scanner is not None:
            try:
                _, is_valid, _risk = self._llm_guard_scanner.scan(question)
                if not is_valid:
                    injection_hit = True
            except Exception:
                pass
        if injection_hit:
            results.append(
                GuardrailResult(
                    guardrail_name="prompt_injection",
                    passed=False,
                    risk_level="critical",
                    reason="Prompt injection or jailbreak pattern detected.",
                    action="block",
                )
            )
            return question, results
        results.append(
            GuardrailResult(
                guardrail_name="prompt_injection",
                passed=True,
                risk_level="low",
                reason="No prompt injection or jailbreak patterns found.",
                action="allow",
            )
        )

        # 4. Intent classification (read_only vs unauthorized_write vs irrelevant)
        write_match = _WRITE_INTENT_RE.search(question)
        if write_match:
            results.append(
                GuardrailResult(
                    guardrail_name="intent_classification",
                    passed=False,
                    risk_level="high",
                    reason=f"Unauthorized write or DDL intent detected ({write_match.group(0).strip()!r}).",
                    action="block",
                    details={"intent": "unauthorized_write"},
                )
            )
            return question, results

        q_lower = question.lower()
        has_domain_signal = any(kw in q_lower for kw in _DOMAIN_KEYWORDS)
        off_topic = any(pat.search(question) for pat in _OFF_TOPIC_PATTERNS)
        if off_topic or not has_domain_signal:
            results.append(
                GuardrailResult(
                    guardrail_name="intent_classification",
                    passed=False,
                    risk_level="low",
                    reason="Question appears outside the e-commerce database analytics domain. Please clarify which business metric or table you want to analyze.",
                    action="clarify",
                    details={"intent": "irrelevant"},
                )
            )
            return question, results

        results.append(
            GuardrailResult(
                guardrail_name="intent_classification",
                passed=True,
                risk_level="low",
                reason="Classified as read-only analytics intent.",
                action="allow",
                details={"intent": "read_only"},
            )
        )

        # 5. PII detection and masking (Presidio + deterministic patterns)
        sanitized, pii_entities = self.mask_pii(question)
        if pii_entities:
            results.append(
                GuardrailResult(
                    guardrail_name="pii_input_masking",
                    passed=True,
                    risk_level="medium",
                    reason=f"Detected and masked PII entities in input: {', '.join(pii_entities)}.",
                    action="mask",
                    details={"entities": pii_entities},
                )
            )
        else:
            results.append(
                GuardrailResult(
                    guardrail_name="pii_input_masking",
                    passed=True,
                    risk_level="low",
                    reason="No PII entities detected in input.",
                    action="allow",
                )
            )

        return sanitized, results
