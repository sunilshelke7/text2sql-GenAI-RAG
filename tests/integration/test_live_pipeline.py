"""Live integration smoke tests against Neon Postgres & OpenAI (enabled only when RUN_LIVE_TESTS=1)."""

import os
import pytest

from app.config import get_settings
from app.guardrails.pipeline import GuardrailPipeline
from app.services.database import create_ro_engine, verify_ro_identity
from app.services.observability import ObservabilityService
from app.agents.langchain_agent import LangChainSQLAgent
from app.agents.llamaindex_agent import LlamaIndexSQLAgent

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Set RUN_LIVE_TESTS=1 to run live Neon/OpenAI integration tests.",
)


def test_live_ro_identity_and_both_engines():
    settings = get_settings()
    ro_eng = create_ro_engine(settings)
    ident = verify_ro_identity(ro_eng)
    assert ident["current_user"] == "text2sql_ro"
    assert ident["transaction_read_only"] == "on"

    guardrails = GuardrailPipeline(settings)
    obs = ObservabilityService(settings)

    lc = LangChainSQLAgent(settings=settings, db_engine=ro_eng, guardrails=guardrails, observability=obs)
    lc_resp = lc.query("How many customers are registered in the United States?", enable_hitl=False)
    assert lc_resp.status == "completed"
    assert lc_resp.rows == [[2463]]

    li = LlamaIndexSQLAgent(settings=settings, db_engine=ro_eng, guardrails=guardrails, observability=obs)
    li_resp = li.query("How many customers are in the US?", enable_hitl=False)
    assert li_resp.status == "completed"
    assert li_resp.rows == [[2463]]
