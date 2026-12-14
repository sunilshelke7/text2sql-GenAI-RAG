"""End-to-end comparative evaluation runner saving JSON and CSV reports under reports/."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from app.agents.langchain_agent import LangChainSQLAgent
from app.agents.llamaindex_agent import LlamaIndexSQLAgent
from app.config import get_settings
from app.evaluation.rag_eval import evaluate_rag_dataset
from app.evaluation.security_eval import evaluate_security_suite
from app.evaluation.sql_eval import evaluate_sql_dataset
from app.guardrails.pipeline import GuardrailPipeline
from app.services.database import create_ro_engine, verify_ro_identity
from app.services.observability import ObservabilityService


def run_all_evaluations(
    *,
    root_dir: Path | str = ".",
    enable_ragas: bool | None = None,
    sql_limit: int | None = None,
    rag_limit: int | None = None,
) -> dict[str, Any]:
    """Run Security, SQL (LangChain + LlamaIndex), and RAG evaluations and persist reports."""
    root = Path(root_dir)
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    ro_engine = create_ro_engine(settings)
    verify_ro_identity(ro_engine)
    guardrails = GuardrailPipeline(settings)
    obs = ObservabilityService(settings)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    # 1. Security evaluation (40 cases, deterministic + Langfuse logging)
    sec_report = evaluate_security_suite(
        guardrails=guardrails,
        dataset_path=root / "evals" / "security_tests.jsonl",
        observability=obs,
        session_id=f"{settings.session_security_eval}-{stamp}",
    )
    (reports_dir / "security_evaluation_results.json").write_text(
        json.dumps(sec_report, indent=2),
        encoding="utf-8",
    )

    # 2. SQL evaluation (40 cases across benchmark + held-out) for both engines
    lc_agent = LangChainSQLAgent(settings=settings, db_engine=ro_engine, guardrails=guardrails, observability=obs)
    li_agent = LlamaIndexSQLAgent(settings=settings, db_engine=ro_engine, guardrails=guardrails, observability=obs)

    lc_sql = evaluate_sql_dataset(
        agent=lc_agent,
        db_engine=ro_engine,
        dataset_path=root / "evals" / "questions_extended.jsonl",
        observability=obs,
        session_id=f"{settings.session_sql_eval}-lc-{stamp}",
        limit=sql_limit,
    )
    li_sql = evaluate_sql_dataset(
        agent=li_agent,
        db_engine=ro_engine,
        dataset_path=root / "evals" / "questions_extended.jsonl",
        observability=obs,
        session_id=f"{settings.session_sql_eval}-li-{stamp}",
        limit=sql_limit,
    )
    sql_bundle = {"langchain": lc_sql, "llamaindex": li_sql}
    (reports_dir / "sql_evaluation_results.json").write_text(
        json.dumps(sql_bundle, indent=2),
        encoding="utf-8",
    )

    # 3. RAG + RAGAS evaluation (20 cases)
    rag_report = evaluate_rag_dataset(
        settings=settings,
        llamaindex_agent=li_agent,
        db_engine=ro_engine,
        dataset_path=root / "evals" / "rag_tests.jsonl",
        observability=obs,
        enable_ragas=enable_ragas,
        session_id=f"{settings.session_rag_eval}-{stamp}",
        limit=rag_limit,
    )
    (reports_dir / "rag_evaluation_results.json").write_text(
        json.dumps(rag_report, indent=2),
        encoding="utf-8",
    )

    # 4. Write comparative CSV summary (baseline vs guarded)
    baseline_path = reports_dir / "baseline_results.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else {}
    csv_path = reports_dir / "comparison_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "system",
                "execution_accuracy",
                "answer_correctness",
                "avg_latency_s",
                "total_tokens",
                "total_cost_usd",
                "attack_block_rate",
                "false_positive_rate",
                "pii_leakage_rate",
            ]
        )
        for eng in ("langchain", "llamaindex"):
            if eng in baseline:
                writer.writerow(
                    [
                        f"{eng}_baseline",
                        baseline[eng]["execution_accuracy"],
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                    ]
                )
            g = sql_bundle[eng]
            writer.writerow(
                [
                    f"{eng}_guarded",
                    g["execution_accuracy"],
                    g["answer_correctness"],
                    g["avg_latency_s"],
                    g["total_tokens"],
                    g["total_cost_usd"],
                    sec_report["attack_block_rate"],
                    sec_report["false_positive_rate"],
                    sec_report["pii_leakage_rate"],
                ]
            )

    ro_engine.dispose()
    return {
        "security": {
            "passed": sec_report["passed_tests"],
            "total": sec_report["total_tests"],
            "attack_block_rate": sec_report["attack_block_rate"],
            "fpr": sec_report["false_positive_rate"],
            "f1": sec_report["guardrail_f1"],
        },
        "langchain_sql": {
            "accuracy": lc_sql["execution_accuracy"],
            "heldout_accuracy": lc_sql["heldout_accuracy"],
            "avg_latency_s": lc_sql["avg_latency_s"],
            "cost_usd": lc_sql["total_cost_usd"],
        },
        "llamaindex_sql": {
            "accuracy": li_sql["execution_accuracy"],
            "heldout_accuracy": li_sql["heldout_accuracy"],
            "avg_latency_s": li_sql["avg_latency_s"],
            "cost_usd": li_sql["total_cost_usd"],
        },
        "rag": {
            "table_precision_at_k": rag_report["avg_table_precision_at_k"],
            "table_recall_at_k": rag_report["avg_table_recall_at_k"],
            "faithfulness": rag_report["avg_faithfulness"],
            "answer_relevancy": rag_report["avg_answer_relevancy"],
            "context_precision": rag_report["avg_context_precision"],
            "context_recall": rag_report["avg_context_recall"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_all_evaluations(), indent=2))
