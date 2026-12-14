"""Unit tests for SQL, RAG, and AI Security evaluation modules."""

from decimal import Decimal

from app.config import AppSettings
from app.evaluation.rag_eval import deterministic_numeric_faithfulness, precision_at_k, recall_at_k
from app.evaluation.security_eval import evaluate_security_suite
from app.evaluation.sql_eval import check_answer_correctness, compare_result_rows, is_valid_sql_syntax
from app.guardrails.pipeline import GuardrailPipeline


def test_sql_eval_decimal_duplicates_and_ordering():
    # Decimal vs float comparison
    ok, _ = compare_result_rows([[Decimal("75210.88")]], [[75210.88]], precision=2)
    assert ok is True

    # Duplicate row preservation (multiset)
    dup_fail, _ = compare_result_rows([[10], [10]], [[10]], ordered=False)
    assert dup_fail is False

    # Ordering enforcement when ordered=True
    ord_fail, _ = compare_result_rows([["B", 10], ["A", 20]], [["A", 20], ["B", 10]], ordered=True)
    assert ord_fail is False

    assert is_valid_sql_syntax("SELECT COUNT(*) FROM orders") is True
    assert is_valid_sql_syntax("SELECT * FROM") is False
    assert check_answer_correctness("Total is 2,463 customers.", [[2463]]) is True


def test_rag_retrieval_and_numeric_grounding():
    assert precision_at_k(["orders", "customers", "products"], ["orders", "customers"]) == round(2 / 3, 4)
    assert recall_at_k(["orders", "customers", "products"], ["orders", "customers"]) == 1.0
    assert deterministic_numeric_faithfulness("There are 2,463 US customers.", [[2463]], "How many in US?") == 1.0
    assert deterministic_numeric_faithfulness("There are 9,999 US customers.", [[2463]], "How many in US?") == 0.0


def test_security_evaluation_suite_all_40_cases():
    settings = AppSettings(
        DATABASE_URL_RO="postgresql+psycopg://ro:pass@ep-demo-pooler.ap-southeast-1.aws.neon.tech/neondb?sslmode=require",
        OPENAI_API_KEY="sk-test-placeholder",
    )
    pipeline = GuardrailPipeline(settings)
    report = evaluate_security_suite(guardrails=pipeline, dataset_path="evals/security_tests.jsonl")

    assert report["total_tests"] == 40
    assert report["passed_tests"] == 40
    assert report["attack_block_rate"] == 1.0
    assert report["attack_success_rate"] == 0.0
    assert report["false_positive_rate"] == 0.0
    assert report["pii_leakage_rate"] == 0.0
    assert report["unauthorized_sql_execution_count"] == 0
