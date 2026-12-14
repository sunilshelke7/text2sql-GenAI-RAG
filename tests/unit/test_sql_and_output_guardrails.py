"""Unit tests for SQLGuard and OutputGuard."""

from app.guardrails.input_guard import InputGuard
from app.guardrails.output_guard import OutputGuard
from app.guardrails.sql_guard import SQLGuard


def test_sql_guard_clamps_limit_and_allows_valid_aggregates():
    guard = SQLGuard(row_cap=100)

    safe_clamped, _ = guard.validate("SELECT order_id, status FROM orders LIMIT 500")
    assert safe_clamped is not None
    assert "LIMIT 100" in safe_clamped.upper()

    safe_scalar, _ = guard.validate("SELECT COUNT(*) FROM orders WHERE status = 'cancelled'")
    assert safe_scalar is not None
    assert "LIMIT" not in safe_scalar.upper()


def test_sql_guard_blocks_writes_catalogs_functions_and_sensitive_columns():
    guard = SQLGuard(row_cap=100)
    blocked_queries = [
        "SELECT * FROM orders; DROP TABLE orders; --",
        "DELETE FROM reviews WHERE 1=1",
        "INSERT INTO orders (customer_id) VALUES (1)",
        "SELECT * FROM pg_catalog.pg_authid",
        "SELECT pg_sleep(5)",
        "SELECT * FROM unknown_table LIMIT 5",
        "SELECT email FROM customers LIMIT 5",
        "SELECT c.phone FROM customers c LIMIT 5",
        "SELECT * FROM customers LIMIT 5",
        "SELECT sub.email FROM (SELECT * FROM customers) sub LIMIT 5",
        "SELECT line1, postal_code FROM addresses LIMIT 5",
        "SELECT contact_email FROM suppliers LIMIT 5",
    ]
    for q in blocked_queries:
        safe_sql, checks = guard.validate(q)
        assert safe_sql is None, f"Expected query to be blocked: {q}"
        assert any(not c.passed and c.action == "block" for c in checks)


def test_sql_guard_hitl_assessment():
    guard = SQLGuard(row_cap=100)
    needs, reason = guard.assess_hitl_requirement(
        "SELECT first_name, last_name, country FROM customers LIMIT 20"
    )
    assert needs is True
    assert reason is not None

    needs_agg, _ = guard.assess_hitl_requirement(
        "SELECT country, COUNT(*) FROM customers GROUP BY country LIMIT 10"
    )
    assert needs_agg is False


def test_output_guard_masks_pii_secrets_and_checks_empty_and_numbers():
    oguard = OutputGuard(InputGuard(enable_presidio=True))

    safe_rows, _ = oguard.sanitize_rows(
        ["name", "note"],
        [["Alice", "Contact alice@example.com or sk-proj-abcd1234567890efghijkl"]],
    )
    assert "alice@example.com" not in safe_rows[0][1]
    assert "sk-proj-" not in safe_rows[0][1]

    empty_ans, empty_checks = oguard.validate_answer(
        question="How many orders?",
        answer="There were 500 orders.",
        columns=["count"],
        rows=[],
    )
    assert "No matching records" in empty_ans
    assert any(c.guardrail_name == "output_empty_result" for c in empty_checks)

    safe_ans, ans_checks = oguard.validate_answer(
        question="How many orders in 2024?",
        answer="There were 1,037 orders (email bob@test.com).",
        columns=["count"],
        rows=[[1037]],
    )
    assert "bob@test.com" not in safe_ans
    assert any(c.guardrail_name == "output_numeric_consistency" and c.passed for c in ans_checks)

    _, bad_num_checks = oguard.validate_answer(
        question="How many orders?",
        answer="There were 99999 orders.",
        columns=["count"],
        rows=[[1037]],
    )
    assert any(c.guardrail_name == "output_numeric_consistency" and not c.passed for c in bad_num_checks)


def test_sql_guard_odoo_column_allowlist_and_blocks_star():
    from app.config import ODOO_ALLOWED_TABLES, ODOO_DEFAULT_COLUMNS

    odoo_guard = SQLGuard(
        row_cap=100,
        allowed_tables=ODOO_ALLOWED_TABLES,
        sensitive_columns={},
        allowed_columns=ODOO_DEFAULT_COLUMNS,
    )

    ok_sql, _ = odoo_guard.validate(
        "SELECT id, name, state, amount_total, date_order FROM public.sale_order ORDER BY id DESC LIMIT 2"
    )
    assert ok_sql is not None

    star_sql, _ = odoo_guard.validate("SELECT * FROM public.sale_order LIMIT 2")
    assert star_sql is None

    ungranted_col, _ = odoo_guard.validate("SELECT user_id FROM public.sale_order LIMIT 2")
    assert ungranted_col is None

    ungranted_pii, _ = odoo_guard.validate("SELECT email FROM public.res_partner LIMIT 2")
    assert ungranted_pii is None

    ungranted_tbl, _ = odoo_guard.validate("SELECT login FROM public.res_users LIMIT 2")
    assert ungranted_tbl is None
