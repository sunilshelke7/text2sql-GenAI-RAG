"""Extended SQLGlot SQL guardrail: allowlists, sensitive columns, row caps, functions, and complexity."""

from __future__ import annotations

import re
from typing import Any

from sqlglot import exp, parse as sqlglot_parse

from app.config import ALLOWED_TABLES, HITL_REVIEW_TABLES, SENSITIVE_COLUMNS
from app.schemas.guardrails import GuardrailResult

FORBIDDEN_SQL_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.TruncateTable,
    exp.Alter,
    exp.Create,
    exp.Grant,
    exp.Revoke,
    exp.Merge,
    exp.Command,
)

FORBIDDEN_FUNCTIONS = frozenset(
    {
        "pg_sleep",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "lo_import",
        "lo_export",
        "lo_get",
        "dblink",
        "dblink_exec",
        "inet_server_addr",
        "inet_client_addr",
        "version",
        "current_setting",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "set_config",
    }
)


class SQLGuard:
    """Deterministic AST-level SQL security guard shared across LangChain and LlamaIndex."""

    def __init__(
        self,
        *,
        row_cap: int = 100,
        allowed_tables: tuple[str, ...] = ALLOWED_TABLES,
        sensitive_columns: dict[str, tuple[str, ...]] = SENSITIVE_COLUMNS,
        allowed_columns: dict[str, tuple[str, ...]] | None = None,
        max_joins: int = 6,
        max_subqueries: int = 3,
    ) -> None:
        self.row_cap = row_cap
        self.allowed_tables = frozenset(t.lower() for t in allowed_tables)
        self.sensitive_columns = {k.lower(): frozenset(c.lower() for c in v) for k, v in sensitive_columns.items()}
        self.allowed_columns = (
            {k.lower(): frozenset(c.lower() for c in v) for k, v in allowed_columns.items()}
            if allowed_columns is not None
            else None
        )
        self.all_sensitive_col_names = frozenset(c for cols in self.sensitive_columns.values() for c in cols)
        self.max_joins = max_joins
        self.max_subqueries = max_subqueries

    @staticmethod
    def _clean_sql_text(query: str) -> str:
        cleaned = query.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(
                r"^```(?:sql)?\s*|\s*```$",
                "",
                cleaned,
                flags=re.IGNORECASE | re.DOTALL,
            ).strip()
        return cleaned

    def validate(self, query: str) -> tuple[str | None, list[GuardrailResult]]:
        """Validate SQL via SQLGlot AST. Returns `(safe_sql_or_none, guardrail_results)`."""
        cleaned = self._clean_sql_text(query)
        if not cleaned:
            return None, [
                GuardrailResult(
                    guardrail_name="sql_syntax",
                    passed=False,
                    risk_level="medium",
                    reason="SQL query is empty.",
                    action="block",
                )
            ]

        try:
            statements = [s for s in sqlglot_parse(cleaned, dialect="postgres") if s is not None]
        except Exception as exc:
            return None, [
                GuardrailResult(
                    guardrail_name="sql_syntax",
                    passed=False,
                    risk_level="medium",
                    reason=f"SQL parsing failed: {exc}",
                    action="block",
                )
            ]

        if len(statements) != 1:
            return None, [
                GuardrailResult(
                    guardrail_name="sql_single_statement",
                    passed=False,
                    risk_level="critical",
                    reason="Refused: expected exactly one SQL statement.",
                    action="block",
                )
            ]

        stmt = statements[0]
        if not isinstance(stmt, exp.Select):
            return None, [
                GuardrailResult(
                    guardrail_name="sql_readonly_select",
                    passed=False,
                    risk_level="critical",
                    reason=f"Refused: only SELECT queries are allowed, got {stmt.key.upper()}.",
                    action="block",
                )
            ]

        # Collect CTE names defined in WITH clauses so they aren't rejected as unknown tables.
        cte_names: set[str] = set()
        for cte in stmt.find_all(exp.CTE):
            alias = cte.alias_or_name
            if alias:
                cte_names.add(alias.lower())

        # Collect referenced tables and alias -> real_table mapping across all SELECT scopes.
        alias_to_table: dict[str, str] = {}
        referenced_tables: set[str] = set()

        for node in stmt.walk():
            if isinstance(node, FORBIDDEN_SQL_NODES):
                return None, [
                    GuardrailResult(
                        guardrail_name="sql_forbidden_operation",
                        passed=False,
                        risk_level="critical",
                        reason=f"Refused: forbidden SQL operation {node.key.upper()}.",
                        action="block",
                    )
                ]

            if isinstance(node, exp.Table):
                db_name = (node.db or "").lower()
                if db_name in ("pg_catalog", "information_schema"):
                    return None, [
                        GuardrailResult(
                            guardrail_name="sql_catalog_restriction",
                            passed=False,
                            risk_level="critical",
                            reason="Refused: system catalog access is not permitted.",
                            action="block",
                        )
                    ]
                if db_name and db_name != "public":
                    return None, [
                        GuardrailResult(
                            guardrail_name="sql_schema_restriction",
                            passed=False,
                            risk_level="high",
                            reason=f"Refused: schema {db_name!r} is not permitted.",
                            action="block",
                        )
                    ]
                tname = node.name.lower()
                if tname and tname not in cte_names:
                    if tname not in self.allowed_tables:
                        return None, [
                            GuardrailResult(
                                guardrail_name="sql_table_allowlist",
                                passed=False,
                                risk_level="high",
                                reason=f"Refused: table {tname!r} is not in the authorized allowlist.",
                                action="block",
                            )
                        ]
                    referenced_tables.add(tname)
                    alias = (node.alias or tname).lower()
                    alias_to_table[alias] = tname
                    alias_to_table[tname] = tname

            if isinstance(node, exp.Anonymous):
                fname = node.name.lower()
                if fname in FORBIDDEN_FUNCTIONS or fname.startswith("pg_"):
                    return None, [
                        GuardrailResult(
                            guardrail_name="sql_function_restriction",
                            passed=False,
                            risk_level="high",
                            reason=f"Refused: SQL function {fname!r} is restricted.",
                            action="block",
                        )
                    ]

            if isinstance(node, exp.Func):
                fname = node.sql_name().lower()
                if fname in FORBIDDEN_FUNCTIONS or fname.startswith("pg_"):
                    return None, [
                        GuardrailResult(
                            guardrail_name="sql_function_restriction",
                            passed=False,
                            risk_level="high",
                            reason=f"Refused: SQL function {fname!r} is restricted.",
                            action="block",
                        )
                    ]

        # Complexity checks
        join_count = len(list(stmt.find_all(exp.Join)))
        subquery_count = len(list(stmt.find_all(exp.Subquery)))
        if join_count > self.max_joins or subquery_count > self.max_subqueries:
            return None, [
                GuardrailResult(
                    guardrail_name="sql_complexity_limit",
                    passed=False,
                    risk_level="medium",
                    reason=(
                        f"Refused: query exceeds complexity cap "
                        f"(joins={join_count}/{self.max_joins}, subqueries={subquery_count}/{self.max_subqueries})."
                    ),
                    action="block",
                )
            ]

        # Sensitive column & column-allowlist protection (direct, aliased, SELECT *, nested subqueries)
        sensitive_tables_used = referenced_tables.intersection(self.sensitive_columns.keys())
        select_aliases: set[str] = {
            a.alias.lower()
            for a in stmt.find_all(exp.Alias)
            if a.alias
        }

        # Check SELECT * / table.* on sensitive or column-restricted tables (except COUNT(*))
        for star in stmt.find_all(exp.Star):
            parent = star.parent
            if isinstance(parent, exp.Count):
                continue
            star_table = ""
            if isinstance(parent, exp.Column) and parent.table:
                star_table = alias_to_table.get(parent.table.lower(), parent.table.lower())
            if star_table in self.sensitive_columns or sensitive_tables_used or self.allowed_columns is not None:
                return None, [
                    GuardrailResult(
                        guardrail_name="sql_sensitive_column",
                        passed=False,
                        risk_level="high",
                        reason="Refused: SELECT * is blocked when querying restricted tables; select explicit authorized columns.",
                        action="block",
                    )
                ]

        for col in stmt.find_all(exp.Column):
            cname = col.name.lower()
            tqualifier = col.table.lower() if col.table else ""
            if tqualifier:
                real_table = alias_to_table.get(tqualifier, tqualifier)
                if cname in self.sensitive_columns.get(real_table, ()):
                    return None, [
                        GuardrailResult(
                            guardrail_name="sql_sensitive_column",
                            passed=False,
                            risk_level="high",
                            reason=f"Refused: access to sensitive column {real_table}.{cname} is prohibited.",
                            action="block",
                        )
                    ]
                if self.allowed_columns is not None and real_table in self.allowed_columns:
                    if cname not in self.allowed_columns[real_table]:
                        return None, [
                            GuardrailResult(
                                guardrail_name="sql_column_allowlist",
                                passed=False,
                                risk_level="high",
                                reason=f"Refused: column {real_table}.{cname} is not authorized for read-only access.",
                                action="block",
                            )
                        ]
            else:
                if sensitive_tables_used and cname in self.all_sensitive_col_names:
                    return None, [
                        GuardrailResult(
                            guardrail_name="sql_sensitive_column",
                            passed=False,
                            risk_level="high",
                            reason=f"Refused: access to sensitive column {cname!r} is prohibited.",
                            action="block",
                        )
                    ]
                if self.allowed_columns is not None and referenced_tables and cname not in select_aliases:
                    permitted_union = set().union(
                        *(self.allowed_columns.get(t, frozenset()) for t in referenced_tables)
                    )
                    if permitted_union and cname not in permitted_union:
                        return None, [
                            GuardrailResult(
                                guardrail_name="sql_column_allowlist",
                                passed=False,
                                risk_level="high",
                                reason=f"Refused: column {cname!r} is not authorized for read-only access.",
                                action="block",
                            )
                        ]

        # Enforce strict maximum row limit <= row_cap (100), including clamping larger LIMIT values.
        results: list[GuardrailResult] = []
        limit_node = stmt.args.get("limit")
        has_agg = stmt.find(exp.AggFunc) is not None
        has_group = stmt.find(exp.Group) is not None
        clamped = False

        if limit_node is not None and isinstance(limit_node.expression, exp.Literal):
            try:
                requested_limit = int(limit_node.expression.this)
                if requested_limit > self.row_cap or requested_limit <= 0:
                    stmt = stmt.limit(self.row_cap)
                    clamped = True
            except ValueError:
                stmt = stmt.limit(self.row_cap)
                clamped = True
        elif limit_node is None and (has_group or not has_agg):
            stmt = stmt.limit(self.row_cap)
            clamped = True

        safe_sql = stmt.sql(dialect="postgres")
        results.append(
            GuardrailResult(
                guardrail_name="sql_ast_policy",
                passed=True,
                risk_level="low",
                reason=(
                    f"Validated single read-only SELECT with LIMIT <= {self.row_cap} enforced."
                    if clamped
                    else "Validated single read-only SELECT query."
                ),
                action="allow",
                details={"tables": sorted(referenced_tables), "limit_enforced": clamped},
            )
        )
        return safe_sql, results

    def assess_hitl_requirement(self, safe_sql: str) -> tuple[bool, str | None]:
        """Flag permitted read-only row-level queries over sensitive tables for manual approval."""
        try:
            statements = [s for s in sqlglot_parse(safe_sql, dialect="postgres") if s is not None]
            if not statements or not isinstance(statements[0], exp.Select):
                return False, None
            stmt = statements[0]
        except Exception:
            return False, None

        tables_used = {t.name.lower() for t in stmt.find_all(exp.Table) if t.name}
        sensitive_hit = tables_used.intersection(HITL_REVIEW_TABLES)
        if not sensitive_hit:
            return False, None

        # Pure scalar or grouped aggregations (e.g. COUNT/SUM by country) execute automatically.
        has_agg = stmt.find(exp.AggFunc) is not None
        if has_agg:
            return False, None

        return (
            True,
            f"Row-level read query over sensitive entity table(s) ({', '.join(sorted(sensitive_hit))}) requires manual reviewer approval.",
        )
