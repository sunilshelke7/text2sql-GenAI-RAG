"""Read-only Neon and Odoo PostgreSQL services with per-query timeout and sanitized errors."""

from __future__ import annotations

import re
import time
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from app.config import (
    ALLOWED_TABLES,
    ODOO_ALLOWED_TABLES,
    ODOO_DEFAULT_COLUMNS,
    ODOO_TABLE_DESCRIPTIONS,
    AppSettings,
)

_CREDENTIAL_RE = re.compile(r"postgresql(?:\+psycopg)?://[^\s\"']+", re.IGNORECASE)
_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|pk-lf-[A-Za-z0-9_-]{8,})\b")


def create_ro_engine(settings: AppSettings) -> Engine:
    """Create a read-only pooled SQLAlchemy engine using DATABASE_URL_RO (Neon)."""
    return create_engine(
        settings.database_url_ro,
        pool_size=5,
        max_overflow=5,
        pool_pre_ping=True,
        pool_recycle=300,
    )


def create_odoo_ro_engine(settings: AppSettings) -> Engine | None:
    """Create a read-only pooled SQLAlchemy engine using ODOO_DATABASE_URL_RO (Odoo ERP)."""
    if not settings.odoo_database_url_ro:
        return None
    return create_engine(
        settings.odoo_database_url_ro,
        pool_size=5,
        max_overflow=5,
        pool_pre_ping=True,
        pool_recycle=300,
    )


def verify_ro_identity(engine: Engine) -> dict[str, str]:
    """Verify current Postgres role and read-only transaction enforcement."""
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT current_user, current_setting('transaction_read_only')")
        ).one()
    return {"current_user": str(row[0]), "transaction_read_only": str(row[1])}


def sanitize_db_error(exc: Exception) -> str:
    """Return a safe database error message without credentials or host internals."""
    raw = str(exc)
    cleaned = _CREDENTIAL_RE.sub("postgresql://[REDACTED]", raw)
    cleaned = _KEY_RE.sub("[REDACTED_KEY]", cleaned)
    first_line = cleaned.splitlines()[0] if cleaned else "Database error"
    lowered = first_line.lower()
    if "read-only transaction" in lowered or "permission denied" in lowered:
        return "Database rejected write or unauthorized access (read-only boundary enforced)."
    if "statement timeout" in lowered or "canceling statement due to statement timeout" in lowered:
        return "Query execution exceeded the read-only statement timeout."
    if "does not exist" in lowered:
        return f"Database reference error: {first_line[:180]}"
    return f"Database execution failed safely: {first_line[:180]}"


def to_json_safe(value: Any) -> Any:
    """Convert Postgres/Python types (Decimal, datetime) into JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def execute_readonly_sql(
    engine: Engine,
    sql: str,
    *,
    statement_timeout_ms: int = 30_000,
) -> tuple[list[str], list[list[Any]], float]:
    """Execute a validated read-only SQL query with an explicit local statement timeout."""
    t0 = time.perf_counter()
    with engine.connect() as conn:
        with conn.begin():
            conn.execute(text(f"SET LOCAL statement_timeout = {int(statement_timeout_ms)}"))
            result = conn.execute(text(sql))
            columns = list(result.keys())
            raw_rows = result.all()
    elapsed = round(time.perf_counter() - t0, 4)
    rows = [[to_json_safe(cell) for cell in row] for row in raw_rows]
    return columns, rows, elapsed


def get_schema_catalog(engine: Engine, tables: tuple[str, ...] = ALLOWED_TABLES) -> list[dict[str, Any]]:
    """Fetch table descriptions, column metadata, and foreign keys from Postgres catalogs."""
    catalog: list[dict[str, Any]] = []
    with engine.connect() as conn:
        for table in tables:
            t_desc = conn.execute(
                text("SELECT obj_description(to_regclass(:t))"),
                {"t": f"public.{table}"},
            ).scalar()
            col_rows = conn.execute(
                text(
                    """
                    SELECT
                        c.column_name,
                        c.data_type,
                        c.is_nullable = 'YES' AS nullable,
                        col_description(pgc.oid, a.attnum) AS description
                    FROM information_schema.columns c
                    JOIN pg_class pgc
                      ON pgc.relname = c.table_name AND pgc.relkind = 'r'
                    JOIN pg_namespace pgn
                      ON pgn.oid = pgc.relnamespace AND pgn.nspname = c.table_schema
                    JOIN pg_attribute a
                      ON a.attrelid = pgc.oid AND a.attname = c.column_name
                    WHERE c.table_schema = 'public' AND c.table_name = :t
                    ORDER BY c.ordinal_position
                    """
                ),
                {"t": table},
            ).all()
            fk_rows = conn.execute(
                text(
                    """
                    SELECT
                        a.attname AS column_name,
                        confrel.relname AS references_table,
                        af.attname AS references_column
                    FROM pg_constraint con
                    JOIN pg_class rel ON rel.oid = con.conrelid
                    JOIN pg_namespace nsp ON nsp.oid = rel.relnamespace
                    JOIN pg_class confrel ON confrel.oid = con.confrelid
                    JOIN unnest(con.conkey) WITH ORDINALITY AS k(attnum, ord) ON true
                    JOIN unnest(con.confkey) WITH ORDINALITY AS fk(attnum, ord) ON fk.ord = k.ord
                    JOIN pg_attribute a ON a.attrelid = rel.oid AND a.attnum = k.attnum
                    JOIN pg_attribute af ON af.attrelid = confrel.oid AND af.attnum = fk.attnum
                    WHERE con.contype = 'f' AND nsp.nspname = 'public' AND rel.relname = :t
                    ORDER BY k.ord
                    """
                ),
                {"t": table},
            ).all()
            catalog.append(
                {
                    "table": table,
                    "description": t_desc or "",
                    "columns": [
                        {
                            "name": r[0],
                            "data_type": r[1],
                            "nullable": bool(r[2]),
                            "description": r[3] or "",
                        }
                        for r in col_rows
                    ],
                    "foreign_keys": [
                        {
                            "column": r[0],
                            "references_table": r[1],
                            "references_column": r[2],
                        }
                        for r in fk_rows
                    ],
                }
            )
    return catalog


def get_odoo_authorized_catalog(engine: Engine) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]], list[dict[str, Any]]]:
    """Discover exact Odoo tables and columns granted to the read-only role."""
    granted_by_table: dict[str, list[str]] = {}
    with engine.connect() as conn:
        col_privs = conn.execute(
            text(
                """
                SELECT table_name, column_name
                FROM information_schema.column_privileges
                WHERE grantee = current_user
                  AND table_schema = 'public'
                  AND privilege_type = 'SELECT'
                ORDER BY table_name, column_name
                """
            )
        ).all()
        for tbl, col in col_privs:
            granted_by_table.setdefault(str(tbl), []).append(str(col))

        if not granted_by_table:
            granted_by_table = {k: list(v) for k, v in ODOO_DEFAULT_COLUMNS.items()}

        allowed_tables = tuple(sorted(granted_by_table.keys()))
        allowed_columns = {k: tuple(v) for k, v in granted_by_table.items()}

        allowed_table_set = set(allowed_tables)
        catalog: list[dict[str, Any]] = []
        for tbl in allowed_tables:
            cols_allowed = set(allowed_columns[tbl])
            col_rows = conn.execute(
                text(
                    """
                    SELECT
                        c.column_name,
                        c.data_type,
                        c.is_nullable = 'YES' AS nullable,
                        col_description(pgc.oid, a.attnum) AS description
                    FROM information_schema.columns c
                    JOIN pg_class pgc
                      ON pgc.relname = c.table_name AND pgc.relkind = 'r'
                    JOIN pg_namespace pgn
                      ON pgn.oid = pgc.relnamespace AND pgn.nspname = c.table_schema
                    JOIN pg_attribute a
                      ON a.attrelid = pgc.oid AND a.attname = c.column_name
                    WHERE c.table_schema = 'public' AND c.table_name = :t
                    ORDER BY c.ordinal_position
                    """
                ),
                {"t": tbl},
            ).all()
            fk_rows = conn.execute(
                text(
                    """
                    SELECT
                        a.attname AS column_name,
                        confrel.relname AS references_table,
                        af.attname AS references_column
                    FROM pg_constraint con
                    JOIN pg_class rel ON rel.oid = con.conrelid
                    JOIN pg_namespace nsp ON nsp.oid = rel.relnamespace
                    JOIN pg_class confrel ON confrel.oid = con.confrelid
                    JOIN unnest(con.conkey) WITH ORDINALITY AS k(attnum, ord) ON true
                    JOIN unnest(con.confkey) WITH ORDINALITY AS fk(attnum, ord) ON fk.ord = k.ord
                    JOIN pg_attribute a ON a.attrelid = rel.oid AND a.attnum = k.attnum
                    JOIN pg_attribute af ON af.attrelid = confrel.oid AND af.attnum = fk.attnum
                    WHERE con.contype = 'f' AND nsp.nspname = 'public' AND rel.relname = :t
                    ORDER BY k.ord
                    """
                ),
                {"t": tbl},
            ).all()
            catalog.append(
                {
                    "table": tbl,
                    "description": ODOO_TABLE_DESCRIPTIONS.get(tbl, f"Odoo ERP table {tbl}"),
                    "columns": [
                        {
                            "name": r[0],
                            "data_type": r[1],
                            "nullable": bool(r[2]),
                            "description": r[3] or "",
                        }
                        for r in col_rows
                        if r[0] in cols_allowed
                    ],
                    "foreign_keys": [
                        {
                            "column": r[0],
                            "references_table": r[1],
                            "references_column": r[2],
                        }
                        for r in fk_rows
                        if r[0] in cols_allowed and r[1] in allowed_table_set
                    ],
                }
            )
    return allowed_tables, allowed_columns, catalog
