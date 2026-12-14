"""Central configuration loaded from .env using Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ALLOWED_TABLES: tuple[str, ...] = (
    "addresses",
    "categories",
    "customers",
    "order_items",
    "orders",
    "payments",
    "products",
    "reviews",
    "shipments",
    "suppliers",
)

# Columns containing direct customer/supplier contact or street PII.
SENSITIVE_COLUMNS: dict[str, tuple[str, ...]] = {
    "customers": ("email", "phone", "date_of_birth"),
    "addresses": ("line1", "postal_code"),
    "suppliers": ("contact_email",),
}

# Tables/columns whose permitted read-only aggregates or large dumps can trigger manual HITL review.
HITL_REVIEW_TABLES: frozenset[str] = frozenset({"customers", "addresses", "payments", "suppliers"})

# Default authorized Odoo ERP tables & columns matching odoo_ai_ro column-level SELECT grants.
ODOO_ALLOWED_TABLES: tuple[str, ...] = (
    "account_move",
    "account_move_line",
    "mrp_production",
    "product_category",
    "product_product",
    "product_template",
    "purchase_order",
    "purchase_order_line",
    "res_country",
    "res_currency",
    "res_partner",
    "sale_order",
    "sale_order_line",
    "stock_location",
    "stock_picking",
    "stock_quant",
)

ODOO_DEFAULT_COLUMNS: dict[str, tuple[str, ...]] = {
    "account_move": ("id", "name", "move_type", "state", "payment_state", "invoice_date", "amount_untaxed", "amount_total", "partner_id", "currency_id"),
    "account_move_line": ("id", "move_id", "product_id", "partner_id", "name", "invoice_date", "quantity", "price_unit", "price_subtotal", "currency_id"),
    "mrp_production": ("id", "name", "product_id", "product_qty", "qty_producing", "state", "origin"),
    "product_category": ("id", "name", "complete_name", "parent_id"),
    "product_product": ("id", "product_tmpl_id", "default_code", "active"),
    "product_template": ("id", "name", "default_code", "type", "categ_id", "uom_id", "list_price", "active"),
    "purchase_order": ("id", "name", "state", "date_order", "amount_untaxed", "amount_total", "currency_id", "partner_id", "origin"),
    "purchase_order_line": ("id", "order_id", "product_id", "partner_id", "name", "product_qty", "price_unit", "price_subtotal"),
    "res_country": ("id", "code", "name", "currency_id"),
    "res_currency": ("id", "name", "symbol", "active"),
    "res_partner": ("id", "name", "complete_name", "country_id", "is_company", "commercial_company_name", "active"),
    "sale_order": ("id", "name", "state", "date_order", "amount_untaxed", "amount_total", "currency_id", "partner_id", "origin"),
    "sale_order_line": ("id", "order_id", "product_id", "name", "product_uom_qty", "qty_delivered", "price_unit", "price_subtotal", "state", "currency_id"),
    "stock_location": ("id", "name", "complete_name", "usage", "location_id", "active"),
    "stock_picking": ("id", "name", "origin", "state", "move_type", "scheduled_date", "location_id", "partner_id"),
    "stock_quant": ("id", "product_id", "location_id", "quantity", "reserved_quantity"),
}

ODOO_TABLE_DESCRIPTIONS: dict[str, str] = {
    "sale_order": "Odoo Sales Orders (name like 'S00025', state: draft/sent/sale/cancel, date_order, amount_untaxed, amount_total, partner_id -> res_partner.id, currency_id -> res_currency.id).",
    "sale_order_line": "Odoo Sales Order line items (order_id -> sale_order.id, product_id -> product_product.id, name, product_uom_qty, qty_delivered, price_unit, price_subtotal, state).",
    "purchase_order": "Odoo Purchase Orders / RFQs (name like 'P00011', state: draft/sent/purchase/done/cancel, date_order, amount_untaxed, amount_total, partner_id -> res_partner.id).",
    "purchase_order_line": "Odoo Purchase Order line items (order_id -> purchase_order.id, product_id -> product_product.id, partner_id -> res_partner.id, name, product_qty, price_unit, price_subtotal).",
    "product_product": "Product variants (id, product_tmpl_id -> product_template.id, default_code SKU, active). Join product_template for product name.",
    "product_template": "Product master templates (id, name is jsonb so use name->>'en_US', default_code, type, categ_id -> product_category.id, list_price, active).",
    "product_category": "Product categories (id, name, complete_name, parent_id).",
    "res_partner": "Customers and vendors (id, name, complete_name, country_id -> res_country.id, is_company, commercial_company_name, active). No email/phone/address columns are accessible.",
    "res_country": "Countries (id, code, name is jsonb so use name->>'en_US', currency_id).",
    "res_currency": "Currencies (id, name like 'USD', symbol, active).",
    "stock_quant": "Inventory stock on hand (product_id -> product_product.id, location_id -> stock_location.id, quantity, reserved_quantity).",
    "stock_location": "Warehouse stock locations (id, name, complete_name, usage, location_id, active).",
    "stock_picking": "Warehouse transfers / deliveries (id, name, origin, state, move_type, scheduled_date, location_id, partner_id -> res_partner.id).",
    "mrp_production": "Manufacturing orders (id, name like 'WH/MO/00006', product_id -> product_product.id, product_qty, qty_producing, state, origin).",
    "account_move": "Invoices, bills, and journal entries (id, name, move_type, state, payment_state, invoice_date, amount_untaxed, amount_total, partner_id -> res_partner.id, currency_id).",
    "account_move_line": "Invoice and journal line items (id, move_id -> account_move.id, product_id -> product_product.id, partner_id, name, invoice_date, quantity, price_unit, price_subtotal).",
}


class AppSettings(BaseSettings):
    """Application settings with strict read-only database enforcement."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Secure Agentic Text-to-SQL System"
    app_version: str = "1.1.0"

    database_url_ro: str = Field(..., alias="DATABASE_URL_RO")
    odoo_database_url_ro: str | None = Field(default=None, alias="ODOO_DATABASE_URL_RO")
    openai_api_key: str = Field(..., alias="OPENAI_API_KEY")
    llm_model: str = Field(default="gpt-4.1-mini", alias="LLM_MODEL")
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")

    langfuse_public_key: str = Field(default="", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", alias="LANGFUSE_SECRET_KEY")
    langfuse_base_url: str = Field(default="https://cloud.langfuse.com", alias="LANGFUSE_BASE_URL")

    # Guardrail toggles and limits
    max_question_length: int = 1000
    row_cap: int = 100
    statement_timeout_ms: int = 30_000
    query_timeout_s: float = 90.0
    max_sql_joins: int = 6
    max_sql_subqueries: int = 3
    enable_presidio: bool = True
    enable_llm_guard: bool = False  # Optional plug-in; disabled by default to avoid 2GB PyTorch/HF weights
    enable_ragas: bool = Field(default=True, alias="ENABLE_RAGAS")
    enable_hitl: bool = True

    # Langfuse session prefixes
    session_app: str = "app-chat"
    session_sql_eval: str = "sql-eval"
    session_rag_eval: str = "rag-eval"
    session_security_eval: str = "security-eval"

    @field_validator("database_url_ro")
    @classmethod
    def _validate_ro_url(cls, value: str) -> str:
        url = value.strip()
        if not url:
            raise ValueError("DATABASE_URL_RO must not be empty.")
        if "+psycopg" not in url and url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+psycopg://", 1)
        if "-pooler" not in url:
            raise ValueError("DATABASE_URL_RO must use the pooled Neon '-pooler' hostname.")
        if "sslmode=require" not in url:
            raise ValueError("DATABASE_URL_RO must include sslmode=require.")
        return url

    @field_validator("odoo_database_url_ro")
    @classmethod
    def _validate_odoo_ro_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        url = value.strip()
        if "+psycopg" not in url and url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+psycopg://", 1)
        return url


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached validated application settings."""
    return AppSettings()
