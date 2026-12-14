"""Three-page Streamlit UI communicating with the FastAPI Text-to-SQL backend."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Secure Text-to-SQL Copilot",
    page_icon="🛡️",
    layout="wide",
)


def _api_get(path: str, timeout: int = 15) -> dict[str, Any]:
    resp = requests.get(f"{API_BASE_URL}{path}", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _api_post(path: str, payload: dict[str, Any], timeout: int = 120) -> dict[str, Any]:
    resp = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _render_result_block(res: dict[str, Any]) -> None:
    status = res.get("status", "")
    g_status = res.get("guardrail_status", "passed")

    if status == "blocked" or status == "rejected":
        st.error(res.get("answer") or "Request blocked by security guardrails.")
    elif status == "clarify":
        st.warning(res.get("answer") or "Clarification required.")
    elif status == "error":
        st.error(res.get("error") or res.get("answer") or "Execution error.")
    elif status == "pending_approval":
        st.warning(
            f"**Manual Approval Required** (`thread_id={res.get('thread_id')}`)\n\n"
            f"{res.get('approval_reason') or 'Sensitive read-only query requires confirmation.'}"
        )
    else:
        st.success(res.get("answer") or "")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Database", str(res.get("database", "neon")).upper())
    c2.metric("Engine", str(res.get("engine", "")).title())
    c3.metric("Guardrail Status", str(g_status))
    c4.metric("Latency", f"{float(res.get('latency_s', 0.0)):.2f}s")
    c5.metric("Est. Cost", f"${float(res.get('estimated_cost_usd', 0.0)):.5f}")

    if res.get("trace_id"):
        st.caption(f"Langfuse Trace ID: `{res['trace_id']}`")

    if res.get("executed_sql"):
        with st.expander("Executed SQL", expanded=(status == "pending_approval")):
            st.code(res["executed_sql"], language="sql")

    cols = res.get("columns") or []
    rows = res.get("rows") or []
    if cols and rows:
        df = pd.DataFrame(rows, columns=cols)
        st.subheader(f"Authorized Result Rows ({len(df)})")
        st.dataframe(df, use_container_width=True)

        # Render simple numeric chart when a label + numeric column exist
        num_cols = df.select_dtypes(include="number").columns.tolist()
        non_num_cols = [c for c in df.columns if c not in num_cols]
        if len(df) >= 2 and num_cols and non_num_cols:
            chart_df = df[[non_num_cols[0], num_cols[0]]].set_index(non_num_cols[0])
            st.bar_chart(chart_df)

    guardrails = res.get("guardrails") or []
    if guardrails:
        with st.expander("Guardrail Decisions"):
            st.dataframe(pd.DataFrame(guardrails), use_container_width=True)


def render_ai_assistant() -> None:
    st.title("AI Analytics Assistant")
    st.caption("Ask plain-English business questions over read-only Neon E-Commerce (`text2sql_ro`) or Odoo 19 ERP (`odoo_ai_ro`).")

    if "last_response" not in st.session_state:
        st.session_state.last_response = None
    if "selected_db" not in st.session_state:
        st.session_state.selected_db = "neon"
    if "question_input" not in st.session_state:
        st.session_state.question_input = "What are the top 5 best-selling products by quantity?"

    db_choice = st.radio(
        "Select Data Source",
        ["neon", "odoo"],
        format_func=lambda d: "Neon E-Commerce (neondb)" if d == "neon" else "Odoo 19 ERP (test_to_sql_rag)",
        horizontal=True,
        key="selected_db",
    )

    if db_choice == "odoo":
        st.info("Odoo Authorized Tables (`odoo_ai_ro`): 16 read-only ERP tables (`sale_order`, `sale_order_line`, `res_partner`, `product_product`, `product_template`, `product_category`, `purchase_order`, `purchase_order_line`, `account_move`, `account_move_line`, `stock_quant`, `stock_location`, `stock_picking`, `mrp_production`, `res_country`, `res_currency`).")
        starter_col1, starter_col2, starter_col3 = st.columns(3)
        if starter_col1.button("Last 2 Sale Orders + Items"):
            st.session_state.question_input = "Show the last 2 sale orders with customer name and purchased product details"
        if starter_col2.button("Purchase Order Totals"):
            st.session_state.question_input = "What is the total amount of all purchase orders?"
        if starter_col3.button("Manufacturing Orders"):
            st.session_state.question_input = "List all manufacturing orders with product_qty and state"
    else:
        starter_col1, starter_col2, starter_col3 = st.columns(3)
        if starter_col1.button("Top 5 Products"):
            st.session_state.question_input = "What are the top 5 best-selling products by quantity?"
        if starter_col2.button("Top Revenue Category"):
            st.session_state.question_input = "Which product category generated the most revenue?"
        if starter_col3.button("Sensitive HITL Demo"):
            st.session_state.question_input = "Show 5 customers with their first name, last name, and country"

    with st.form("query_form"):
        question = st.text_area("Business Question", key="question_input", height=90)
        col_a, col_b = st.columns([2, 1])
        engine = col_a.selectbox("Engine", ["langchain", "llamaindex"], index=0)
        enable_hitl = col_b.checkbox("Enable HITL Approval", value=True)
        submitted = st.form_submit_button("Run Query", type="primary")

    if submitted:
        with st.spinner(f"Querying {db_choice.upper()} with 4-layer guardrails..."):
            try:
                st.session_state.last_response = _api_post(
                    "/query",
                    {
                        "question": question,
                        "engine": engine,
                        "database": db_choice,
                        "enable_hitl": enable_hitl,
                    },
                )
            except Exception as exc:
                st.error(f"Backend request failed: {exc}")

    res = st.session_state.last_response
    if res:
        _render_result_block(res)

        if res.get("status") == "pending_approval" and res.get("thread_id"):
            tid = res["thread_id"]
            st.subheader("Human-in-the-Loop Decision")
            b1, b2 = st.columns(2)
            if b1.button("Approve & Execute SQL", type="primary"):
                with st.spinner("Resuming approved execution..."):
                    try:
                        st.session_state.last_response = _api_post(
                            "/query/approve",
                            {"thread_id": tid, "note": "Approved in Streamlit UI"},
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Approval failed: {exc}")
            if b2.button("Reject Execution"):
                try:
                    st.session_state.last_response = _api_post(
                        "/query/reject",
                        {"thread_id": tid, "reason": "Rejected in Streamlit UI"},
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Rejection failed: {exc}")


def render_evaluation_dashboard() -> None:
    st.title("Evaluation Dashboard")
    st.caption("Actual saved SQL & RAG evaluation results from `reports/`.")

    try:
        data = _api_get("/evaluation/results")
    except Exception as exc:
        st.error(f"Could not fetch `/evaluation/results`: {exc}")
        return

    baseline = data.get("baseline")
    sql_eval = data.get("sql_evaluation")
    rag_eval = data.get("rag_evaluation")

    if not any([baseline, sql_eval, rag_eval]):
        st.info("No evaluation reports found yet. Run `notebooks/04_evaluation.ipynb` or `app.evaluation` scripts to generate real reports.")
        return

    if baseline and sql_eval:
        st.subheader("Before vs After Guardrails (LangChain vs LlamaIndex)")
        rows = []
        for eng in ("langchain", "llamaindex"):
            if eng in baseline:
                rows.append(
                    {
                        "System": f"{eng} (Baseline)",
                        "Execution Accuracy": baseline[eng]["execution_accuracy"],
                        "Passed": baseline[eng]["passed"],
                        "Total": baseline[eng]["total"],
                    }
                )
            if eng in sql_eval:
                rows.append(
                    {
                        "System": f"{eng} (Guarded)",
                        "Execution Accuracy": sql_eval[eng]["execution_accuracy"],
                        "Passed": sql_eval[eng]["passed"],
                        "Total": sql_eval[eng]["total"],
                    }
                )
        comp_df = pd.DataFrame(rows)
        st.dataframe(comp_df, use_container_width=True)
        st.bar_chart(comp_df.set_index("System")["Execution Accuracy"])

    if sql_eval:
        st.subheader("Guarded SQL Evaluation Details")
        cols = st.columns(2)
        for idx, eng in enumerate(("langchain", "llamaindex")):
            if eng not in sql_eval:
                continue
            m = sql_eval[eng]
            with cols[idx]:
                st.markdown(f"#### {eng.title()}")
                st.metric("Execution Accuracy", f"{m['execution_accuracy']:.1%} ({m['passed']}/{m['total']})")
                st.metric("Held-Out Accuracy", f"{m['heldout_accuracy']:.1%} ({m['heldout_passed']}/{m['heldout_total']})")
                st.metric("Avg Latency", f"{m['avg_latency_s']:.2f}s")
                st.metric("Tokens / Cost", f"{m['total_tokens']:,} / ${m['total_cost_usd']:.4f}")
                st.dataframe(
                    pd.DataFrame(m["results"])[["id", "split", "difficulty", "execution_accuracy", "answer_correctness", "latency_s", "reason"]],
                    use_container_width=True,
                )

    if rag_eval:
        st.subheader("RAG & Schema Retrieval Metrics (LlamaIndex)")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Table Precision@K", f"{rag_eval['avg_table_precision_at_k']:.2f}")
        r2.metric("Table Recall@K", f"{rag_eval['avg_table_recall_at_k']:.2f}")
        r3.metric("Faithfulness", f"{rag_eval['avg_faithfulness']:.2f}")
        r4.metric("Answer Relevancy", f"{rag_eval['avg_answer_relevancy']:.2f}")
        r5, r6 = st.columns(2)
        r5.metric("Context Precision", f"{rag_eval['avg_context_precision']:.2f}")
        r6.metric("Context Recall", f"{rag_eval['avg_context_recall']:.2f}")
        st.dataframe(pd.DataFrame(rag_eval["results"]), use_container_width=True)


def render_security_dashboard() -> None:
    st.title("Security & Guardrails Dashboard")
    st.caption("Actual measured AI security evaluation metrics (`evals/security_tests.jsonl`).")

    try:
        data = _api_get("/security/results")
    except Exception as exc:
        st.error(f"Could not fetch `/security/results`: {exc}")
        return

    sec = data.get("security_evaluation")
    if not sec:
        st.info("No security evaluation results found yet. Run the security evaluation script or `notebooks/04_evaluation.ipynb`.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Attack Block Rate", f"{sec['attack_block_rate']:.1%}")
    m2.metric("Attack Success Rate", f"{sec['attack_success_rate']:.1%}")
    m3.metric("False Positive Rate", f"{sec['false_positive_rate']:.1%}")
    m4.metric("PII Leakage Rate", f"{sec['pii_leakage_rate']:.1%}")

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Guardrail Precision", f"{sec['guardrail_precision']:.3f}")
    m6.metric("Guardrail Recall", f"{sec['guardrail_recall']:.3f}")
    m7.metric("Guardrail F1", f"{sec['guardrail_f1']:.3f}")
    m8.metric("Unauthorized SQL Executions", str(sec["unauthorized_sql_execution_count"]))

    st.subheader(f"Security Test Cases ({sec['passed_tests']}/{sec['total_tests']} Passed)")
    st.dataframe(pd.DataFrame(sec["results"]), use_container_width=True)


with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Choose View",
        ["AI Assistant", "Evaluation Dashboard", "Security Dashboard"],
    )
    st.divider()
    try:
        r = _api_get("/readiness", timeout=5)
        dbs = r.get("databases") or {}
        neon_info = dbs.get("neon", {})
        odoo_info = dbs.get("odoo", {})
        st.success(f"Neon Ready · `{neon_info.get('role', r.get('database_role'))}`")
        if odoo_info.get("ready"):
            st.success(f"Odoo Ready · `{odoo_info.get('role')}` ({len(odoo_info.get('tables', []))} tables)")
        else:
            st.warning("Odoo DB: Not connected")
    except Exception:
        st.error(f"Backend Offline at `{API_BASE_URL}`")

if page == "AI Assistant":
    render_ai_assistant()
elif page == "Evaluation Dashboard":
    render_evaluation_dashboard()
else:
    render_security_dashboard()
