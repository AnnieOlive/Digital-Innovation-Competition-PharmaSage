from __future__ import annotations

import os
import textwrap

import altair as alt
import pandas as pd
import streamlit as st

from .models import AGENT_ROLES, DIMENSIONS, PipelineResult, SCENARIOS
from .storage import DB_PATH, keyword_search, read_ledger
from .vector_db import search_vectors


def inject_css() -> None:
    st.markdown(
        """
        <style>
            [data-testid="stAppViewContainer"] { background: #0b1020; color: #e5e7eb; }
            [data-testid="stSidebar"] { background: #111827; border-right: 1px solid #263244; }
            [data-testid="stHeader"] { background: #0b1020; }
            h1, h2, h3 { color: #bfdbfe !important; letter-spacing: 0; }
            .hero { border-bottom: 1px solid #263244; padding-bottom: 18px; margin-bottom: 18px; }
            .subtle { color: #9ca3af; font-size: 0.95rem; }
            .badge-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
            .badge { border: 1px solid #334155; border-radius: 6px; color: #dbeafe; padding: 5px 8px; background: #111827; font-size: 0.78rem; }
            .panel { border: 1px solid #263244; border-radius: 8px; background: #111827; padding: 16px; margin: 10px 0; }
            .panel h4 { margin-top: 0; color: #93c5fd; }
            .stable { border-left: 4px solid #22c55e; }
            .mode1 { border-left: 4px solid #f59e0b; }
            .mode2 { border-left: 4px solid #ef4444; }
            .log-line { background: #020617; border-left: 3px solid #38bdf8; border-radius: 5px; color: #bae6fd; font-family: Consolas, monospace; font-size: 0.78rem; margin: 6px 0; padding: 8px 10px; }
            .flow-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; }
            .flow-step { border: 1px solid #334155; border-radius: 8px; background: #0f172a; padding: 10px; min-height: 108px; }
            .flow-step strong { color: #f8fafc; display: block; margin-bottom: 5px; }
            @media (max-width: 900px) { .flow-grid { grid-template-columns: 1fr; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, int, str, str]:
    with st.sidebar:
        st.header("Live pipeline")
        default_query = "oncology phase III trial adverse event FDA safety"
        query = st.text_area("Clinical / biomedical query", default_query, height=95)
        pubmed_limit = st.slider("PubMed clinical records", min_value=1, max_value=10, value=5)
        deepseek_key = st.text_input(
            "DeepSeek API key",
            value=os.getenv("DEEPSEEK_API_KEY", ""),
            type="password",
            help="Can also be set as DEEPSEEK_API_KEY.",
        )
        umls_key = st.text_input(
            "UMLS API key",
            value=os.getenv("UMLS_API_KEY", ""),
            type="password",
            help="Can also be set as UMLS_API_KEY.",
        )
        st.caption("The public demo implements PubMed for the clinical/biomedical stream. The full design also includes regulatory, market, and supply-chain streams, which need source-specific connectors or company data access.")
        return query, pubmed_limit, deepseek_key, umls_key


def render_header() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>PharmaSage</h1>
            <div class="subtle">Dynamic Risk Monitoring Station for Pharmaceutical R&D</div>
            <div class="badge-row">
                <span class="badge">Anti-hallucination dual storage</span>
                <span class="badge">Single LLM call</span>
                <span class="badge">SQL + vector DB</span>
                <span class="badge">L3 norm aggregation</span>
                <span class="badge">SMA delta baseline</span>
                <span class="badge">PubMed clinical adapter</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_flow() -> None:
    st.markdown("### Agentic Pipeline")
    st.markdown(
        """
        <div class="flow-grid">
            <div class="flow-step"><strong>1. Externalities</strong>Capture chaotic clinical, regulatory, market, and supply-chain signals; PubMed is the public clinical adapter.</div>
            <div class="flow-step"><strong>2. Deterministic pipeline</strong>Convert isolated events into structured risk scores before synthesis.</div>
            <div class="flow-step"><strong>3. Dual storage</strong>Store SQL risk ledgers plus raw/vector evidence anchors for anti-hallucination grounding.</div>
            <div class="flow-step"><strong>4. Shock engine</strong>Use L3 aggregation and SMA-7 delta logic to detect resonance and flash risk.</div>
            <div class="flow-step"><strong>5. Single-call advisory</strong>Send anchored evidence to DeepSeek once for concise R&D risk synthesis.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Agent responsibilities"):
        st.dataframe(
            pd.DataFrame(AGENT_ROLES, columns=["agent", "responsibility"]),
            use_container_width=True,
            hide_index=True,
        )


def render_run_controls() -> tuple[bool, bool, bool, bool]:
    st.markdown("### Run Controls")
    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1])
    live_clicked = c1.button("Run live PubMed clinical source", type="primary", use_container_width=True)
    stable_clicked = c2.button(SCENARIOS["stable"].label, use_container_width=True)
    resonance_clicked = c3.button(SCENARIOS["resonance"].label, use_container_width=True)
    flash_clicked = c4.button(SCENARIOS["flash"].label, use_container_width=True)
    return live_clicked, stable_clicked, resonance_clicked, flash_clicked


def render_metrics(result: PipelineResult) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Daily risk total", f"{result.daily_score:.1f}")
    c2.metric("SMA-7 baseline", f"{result.sma_7d:.1f}")
    c3.metric("Delta shock index", f"{result.delta:.1f}")
    c4.metric("Alert mode", result.mode)


def render_charts(result: PipelineResult) -> None:
    ledger = read_ledger()
    if ledger.empty:
        return
    st.markdown("### Risk Landscape")
    chart_df = ledger.tail(30).copy()
    chart = (
        alt.Chart(chart_df)
        .transform_fold(["daily_score", "sma_7d"], as_=["series", "score"])
        .mark_line(point=True)
        .encode(
            x=alt.X("created_at:T", title=None, axis=alt.Axis(format="%m-%d %H:%M")),
            y=alt.Y("score:Q", title="Risk score", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("series:N", title=None),
            tooltip=["created_at:T", "mode:N", "daily_score:Q", "sma_7d:Q", "delta:Q", "query:N"],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, use_container_width=True)

    score_df = pd.DataFrame([{"dimension": k, "score": v} for k, v in result.scores.items()])
    bars = (
        alt.Chart(score_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("dimension:N", title=None, sort=DIMENSIONS),
            y=alt.Y("score:Q", title="Dimension score", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("score:Q", scale=alt.Scale(range=["#22c55e", "#f59e0b", "#ef4444"]), legend=None),
            tooltip=["dimension:N", "score:Q"],
        )
        .properties(height=240)
    )
    st.altair_chart(bars, use_container_width=True)


def render_advisory(result: PipelineResult) -> None:
    css_class = "stable"
    if result.mode == "Mode 1":
        css_class = "mode1"
    elif result.mode == "Mode 2":
        css_class = "mode2"
    run_type = "Live open-source run" if result.live_run else "Final presentation replay"
    st.markdown("### Advisory Synthesis")
    st.markdown(
        f"""
        <div class="panel {css_class}">
            <h4>{run_type}: {result.mode}</h4>
            <p><strong>Query:</strong> {result.query}</p>
            <p><strong>Synthesis:</strong> {result.synthesis}</p>
            <p><strong>Recommended action:</strong> {result.action}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_evidence(result: PipelineResult) -> None:
    st.markdown("### Evidence Anchors")
    rows = [
        {
            "source": item.source,
            "title": item.title,
            "url": item.url,
            "umls_term": item.term,
            "cui": item.cui,
            "text_preview": textwrap.shorten(item.text, width=240, placeholder="..."),
        }
        for item in result.evidence
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("SQLite ledger preview"):
        preview = read_ledger().tail(10)
        st.dataframe(preview, use_container_width=True, hide_index=True)

    with st.expander("Keyword search in evidence store"):
        term = st.text_input("Keyword", value="", key="keyword_search")
        if term:
            st.dataframe(keyword_search(term), use_container_width=True, hide_index=True)

    with st.expander("Vector similarity search"):
        vector_query = st.text_input("Semantic-style vector query", value="", key="vector_search")
        if vector_query:
            st.dataframe(search_vectors(DB_PATH, vector_query), use_container_width=True, hide_index=True)


def render_logs(result: PipelineResult) -> None:
    st.markdown("### Agent Log")
    for line in result.logs:
        st.markdown(f"<div class='log-line'>{line}</div>", unsafe_allow_html=True)


def render_result(result: PipelineResult) -> None:
    render_metrics(result)
    render_charts(result)
    left, right = st.columns([1.25, 1])
    with left:
        render_advisory(result)
        render_evidence(result)
    with right:
        render_logs(result)
