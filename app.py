from __future__ import annotations

import requests
import streamlit as st

from pharmasage.pipeline import run_pipeline, run_scenario
from pharmasage.storage import init_db, seed_baseline_if_needed
from pharmasage.ui import (
    inject_css,
    render_flow,
    render_header,
    render_result,
    render_run_controls,
    render_sidebar,
)


st.set_page_config(
    page_title="PharmaSage - Dynamic R&D Risk Monitor",
    page_icon="PS",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    inject_css()
    init_db()
    seed_baseline_if_needed()

    query, pubmed_limit, deepseek_key, umls_key = render_sidebar()
    render_header()
    render_flow()
    live_clicked, stable_clicked, resonance_clicked, flash_clicked = render_run_controls()

    if "result" not in st.session_state:
        st.session_state.result = run_scenario("resonance")

    if live_clicked:
        if not query.strip():
            st.warning("Enter a query before running the live pipeline.")
        else:
            try:
                st.session_state.result = run_pipeline(query, pubmed_limit, deepseek_key, umls_key)
            except requests.RequestException as exc:
                st.error(f"Live PubMed/UMLS source call failed: {exc}")
    elif stable_clicked:
        st.session_state.result = run_scenario("stable")
    elif resonance_clicked:
        st.session_state.result = run_scenario("resonance")
    elif flash_clicked:
        st.session_state.result = run_scenario("flash")

    render_result(st.session_state.result)


if __name__ == "__main__":
    main()
