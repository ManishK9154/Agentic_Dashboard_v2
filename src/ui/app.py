"""
Phase 5: the Streamlit UI. Takes a natural language question, runs it
through the Orchestrator (Phases 1-4), and renders the fixed dashboard
layout: Row 0 insight, Row 1 KPI cards, Row 2 high-level charts, Row 3
deep-dive charts, plus a collapsed diagnostics panel.

Run with:
    streamlit run src/ui/app.py

Rendering follows the same self-healing principle as the rest of the
pipeline: a single chart failing to build (a shape the deterministic
validators upstream couldn't have anticipated) falls back to a plain
table for that one tile, not a crashed page.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import streamlit as st

from config.settings import settings
from src.clients.ollama_client import OllamaClient
from src.clients.openai_client import OpenAIClient
from src.orchestrator.models import DashboardResult
from src.orchestrator.orchestrator import Orchestrator
from src.schema.catalog import build_compact_catalog, build_schema_index, render_catalog_text
from src.schema.loader import SchemaLoadError, load_semantic_schema
from src.ui.charts import ChartBuildError, build_figure
from src.formatting import format_kpi_value


SAMPLE_QUERIES = [
    "How is our store sales business performing overall?",
    "What's driving returns across our web and catalog sales channels?",
    "Which items and categories sell best through the catalog channel?",
]


st.set_page_config(page_title="Agentic Dashboard", layout="wide")


@st.cache_resource(show_spinner=False)
def load_orchestrator() -> Orchestrator | None:
    if not settings.duckdb_full_path.exists():
        # Cloud deployment (e.g. Streamlit Community Cloud) can't practically
        # ship a pre-generated multi-hundred-MB .duckdb file in the git repo
        # -- generate it on first boot instead. Community Cloud only
        # guarantees ~1GB RAM total, so TPCDS_SCALE_FACTOR should be set
        # much lower there than the local-dev default of 1 (try 0.1 or
        # smaller) -- see README's deployment section.
        with st.spinner(
            f"First run: generating TPC-DS data (scale factor {settings.tpcds_scale_factor}) "
            f"into DuckDB -- this happens once and can take a few minutes..."
        ):
            try:
                from src.db.setup_tpcds import main as generate_tpcds_data
                generate_tpcds_data()
            except Exception as e:
                st.error(f"Couldn't generate TPC-DS data on startup: {e}")
                return None
    try:
        schema = load_semantic_schema(settings.semantic_schema_full_path)
    except SchemaLoadError:
        return None
    catalog = build_compact_catalog(schema)
    catalog_text = render_catalog_text(catalog)
    schema_index = build_schema_index(schema)
    return Orchestrator(
        relationships=schema["relationships"],
        catalog_text=catalog_text,
        schema_index=schema_index,
        ollama_client=OllamaClient(),
        openai_client=OpenAIClient(),
    )


def render_kpi_row(result: DashboardResult) -> None:
    if not result.kpis:
        return
    cols = st.columns(len(result.kpis))
    for col, kpi in zip(cols, result.kpis):
        with col:
            if kpi.unavailable:
                st.metric(kpi.label, "—")
            else:
                st.metric(kpi.label, format_kpi_value(kpi.value, kpi.format))


def render_chart_tile(chart) -> None:
    if chart.unavailable:
        st.info(f"**{chart.label}**\n\nNo readable chart could be built for this data.")
        return
    try:
        fig = build_figure(chart)
        st.plotly_chart(fig, use_container_width=True)
    except ChartBuildError as e:
        st.warning(f"**{chart.label}** — couldn't render as a chart ({e}); showing raw data instead.")
        if chart.dataframe is not None:
            st.dataframe(chart.dataframe, use_container_width=True, height=280)


def render_chart_row(charts: list) -> None:
    if not charts:
        return
    cols = st.columns(len(charts))
    for col, chart in zip(cols, charts):
        with col:
            render_chart_tile(chart)


def render_diagnostics(result: DashboardResult) -> None:
    if not result.diagnostics:
        return
    record = result.diagnostics[0]
    with st.expander("Run diagnostics"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Elapsed", f"{record.get('elapsed_seconds', 0):.1f}s")
        c2.metric("LLM calls (est.)", record.get("llm_call_count_estimate", "—"))
        c3.metric("Visuals OK", record.get("n_visuals_ok", 0))
        c4.metric("Visuals failed/skipped",
                  record.get("n_visuals_failed", 0) + record.get("n_visuals_skipped_budget", 0))

        rows = []
        for v in record.get("visuals", []):
            rows.append({
                "id": v["id"], "row": v["row"], "status": v["status"],
                "filter_attempts": v.get("filter_attempts"),
                "sql_attempts": v.get("sql_attempts"),
                "error": v.get("error") or "",
            })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        for v in record.get("visuals", []):
            if v.get("sql"):
                with st.expander(f"SQL — {v['id']}", expanded=False):
                    st.code(v["sql"], language="sql")


def main() -> None:
    st.title("Agentic TPC-DS Dashboard")
    st.caption("Ask a business question about store, catalog, and web sales — the dashboard is planned and populated live.")

    orchestrator = load_orchestrator()
    if orchestrator is None:
        st.error(
            "Environment isn't ready yet. Run `python -m src.db.setup_tpcds` to generate TPC-DS data, "
            "and confirm `python scripts/verify_setup.py` is all green before using this app."
        )
        return

    if "dashboard_result" not in st.session_state:
        st.session_state.dashboard_result = None
    if "last_query" not in st.session_state:
        st.session_state.last_query = ""

    query = st.text_input("Your question", value=st.session_state.last_query,
                           placeholder="e.g. How is our store sales business performing overall?")

    cols = st.columns(len(SAMPLE_QUERIES))
    for col, sample in zip(cols, SAMPLE_QUERIES):
        if col.button(sample, use_container_width=True):
            query = sample

    run_clicked = st.button("Generate dashboard", type="primary")

    if run_clicked and query.strip():
        st.session_state.last_query = query
        with st.spinner("Planning dashboard, filtering schema, generating SQL, and writing the narrative — this can take a minute..."):
            st.session_state.dashboard_result = orchestrator.run(query)

    result: DashboardResult | None = st.session_state.dashboard_result
    if result is None:
        st.info("Enter a question above (or pick a sample) and click **Generate dashboard**.")
        return

    st.divider()
    st.subheader("Insight")
    st.write(result.insight_text)

    st.subheader("Key metrics")
    render_kpi_row(result)

    st.subheader("Overview")
    render_chart_row(result.row2_charts)

    st.subheader("Deep dive")
    render_chart_row(result.row3_charts)

    st.divider()
    render_diagnostics(result)

    if result.plan is not None:
        st.divider()
        st.subheader("Refine this dashboard")
        st.caption("This isn't a chat -- each message here modifies ONE existing chart or KPI on the dashboard above, "
                   "not a new conversation. For an unrelated question, use the box at the top instead.")
        refine_message = st.text_input(
            "What would you like to change?",
            key="refine_input",
            placeholder="e.g. show the monthly trend by quarter instead, or swap that chart for a map",
        )
        if st.button("Apply refinement") and refine_message.strip():
            with st.spinner("Figuring out which chart that refers to, then regenerating just that piece..."):
                refined = orchestrator.refine(refine_message, result.plan, result.visual_results)
            if refined.refinement_note:
                st.warning(refined.refinement_note)
                # dashboard stays as-is -- refined carries no real content in this case
            else:
                st.session_state.dashboard_result = refined
                st.rerun()


if __name__ == "__main__":
    main()
