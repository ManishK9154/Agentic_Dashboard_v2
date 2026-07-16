"""
The real end-to-end test: a dashboard-level user question, all the way
through planning, per-visual dispatch, and finalization, against your
real Ollama, OpenAI, and DuckDB.

Run after scripts/test_phase3.py is green:

    python scripts/test_phase4.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings
from src.schema.loader import load_semantic_schema
from src.schema.catalog import build_compact_catalog, build_schema_index, render_catalog_text
from src.clients.ollama_client import OllamaClient
from src.clients.openai_client import OpenAIClient
from src.orchestrator.orchestrator import Orchestrator


TEST_QUERIES = [
    "How is our store sales business performing overall?",
    "What's driving returns across our web and catalog sales channels?",
]


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def print_dashboard_result(result) -> None:
    print(f"\nINSIGHT: {result.insight_text}")

    print(f"\nKPIs ({len(result.kpis)}):")
    for kpi in result.kpis:
        if kpi.unavailable:
            print(f"  [{kpi.visual_id}] {kpi.label}: UNAVAILABLE")
        else:
            print(f"  [{kpi.visual_id}] {kpi.label}: {kpi.value} ({kpi.format})")

    print(f"\nRow 2 charts ({len(result.row2_charts)}):")
    for c in result.row2_charts:
        if c.unavailable:
            print(f"  [{c.visual_id}] {c.label}: UNAVAILABLE (no valid chart type/column for this data)")
        else:
            print(f"  [{c.visual_id}] {c.title} -- {c.chart_type} (x={c.x}, y={c.y}, color_by={c.color_by})")

    print(f"\nRow 3 charts ({len(result.row3_charts)}):")
    for c in result.row3_charts:
        if c.unavailable:
            print(f"  [{c.visual_id}] {c.label}: UNAVAILABLE (no valid chart type/column for this data)")
        else:
            print(f"  [{c.visual_id}] {c.title} -- {c.chart_type} (x={c.x}, y={c.y}, color_by={c.color_by})")

    if result.diagnostics:
        d = result.diagnostics[0]
        print(f"\nDiagnostics: elapsed={d.get('elapsed_seconds')}s "
              f"llm_calls~={d.get('llm_call_count_estimate')} "
              f"visuals: ok={d.get('n_visuals_ok')} empty={d.get('n_visuals_empty')} "
              f"failed={d.get('n_visuals_failed')} skipped={d.get('n_visuals_skipped_budget')}")
        print(f"\nPer-visual instructions and generated SQL (for sanity-checking semantic correctness --")
        print(f"a chart executing successfully doesn't guarantee it answers the right question):")
        for v in d.get("visuals", []):
            print(f"\n  [{v['id']}] ({v['row']}) status={v['status']}")
            print(f"    instruction: {v['instruction']}")
            if v.get("filter_selection"):
                print(f"    phase 2 selected: {v['filter_selection']}")
            if v.get("sql"):
                print(f"    sql: {v['sql']}")
            if v["status"] != "ok":
                print(f"    error: {v['error']}")


def main() -> None:
    section("Setup")
    schema = load_semantic_schema(settings.semantic_schema_full_path)
    catalog = build_compact_catalog(schema)
    catalog_text = render_catalog_text(catalog)
    schema_index = build_schema_index(schema)
    ollama = OllamaClient()
    openai = OpenAIClient()

    orchestrator = Orchestrator(
        relationships=schema["relationships"],
        catalog_text=catalog_text,
        schema_index=schema_index,
        ollama_client=ollama,
        openai_client=openai,
    )

    for query in TEST_QUERIES:
        section(f"Query: {query!r}")
        result = orchestrator.run(query)
        print_dashboard_result(result)

    section("Done")
    print(f"Telemetry log: {settings.telemetry_db_full_path}")


if __name__ == "__main__":
    main()
