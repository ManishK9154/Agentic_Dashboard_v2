"""
Exercises the full deterministic core end to end against your real TPC-DS
DuckDB file, with NO LLM calls involved. This simulates what a validated,
Ollama-filtered instruction would look like for one visual ("monthly trend
of total store net profit"), then runs it all the way through to a
rendered chart-type decision.

Run after `python -m src.db.setup_tpcds` and `python scripts/verify_setup.py`
are both green:

    python scripts/test_phase1.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings
from src.schema.loader import load_semantic_schema
from src.schema.catalog import build_compact_catalog, build_schema_index, render_catalog_text
from src.schema.validator import validate_structure, validate_filtered_schema
from src.schema.joins import resolve_join_paths
from src.db.executor import execute_guarded_query
from src.db.profiler import profile_dataframe, allowed_chart_types


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def main() -> None:
    section("1. Load schema + build catalog/index")
    schema = load_semantic_schema(settings.semantic_schema_full_path)
    catalog = build_compact_catalog(schema)
    index = build_schema_index(schema)
    print(f"Loaded {len(catalog)} tables into the compact catalog.")
    print("Sample catalog text for STORE_SALES + DATE_DIM:\n")
    print(render_catalog_text(catalog, ["STORE_SALES", "DATE_DIM"]))

    section("2. Simulate a validated Ollama filter output")
    # In the real pipeline this dict comes from Ollama, scoped to one
    # visual's instruction (e.g. "monthly trend of total store net profit,
    # last 3 years"). Hardcoded here since Phase 2 (the Ollama agent)
    # doesn't exist yet -- this is purely testing what happens AFTER that
    # call returns.
    simulated_ollama_output = {
        "tables": ["STORE_SALES", "DATE_DIM"],
        "dimensions": {"DATE_DIM": ["D_YEAR", "D_MOY"]},
        "metrics": {"STORE_SALES": ["SS_NET_PROFIT"]},
    }
    structural_problems = validate_structure(simulated_ollama_output)
    print(f"Structural problems: {structural_problems or 'none'}")

    validation = validate_filtered_schema(simulated_ollama_output, index)
    print(f"Valid tables: {validation.valid_tables}")
    print(f"Valid dimensions: {validation.valid_dimensions}")
    print(f"Valid metrics: {validation.valid_metrics}")
    print(f"Warnings: {validation.warnings or 'none'}")
    print(f"Usable: {validation.is_usable}")
    if not validation.is_usable:
        print("Not usable -- in the real pipeline this triggers a retry/fallback. Stopping demo.")
        return

    section("3. Resolve join path")
    plan = resolve_join_paths(validation.valid_tables, schema["relationships"])
    print(f"Anchor table: {plan.anchor_table}")
    for hop in plan.hops:
        tag = "AMBIGUOUS" if hop.is_ambiguous else "ok"
        print(f"  {hop.from_table} -> {hop.to_table} [{tag}]")
        for c in hop.candidates:
            print(f"      via {c.relationship_name}: {c.columns}")
    if not plan.is_complete:
        print(f"Unreachable tables: {plan.unreachable} -- would trigger fallback in real pipeline.")
        return

    section("4. Build SQL manually (SQL agent doesn't exist yet -- Phase 2)")
    # This mirrors exactly what the SQL agent will need to produce: use the
    # validated metric's real expr, the validated dimensions, and the
    # resolved join.
    metric_expr = index["STORE_SALES"].metrics["SS_NET_PROFIT"]  # e.g. 'sum(SS_NET_PROFIT)'
    join = plan.hops[0].candidates[0]
    sql = f"""
        SELECT d.D_YEAR, d.D_MOY, {metric_expr.replace('SS_NET_PROFIT', 's.SS_NET_PROFIT')} AS total_net_profit
        FROM STORE_SALES s
        JOIN DATE_DIM d ON s.{join.columns[0][0]} = d.{join.columns[0][1]}
        WHERE d.D_YEAR >= 2001
        GROUP BY d.D_YEAR, d.D_MOY
        ORDER BY d.D_YEAR, d.D_MOY
    """.strip()
    print(sql)

    section("5. Execute through the guarded executor")
    result = execute_guarded_query(sql)
    if not result.success:
        print(f"Query failed: {result.error}")
        return
    print(f"Success in {result.elapsed_ms:.1f}ms, {result.row_count} rows, truncated={result.truncated}")
    print(result.dataframe.head(10).to_string(index=False))

    section("6. Profile the result + determine allowed chart types")
    profile = profile_dataframe(result.dataframe)
    print(f"Column roles: {[(c.name, c.role) for c in profile.columns]}")
    print(f"has_time_series: {profile.has_time_series}")
    print(f"Row 2 allowed chart types: {allowed_chart_types(profile, 'row2')}")
    print(f"Row 3 allowed chart types: {allowed_chart_types(profile, 'row3')}")

    section("Phase 1 deterministic core: all pieces work end to end")


if __name__ == "__main__":
    main()
