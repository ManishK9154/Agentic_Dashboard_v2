"""
The real test: one visual instruction, all the way from natural language
to executed SQL against your real TPC-DS data, chaining every phase
built so far.

    instruction
      -> Phase 2: Ollama semantic filter (validated against real schema)
      -> Phase 1: join-path resolver (deterministic)
      -> Phase 3: OpenAI SQL generation (validated by real DuckDB execution)

Run after scripts/test_phase2.py is green:

    python scripts/test_phase3.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings
from src.schema.loader import load_semantic_schema
from src.schema.catalog import build_compact_catalog, build_schema_index, render_catalog_text
from src.schema.joins import resolve_join_paths
from src.clients.ollama_client import OllamaClient
from src.clients.openai_client import OpenAIClient
from src.agents.semantic_filter import filter_semantic_model
from src.agents.sql_generation import generate_and_execute_sql


TEST_INSTRUCTIONS = [
    "monthly trend of total store net profit, last 3 years",
    "top 10 items by total catalog sales revenue",
    "breakdown of web returns by return reason",
    "total store sales by customer state",
]


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def run_one(instruction: str, catalog_text: str, schema_index: dict,
            relationships: list[dict], ollama: OllamaClient, openai: OpenAIClient) -> bool:
    print(f"\nInstruction: {instruction!r}")

    filter_outcome = filter_semantic_model(instruction, catalog_text, schema_index, ollama)
    print(f"  [Phase 2] succeeded={filter_outcome.succeeded} attempts={filter_outcome.attempts} "
          f"latency={filter_outcome.total_latency_ms:.0f}ms")
    if not filter_outcome.succeeded:
        print(f"  [Phase 2] FAILED: {filter_outcome.error}")
        return False
    print(f"  [Phase 2] tables={filter_outcome.validation.valid_tables} "
          f"dimensions={filter_outcome.validation.valid_dimensions} "
          f"metrics={filter_outcome.validation.valid_metrics}")
    if filter_outcome.validation.warnings:
        print(f"  [Phase 2] warnings: {filter_outcome.validation.warnings}")

    plan = resolve_join_paths(filter_outcome.validation.valid_tables, relationships)
    if not plan.is_complete:
        print(f"  [Phase 1] FAILED: unreachable tables {plan.unreachable}")
        return False
    print(f"  [Phase 1] anchor={plan.anchor_table} hops={len(plan.hops)} "
          f"ambiguous={plan.has_ambiguity}")

    sql_outcome = generate_and_execute_sql(
        instruction, filter_outcome.validation, plan, schema_index, openai,
    )
    print(f"  [Phase 3] succeeded={sql_outcome.succeeded} attempts={sql_outcome.attempts} "
          f"latency={sql_outcome.total_latency_ms:.0f}ms")
    if not sql_outcome.succeeded:
        print(f"  [Phase 3] FAILED: {sql_outcome.error}")
        print(f"  [Phase 3] last SQL attempted:\n{sql_outcome.sql}")
        return False

    print(f"  [Phase 3] SQL:\n{sql_outcome.sql}")
    if sql_outcome.empty_result:
        print(f"  [Phase 3] WARNING: query executed but returned 0 rows even after retries "
              f"-- likely a filter issue, check the WHERE clause")
    df = sql_outcome.query_result.dataframe
    print(f"  [Phase 3] {sql_outcome.query_result.row_count} rows returned:")
    print(df.head(5).to_string(index=False))
    return True


def main() -> None:
    section("Setup")
    schema = load_semantic_schema(settings.semantic_schema_full_path)
    catalog = build_compact_catalog(schema)
    catalog_text = render_catalog_text(catalog)
    schema_index = build_schema_index(schema)
    ollama = OllamaClient()
    openai = OpenAIClient()
    print(f"Ollama model: {settings.ollama_model}")
    print(f"OpenAI SQL model: {settings.openai_model_sql}")

    results = []
    for instruction in TEST_INSTRUCTIONS:
        section("Full chain")
        ok = run_one(instruction, catalog_text, schema_index, schema["relationships"], ollama, openai)
        results.append((instruction, ok))

    section("Summary")
    n_ok = sum(1 for _, ok in results if ok)
    print(f"{n_ok}/{len(results)} instructions made it end to end (Phase 2 -> Phase 1 -> Phase 3)")
    for instruction, ok in results:
        print(f"  [{'OK' if ok else 'FAILED':6}] {instruction}")


if __name__ == "__main__":
    main()
