"""
Runs the Ollama semantic filter agent against your real local Ollama
server for a handful of realistic per-visual instructions, then feeds a
successful result straight into Phase 1's join resolver -- proving the
two phases work together, not just independently.

Run after scripts/verify_setup.py is green:

    python scripts/test_phase2.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings
from src.schema.loader import load_semantic_schema
from src.schema.catalog import build_compact_catalog, build_schema_index, render_catalog_text
from src.schema.joins import resolve_join_paths
from src.clients.ollama_client import OllamaClient
from src.agents.semantic_filter import filter_semantic_model


# A mix of easy, multi-table, and intentionally awkward instructions --
# the kind of thing the orchestrator (Phase 4) will hand this agent one
# at a time, already scoped to a single visual.
TEST_INSTRUCTIONS = [
    "monthly trend of total store net profit, last 3 years",
    "top 10 items by total catalog sales revenue",
    "breakdown of web returns by return reason",
    "average discount amount by store class (large, medium, small)",
    "total store sales by customer state",
]


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def main() -> None:
    section("Setup")
    schema = load_semantic_schema(settings.semantic_schema_full_path)
    catalog = build_compact_catalog(schema)
    catalog_text = render_catalog_text(catalog)
    index = build_schema_index(schema)
    client = OllamaClient()
    print(f"Catalog text: ~{len(catalog_text) // 4} tokens, {len(catalog)} tables")
    print(f"Ollama model: {settings.ollama_model}")

    results = []
    for instruction in TEST_INSTRUCTIONS:
        section(f"Instruction: {instruction!r}")
        outcome = filter_semantic_model(instruction, catalog_text, index, client)
        results.append((instruction, outcome))

        print(f"succeeded={outcome.succeeded}  attempts={outcome.attempts}  "
              f"latency={outcome.total_latency_ms:.0f}ms")
        if outcome.error:
            print(f"error: {outcome.error}")
        print(f"tables:     {outcome.validation.valid_tables}")
        print(f"dimensions: {outcome.validation.valid_dimensions}")
        print(f"metrics:    {outcome.validation.valid_metrics}")
        if outcome.validation.warnings:
            print(f"warnings:   {outcome.validation.warnings}")

        if outcome.succeeded and len(outcome.validation.valid_tables) > 1:
            plan = resolve_join_paths(outcome.validation.valid_tables, schema["relationships"])
            print(f"\njoin plan -- anchor: {plan.anchor_table}")
            for hop in plan.hops:
                tag = "AMBIGUOUS" if hop.is_ambiguous else "ok"
                print(f"  {hop.from_table} -> {hop.to_table} [{tag}]")
            if not plan.is_complete:
                print(f"  unreachable: {plan.unreachable}")

    section("Summary")
    n_success = sum(1 for _, o in results if o.succeeded)
    n_first_try = sum(1 for _, o in results if o.succeeded and o.attempts == 1)
    avg_latency = sum(o.total_latency_ms for _, o in results) / len(results)
    print(f"{n_success}/{len(results)} succeeded ({n_first_try} on first try)")
    print(f"Average total latency per instruction: {avg_latency:.0f}ms")
    for instruction, outcome in results:
        status = "OK" if outcome.succeeded else "FAILED"
        print(f"  [{status:6}] attempts={outcome.attempts}  {instruction}")


if __name__ == "__main__":
    main()
