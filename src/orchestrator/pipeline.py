"""
Runs one VisualSpec through the full Phase 1-3 chain: Ollama semantic
filter -> deterministic join resolution -> OpenAI SQL generation and
execution -> data profiling. Each phase already owns its own retry logic
internally (see semantic_filter.py, sql_generation.py) -- this module's
only job is sequencing them and translating a failure at any stage into
a VisualResult the orchestrator can make a fallback decision about,
without ever raising.
"""

from src.agents.semantic_filter import filter_semantic_model
from src.agents.sql_generation import generate_and_execute_sql
from src.db.profiler import profile_dataframe
from src.orchestrator.models import VisualResult, VisualSpec
from src.schema.catalog import TableIndex
from src.schema.joins import resolve_join_paths


def run_visual_pipeline(
    spec: VisualSpec,
    catalog_text: str,
    schema_index: dict[str, TableIndex],
    relationships: list[dict],
    ollama_client,
    openai_client,
    db_path: str | None = None,
) -> VisualResult:
    filter_outcome = filter_semantic_model(spec.instruction, catalog_text, schema_index, ollama_client)
    if not filter_outcome.succeeded:
        return VisualResult(
            spec=spec, status="failed", filter_outcome=filter_outcome,
            error=f"semantic filter: {filter_outcome.error}",
        )

    join_plan = resolve_join_paths(filter_outcome.validation.valid_tables, relationships)
    if not join_plan.is_complete:
        return VisualResult(
            spec=spec, status="failed", filter_outcome=filter_outcome, join_plan=join_plan,
            error=f"join resolution: unreachable tables {join_plan.unreachable}",
        )

    sql_outcome = generate_and_execute_sql(
        spec.instruction, filter_outcome.validation, join_plan, schema_index, openai_client,
        db_path=db_path, is_kpi=(spec.kind == "kpi"),
    )
    if not sql_outcome.succeeded:
        return VisualResult(
            spec=spec, status="failed", filter_outcome=filter_outcome, join_plan=join_plan,
            sql_outcome=sql_outcome, error=f"sql generation: {sql_outcome.error}",
        )

    df = sql_outcome.query_result.dataframe
    profile = profile_dataframe(df)
    status = "empty" if sql_outcome.empty_result else "ok"

    return VisualResult(
        spec=spec, status=status, filter_outcome=filter_outcome, join_plan=join_plan,
        sql_outcome=sql_outcome, dataframe=df, profile=profile,
    )
