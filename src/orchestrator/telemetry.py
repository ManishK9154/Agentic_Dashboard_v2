"""
Append-only JSONL telemetry log, one line per dashboard run. Deliberately
not a DuckDB table -- a plain JSONL file has zero write-contention risk
between concurrent Streamlit sessions and no schema migration story, and
it's still fully queryable later with
`SELECT * FROM read_json_auto('logs/telemetry.jsonl')` if you want to
analyze it in DuckDB.

This module never raises -- a telemetry write failure should never take
down a dashboard run.
"""

import json
import time
from pathlib import Path

from config.settings import settings
from src.orchestrator.models import DashboardPlan, VisualResult


def build_run_record(
    user_query: str,
    plan: DashboardPlan | None,
    visual_results: list[VisualResult],
    finalize_attempts: int,
    finalize_succeeded: bool,
    started_at: float,
) -> dict:
    elapsed_s = time.time() - started_at
    visuals = []
    for r in visual_results:
        filter_selection = None
        if r.filter_outcome and r.filter_outcome.validation:
            v = r.filter_outcome.validation
            filter_selection = {
                "tables": v.valid_tables,
                "dimensions": v.valid_dimensions,
                "metrics": v.valid_metrics,
            }
        visuals.append({
            "id": r.spec.id,
            "row": r.spec.row,
            "instruction": r.spec.instruction,
            "status": r.status,
            "filter_attempts": r.filter_outcome.attempts if r.filter_outcome else None,
            "filter_selection": filter_selection,
            "sql_attempts": r.sql_outcome.attempts if r.sql_outcome else None,
            "sql": r.sql_outcome.sql if r.sql_outcome else None,
            "error": r.error,
        })
    return {
        "timestamp": time.time(),
        "user_query": user_query,
        "elapsed_seconds": round(elapsed_s, 2),
        "plan_succeeded": plan is not None,
        "finalize_succeeded": finalize_succeeded,
        "finalize_attempts": finalize_attempts,
        "n_visuals_planned": len(plan.visuals) if plan else 0,
        "n_visuals_ok": sum(1 for r in visual_results if r.status == "ok"),
        "n_visuals_empty": sum(1 for r in visual_results if r.status == "empty"),
        "n_visuals_failed": sum(1 for r in visual_results if r.status == "failed"),
        "n_visuals_skipped_budget": sum(1 for r in visual_results if r.status == "skipped_budget"),
        "visuals": visuals,
    }


def log_run(record: dict, path: str | Path | None = None) -> None:
    path = Path(path) if path else settings.telemetry_db_full_path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except Exception:
        # telemetry must never break a dashboard run
        pass
