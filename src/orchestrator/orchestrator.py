"""
The orchestrator: plan -> dispatch each visual through the Phase 1-3
pipeline under a circuit breaker -> finalize -> DashboardResult.

Failure handling at every stage degrades rather than crashes:
  - planning fails after retries       -> return a DashboardResult carrying just an error message
  - a visual fails                     -> that one visual is marked "failed", the rest continue
  - LLM call / time budget exhausted   -> remaining visuals are marked "skipped_budget", already-run ones still finalize
  - finalize fails after retries       -> deterministic fallback builds a minimal dashboard from raw data, no LLM narrative

Every run is logged to the telemetry JSONL regardless of outcome.
"""

import time

from config.settings import settings
from src.db.profiler import allowed_chart_types
from src.formatting import abbreviate_numbers_in_text
from src.orchestrator.finalizer import extract_kpi_value, finalize_dashboard
from src.orchestrator.models import ChartResult, DashboardPlan, DashboardResult, KPIResult, VisualResult, VisualSpec
from src.orchestrator.pipeline import run_visual_pipeline
from src.orchestrator.planner import plan_dashboard
from src.orchestrator.refiner import route_refinement
from src.orchestrator.telemetry import build_run_record, log_run
from src.schema.catalog import TableIndex


class Orchestrator:
    def __init__(
        self,
        relationships: list[dict],
        catalog_text: str,
        schema_index: dict[str, TableIndex],
        ollama_client,
        openai_client,
        db_path: str | None = None,
    ):
        self.relationships = relationships
        self.catalog_text = catalog_text
        self.schema_index = schema_index
        self.ollama_client = ollama_client
        self.openai_client = openai_client
        self.db_path = db_path

    def run(self, user_query: str) -> DashboardResult:
        started_at = time.time()

        planning_outcome = plan_dashboard(user_query, self.openai_client)
        if not planning_outcome.succeeded:
            record = build_run_record(user_query, None, [], 0, False, started_at)
            log_run(record)
            return DashboardResult(
                insight_text=f"Couldn't plan a dashboard for this question: {planning_outcome.error}",
                diagnostics=[record],
            )

        plan = planning_outcome.plan
        llm_call_count = planning_outcome.attempts
        visual_results: list[VisualResult] = []

        for spec in plan.visuals:
            elapsed = time.time() - started_at
            over_call_budget = llm_call_count >= settings.max_llm_calls_per_run
            over_time_budget = elapsed > settings.pipeline_timeout_seconds
            if over_call_budget or over_time_budget:
                if over_call_budget:
                    reason = (f"LLM call budget exhausted: {llm_call_count} calls used, "
                              f"limit is MAX_LLM_CALLS_PER_RUN={settings.max_llm_calls_per_run}")
                else:
                    reason = (f"Time budget exhausted: {elapsed:.1f}s elapsed, "
                              f"limit is PIPELINE_TIMEOUT_SECONDS={settings.pipeline_timeout_seconds}")
                visual_results.append(VisualResult(spec=spec, status="skipped_budget", error=reason))
                continue

            result = run_visual_pipeline(
                spec, self.catalog_text, self.schema_index, self.relationships,
                self.ollama_client, self.openai_client, db_path=self.db_path,
            )
            visual_results.append(result)

            if result.filter_outcome:
                llm_call_count += result.filter_outcome.attempts
            if result.sql_outcome:
                llm_call_count += result.sql_outcome.attempts

        finalize_outcome = finalize_dashboard(user_query, plan, visual_results, self.openai_client)
        llm_call_count += finalize_outcome.attempts

        record = build_run_record(user_query, plan, visual_results,
                                   finalize_outcome.attempts, finalize_outcome.succeeded, started_at)
        record["llm_call_count_estimate"] = llm_call_count
        log_run(record)

        if not finalize_outcome.succeeded:
            result = self._deterministic_fallback(plan, visual_results, finalize_outcome.error)
        else:
            result = finalize_outcome.result

        result.diagnostics = [record]
        result.plan = plan
        result.visual_results = visual_results
        return result

    def refine(self, user_message: str, plan, visual_results: list[VisualResult]) -> DashboardResult:
        """Applies a follow-up message to ONE existing visual on an
        already-generated dashboard: routes the message to a visual id,
        rewrites that visual's instruction, re-runs the Phase 1-3
        pipeline for just that visual, then re-runs finalize across ALL
        visuals (the unchanged ones plus the updated one) so chart specs
        and the insight narrative stay consistent with the change.

        Stateless by design -- `plan` and `visual_results` come from a
        previous DashboardResult's own `.plan`/`.visual_results` fields,
        not from anything the Orchestrator itself remembers, since this
        instance is shared across every user of the app.
        """
        started_at = time.time()

        route_outcome = route_refinement(user_message, plan, self.openai_client)
        if not route_outcome.succeeded:
            record = build_run_record(user_message, plan, visual_results, 0, False, started_at)
            log_run(record)
            return DashboardResult(
                insight_text="",  # filled in by caller from the previous result -- see app.py
                diagnostics=[record], plan=plan, visual_results=visual_results,
                refinement_note=f"Couldn't process that follow-up: {route_outcome.error}",
            )

        if route_outcome.visual_id is None:
            record = build_run_record(user_message, plan, visual_results, 0, False, started_at)
            log_run(record)
            return DashboardResult(
                insight_text="", diagnostics=[record], plan=plan, visual_results=visual_results,
                refinement_note=(route_outcome.reason
                                  or "Couldn't match that to a specific chart or KPI on this dashboard."),
            )

        target_spec = next(v for v in plan.visuals if v.id == route_outcome.visual_id)
        updated_spec = VisualSpec(id=target_spec.id, row=target_spec.row, kind=target_spec.kind,
                                   label=target_spec.label, instruction=route_outcome.new_instruction)

        updated_result = run_visual_pipeline(
            updated_spec, self.catalog_text, self.schema_index, self.relationships,
            self.ollama_client, self.openai_client, db_path=self.db_path,
        )

        new_visual_results = [
            updated_result if r.spec.id == updated_spec.id else r for r in visual_results
        ]
        new_plan = DashboardPlan(
            insight_focus=plan.insight_focus,
            visuals=[updated_spec if v.id == updated_spec.id else v for v in plan.visuals],
        )

        finalize_outcome = finalize_dashboard(user_message, new_plan, new_visual_results, self.openai_client)

        record = build_run_record(user_message, new_plan, new_visual_results,
                                   finalize_outcome.attempts, finalize_outcome.succeeded, started_at)
        log_run(record)

        if not finalize_outcome.succeeded:
            result = self._deterministic_fallback(new_plan, new_visual_results, finalize_outcome.error)
        else:
            result = finalize_outcome.result

        result.diagnostics = [record]
        result.plan = new_plan
        result.visual_results = new_visual_results
        return result

    def _deterministic_fallback(self, plan, visual_results: list[VisualResult], error: str) -> DashboardResult:
        """Reached only if the finalize LLM call itself fails after all
        retries -- builds the simplest possible valid dashboard from raw
        data with no LLM-written narrative, rather than returning nothing.
        """
        by_id = {r.spec.id: r for r in visual_results}

        kpis = []
        for spec in plan.kpis:
            result = by_id.get(spec.id)
            if result and result.has_data:
                kpis.append(KPIResult(
                    visual_id=spec.id, label=spec.label,
                    value=extract_kpi_value(result.dataframe), format="number",
                ))

        row2 = self._fallback_charts(plan.row2_charts, by_id, "row2")
        row3 = self._fallback_charts(plan.row3_charts, by_id, "row3")

        insight = f"{plan.insight_focus} (Automatic narrative generation failed: {error})"
        return DashboardResult(insight_text=abbreviate_numbers_in_text(insight), kpis=kpis, row2_charts=row2, row3_charts=row3)

    def _fallback_charts(self, specs, by_id: dict[str, VisualResult], row: str) -> list[ChartResult]:
        charts = []
        for spec in specs:
            result = by_id.get(spec.id)
            if not result or not result.has_data:
                continue
            allowed = allowed_chart_types(result.profile, row)
            if not allowed:
                continue
            # deterministic pick: first allowed chart type, first available
            # categorical/datetime column for x, first numeric for y -- not
            # necessarily the *best* choice, but always a valid, renderable one
            chart_type = allowed[0]
            x_candidates = result.profile.categorical_columns or result.profile.datetime_columns
            x = x_candidates[0] if x_candidates else (
                result.dataframe.columns[0] if len(result.dataframe.columns) else None
            )
            y_candidates = result.profile.numeric_columns
            y = y_candidates[0] if y_candidates else None
            charts.append(ChartResult(
                visual_id=spec.id, label=spec.label, chart_type=chart_type,
                x=x, y=y, title=spec.label, dataframe=result.dataframe,
            ))
        return charts
