"""
Tests the orchestrator's control flow (planning failure, circuit breaker,
deterministic fallback) by monkeypatching its collaborators (plan_dashboard,
run_visual_pipeline, finalize_dashboard) with scripted fakes. This tests
sequencing and degradation logic in isolation from the real agents, which
are already tested in their own test files.

Run:
    python -m tests.test_orchestrator
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

import src.orchestrator.orchestrator as orch_module
from src.db.profiler import profile_dataframe
from src.orchestrator.finalizer import FinalizeOutcome
from src.orchestrator.models import DashboardPlan, DashboardResult, VisualResult, VisualSpec
from src.orchestrator.orchestrator import Orchestrator
from src.orchestrator.planner import PlanningOutcome


def _make_plan(n_kpis=2, n_row2=2, n_row3=2):
    visuals = []
    for i in range(n_kpis):
        visuals.append(VisualSpec(f"kpi_{i+1}", "row1", "kpi", f"KPI {i+1}", f"instruction {i+1}"))
    for i in range(n_row2):
        visuals.append(VisualSpec(f"row2_{i+1}", "row2", "chart", f"Chart {i+1}", f"instruction row2 {i+1}"))
    for i in range(n_row3):
        visuals.append(VisualSpec(f"row3_{i+1}", "row3", "chart", f"Chart {i+1}", f"instruction row3 {i+1}"))
    return DashboardPlan(insight_focus="test focus", visuals=visuals)


def test_planning_failure_returns_graceful_result_no_crash():
    orch_module.plan_dashboard = lambda user_query, client, max_retries=None: PlanningOutcome(
        succeeded=False, plan=None, attempts=3, error="model kept returning garbage"
    )
    o = Orchestrator([], "catalog", {}, ollama_client=None, openai_client=None)
    result = o.run("how is business")
    assert isinstance(result, DashboardResult)
    assert "garbage" in result.insight_text
    assert result.kpis == []
    print("PASS: planning failure returns a graceful DashboardResult instead of crashing")


def test_circuit_breaker_skips_remaining_visuals_over_budget():
    plan = _make_plan(n_kpis=2, n_row2=2, n_row3=2)  # 6 visuals total
    orch_module.plan_dashboard = lambda user_query, client, max_retries=None: PlanningOutcome(
        succeeded=True, plan=plan, attempts=1
    )

    call_log = []

    def fake_run_visual_pipeline(spec, catalog_text, schema_index, relationships, ollama, openai, db_path=None):
        call_log.append(spec.id)
        df = pd.DataFrame({"a": [1.0]})
        from src.agents.semantic_filter import SemanticFilterOutcome
        from src.agents.sql_generation import SQLGenerationOutcome
        from src.schema.validator import ValidationResult
        # each visual "costs" 3 LLM calls (1 filter + 2 sql attempts) to force
        # the budget to run out partway through 6 visuals
        return VisualResult(
            spec=spec, status="ok", dataframe=df, profile=profile_dataframe(df),
            filter_outcome=SemanticFilterOutcome(validation=ValidationResult(), succeeded=True, attempts=1),
            sql_outcome=SQLGenerationOutcome(succeeded=True, sql="SELECT 1", query_result=None, attempts=2),
        )

    orch_module.run_visual_pipeline = fake_run_visual_pipeline
    orch_module.finalize_dashboard = lambda user_query, plan, results, client, max_retries=None: FinalizeOutcome(
        succeeded=True, result=DashboardResult(insight_text="ok"), attempts=1
    )

    # budget = 10 total LLM calls; planning uses 1, each visual uses 3 -> only 3 visuals fit (1+3+3+3=10, 4th would exceed)
    import config.settings as settings_module
    original_budget = settings_module.settings.max_llm_calls_per_run
    settings_module.settings.max_llm_calls_per_run = 10
    try:
        o = Orchestrator([], "catalog", {}, ollama_client=None, openai_client=None)
        result = o.run("how is business")
    finally:
        settings_module.settings.max_llm_calls_per_run = original_budget

    assert len(call_log) == 3, f"expected exactly 3 visuals to run before budget ran out, got {len(call_log)}"
    print(f"PASS: circuit breaker stopped dispatch after {len(call_log)} visuals once the LLM call budget was hit")


def test_deterministic_fallback_when_finalize_fails():
    plan = _make_plan(n_kpis=1, n_row2=1, n_row3=0)
    orch_module.plan_dashboard = lambda user_query, client, max_retries=None: PlanningOutcome(
        succeeded=True, plan=plan, attempts=1
    )

    kpi_df = pd.DataFrame({"total": [999.0]})
    chart_df = pd.DataFrame({"CC_CLASS": ["large", "small"], "profit": [10.0, 5.0]})

    def fake_run_visual_pipeline(spec, catalog_text, schema_index, relationships, ollama, openai, db_path=None):
        if spec.kind == "kpi":
            return VisualResult(spec=spec, status="ok", dataframe=kpi_df, profile=profile_dataframe(kpi_df))
        return VisualResult(spec=spec, status="ok", dataframe=chart_df, profile=profile_dataframe(chart_df))

    orch_module.run_visual_pipeline = fake_run_visual_pipeline
    orch_module.finalize_dashboard = lambda user_query, plan, results, client, max_retries=None: FinalizeOutcome(
        succeeded=False, result=None, attempts=3, error="OpenAI kept returning invalid chart specs"
    )

    o = Orchestrator([], "catalog", {}, ollama_client=None, openai_client=None)
    result = o.run("how is business")

    assert isinstance(result, DashboardResult)
    assert len(result.kpis) == 1
    assert result.kpis[0].value == 999.0
    assert len(result.row2_charts) == 1
    assert result.row2_charts[0].chart_type in ("bar", "pie", "donut", "line", "scatter")
    assert "narrative generation failed" in result.insight_text
    print("PASS: deterministic fallback builds a valid dashboard from raw data when finalize fails")


def test_refine_updates_only_the_targeted_visual():
    plan = _make_plan(n_kpis=1, n_row2=1, n_row3=0)  # kpi_1, row2_1
    old_kpi_df = pd.DataFrame({"total": [100.0]})
    old_chart_df = pd.DataFrame({"CC_CLASS": ["a"], "profit": [1.0]})
    old_results = [
        VisualResult(spec=plan.visuals[0], status="ok", dataframe=old_kpi_df, profile=profile_dataframe(old_kpi_df)),
        VisualResult(spec=plan.visuals[1], status="ok", dataframe=old_chart_df, profile=profile_dataframe(old_chart_df)),
    ]

    from src.orchestrator.refiner import RefinementOutcome
    orch_module.route_refinement = lambda message, plan, client, max_retries=None: RefinementOutcome(
        succeeded=True, visual_id="row2_1", new_instruction="quarterly instead", reason=None, attempts=1,
    )

    new_chart_df = pd.DataFrame({"CC_CLASS": ["a", "b"], "profit": [5.0, 6.0]})
    call_log = []

    def fake_run_visual_pipeline(spec, catalog_text, schema_index, relationships, ollama, openai, db_path=None):
        call_log.append(spec.id)
        assert spec.instruction == "quarterly instead"  # the rewritten instruction was actually used
        return VisualResult(spec=spec, status="ok", dataframe=new_chart_df, profile=profile_dataframe(new_chart_df))

    orch_module.run_visual_pipeline = fake_run_visual_pipeline
    orch_module.finalize_dashboard = lambda user_query, plan, results, client, max_retries=None: FinalizeOutcome(
        succeeded=True, result=DashboardResult(insight_text="updated"), attempts=1
    )

    o = Orchestrator([], "catalog", {}, ollama_client=None, openai_client=None)
    result = o.refine("show that quarterly instead", plan, old_results)

    assert call_log == ["row2_1"], f"only row2_1 should have been re-run, got {call_log}"
    assert result.refinement_note is None
    assert result.plan.visuals[1].instruction == "quarterly instead"
    # kpi_1's VisualResult in the new set should be the ORIGINAL, untouched object
    updated_kpi_result = next(r for r in result.visual_results if r.spec.id == "kpi_1")
    assert updated_kpi_result is old_results[0]
    print("PASS: refine() re-runs only the targeted visual, leaves the rest untouched")


def test_refine_no_match_returns_note_without_crashing():
    plan = _make_plan(n_kpis=1, n_row2=1, n_row3=0)
    old_results = [VisualResult(spec=plan.visuals[0], status="ok"), VisualResult(spec=plan.visuals[1], status="ok")]

    from src.orchestrator.refiner import RefinementOutcome
    orch_module.route_refinement = lambda message, plan, client, max_retries=None: RefinementOutcome(
        succeeded=True, visual_id=None, new_instruction=None, reason="unrelated new question", attempts=1,
    )

    o = Orchestrator([], "catalog", {}, ollama_client=None, openai_client=None)
    result = o.refine("what's the weather", plan, old_results)

    assert result.refinement_note == "unrelated new question"
    print("PASS: refine() returns a clear note (not a crash) when no visual matches")


def test_refine_router_connectivity_failure_returns_note():
    plan = _make_plan(n_kpis=1, n_row2=1, n_row3=0)
    old_results = [VisualResult(spec=plan.visuals[0], status="ok"), VisualResult(spec=plan.visuals[1], status="ok")]

    from src.orchestrator.refiner import RefinementOutcome
    orch_module.route_refinement = lambda message, plan, client, max_retries=None: RefinementOutcome(
        succeeded=False, visual_id=None, new_instruction=None, reason=None, attempts=1,
        error="OpenAI unreachable",
    )

    o = Orchestrator([], "catalog", {}, ollama_client=None, openai_client=None)
    result = o.refine("anything", plan, old_results)

    assert result.refinement_note is not None and "unreachable" in result.refinement_note
    print("PASS: refine() surfaces a router connectivity failure as a note, not a crash")


def main():
    test_planning_failure_returns_graceful_result_no_crash()
    test_circuit_breaker_skips_remaining_visuals_over_budget()
    test_deterministic_fallback_when_finalize_fails()
    test_refine_updates_only_the_targeted_visual()
    test_refine_no_match_returns_note_without_crashing()
    test_refine_router_connectivity_failure_returns_note()
    print("\nALL PHASE 4 ORCHESTRATOR TESTS PASSED")


if __name__ == "__main__":
    main()
