"""
Run:
    python -m tests.test_finalizer
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.clients.common import LLMResponse
from src.db.profiler import profile_dataframe
from src.orchestrator.finalizer import (
    extract_kpi_value,
    finalize_dashboard,
    _validate_chart_choice,
)
from src.orchestrator.models import DashboardPlan, VisualResult, VisualSpec


class ScriptedClient:
    def __init__(self, script: list):
        self.script = script
        self.calls: list[str] = []

    def complete_json(self, system_prompt: str, user_prompt: str, model=None, temperature=0.1):
        self.calls.append(user_prompt)
        idx = len(self.calls) - 1
        if idx >= len(self.script):
            raise AssertionError("ScriptedClient ran out of scripted responses")
        step = self.script[idx]
        return LLMResponse(raw_text=str(step), parsed=step, model="fake", latency_ms=1.0)


def test_extract_kpi_value_picks_numeric_column():
    df = pd.DataFrame({"label_col": ["total"], "SS_NET_PROFIT": [1234.5]})
    assert extract_kpi_value(df) == 1234.5
    print("PASS: extract_kpi_value picks the numeric column over a label column")


def test_extract_kpi_value_handles_empty():
    assert extract_kpi_value(pd.DataFrame()) is None
    print("PASS: extract_kpi_value handles an empty dataframe without crashing")


def test_validate_chart_choice_rejects_disallowed_type():
    df = pd.DataFrame({"CC_CLASS": ["large", "medium", "small"], "profit": [1.0, 2.0, 3.0]})
    profile = profile_dataframe(df)
    result = VisualResult(spec=VisualSpec("row2_1", "row2", "chart", "x", "x"), status="ok",
                           dataframe=df, profile=profile)
    # 'sankey' is a row3-only type, never valid for row2
    cleaned, problems = _validate_chart_choice(
        {"id": "row2_1", "chart_type": "sankey", "x": "CC_CLASS", "y": "profit"}, result, "row2")
    assert cleaned is None
    assert any("not in allowed list" in p for p in problems)
    print("PASS: chart_type outside the allowed list is rejected")


def test_validate_chart_choice_rejects_fake_column():
    df = pd.DataFrame({"CC_CLASS": ["large", "medium", "small"], "profit": [1.0, 2.0, 3.0]})
    profile = profile_dataframe(df)
    result = VisualResult(spec=VisualSpec("row2_1", "row2", "chart", "x", "x"), status="ok",
                           dataframe=df, profile=profile)
    cleaned, problems = _validate_chart_choice(
        {"id": "row2_1", "chart_type": "bar", "x": "CC_CLASS", "y": "TOTAL_REVENUE_MADE_UP"}, result, "row2")
    assert cleaned is None
    assert any("not a real column" in p for p in problems)
    print("PASS: a hallucinated axis column is rejected")


def test_validate_chart_choice_accepts_valid():
    df = pd.DataFrame({"CC_CLASS": ["large", "medium", "small"], "profit": [1.0, 2.0, 3.0]})
    profile = profile_dataframe(df)
    result = VisualResult(spec=VisualSpec("row2_1", "row2", "chart", "x", "x"), status="ok",
                           dataframe=df, profile=profile)
    cleaned, problems = _validate_chart_choice(
        {"id": "row2_1", "chart_type": "bar", "x": "CC_CLASS", "y": "profit", "title": "By class"}, result, "row2")
    assert problems == []
    assert cleaned["chart_type"] == "bar"
    print("PASS: a valid chart choice passes")


def test_validate_chart_choice_rejects_high_cardinality_heatmap_axis():
    # simulates the real bug found: a per-customer-id result used as a heatmap axis
    n = 200
    df = pd.DataFrame({
        "c_customer_id": [f"CUST{i:04d}" for i in range(n)],
        "cd_demo_sk": list(range(n)),
        "WR_RETURN_QUANTITY": [float(i) for i in range(n)],
    })
    profile = profile_dataframe(df)
    result = VisualResult(spec=VisualSpec("row3_2", "row3", "chart", "x", "x"), status="ok",
                           dataframe=df, profile=profile)
    cleaned, problems = _validate_chart_choice(
        {"id": "row3_2", "chart_type": "heatmap", "x": "cd_demo_sk", "y": "c_customer_id",
         "color_by": "WR_RETURN_QUANTITY", "title": "x"}, result, "row3")
    assert cleaned is None
    assert any("too many for a heatmap" in p for p in problems), problems
    print("PASS: a heatmap axis with 200 distinct values (one per row) is rejected")


def test_validate_chart_choice_accepts_top_n_ranking_on_id_column():
    # regression guard: this is the real, already-validated Phase 3 "top 10
    # items by revenue" shape -- an ID column IS fine here because the query
    # already limited it to 10 rows. Must NOT be rejected by the cardinality check.
    df = pd.DataFrame({
        "i_item_id": [f"ITEM{i}" for i in range(10)],
        "total_catalog_sales_revenue": [582174.39, 555241.34, 535289.16, 533612.83, 532554.03,
                                         500000.0, 480000.0, 460000.0, 440000.0, 420000.0],
    })
    profile = profile_dataframe(df)
    result = VisualResult(spec=VisualSpec("row2_1", "row2", "chart", "x", "x"), status="ok",
                           dataframe=df, profile=profile)
    cleaned, problems = _validate_chart_choice(
        {"id": "row2_1", "chart_type": "bar", "x": "i_item_id", "y": "total_catalog_sales_revenue",
         "color_by": None, "title": "Top 10 items"}, result, "row2")
    assert problems == [], problems
    assert cleaned["chart_type"] == "bar"
    print("PASS: a top-10 ranking on an ID column is NOT rejected (regression guard)")


def test_validate_chart_choice_accepts_high_cardinality_box_plot_value_axis():
    # this is the real bug found from the live orchestrator run: box(x=store_id,
    # y=gross_profit) was wrongly rejected because gross_profit had 4804 distinct
    # values -- but a box plot's y axis is SUPPOSED to be a continuous measure
    # with many distinct values, that's the entire point of a box plot. Only
    # the x (grouping) axis should ever be cardinality-capped.
    n = 4804
    df = pd.DataFrame({
        "store_id": [f"STORE{i % 20}" for i in range(n)],  # 20 stores -- fine for x
        "gross_profit": [float(i) * 1.37 for i in range(n)],  # thousands of distinct values -- fine for y
    })
    profile = profile_dataframe(df)
    result = VisualResult(spec=VisualSpec("row3_2", "row3", "chart", "x", "x"), status="ok",
                           dataframe=df, profile=profile)
    cleaned, problems = _validate_chart_choice(
        {"id": "row3_2", "chart_type": "box", "x": "store_id", "y": "gross_profit",
         "color_by": None, "title": "Profit distribution by store"}, result, "row3")
    assert problems == [], problems
    assert cleaned["chart_type"] == "box"
    print("PASS: a box plot's high-cardinality continuous y axis is NOT rejected (the real bug found)")


def test_validate_chart_choice_still_rejects_high_cardinality_box_plot_grouping_axis():
    # the x (grouping) axis of a box plot should still be capped, unlike y
    n = 500
    df = pd.DataFrame({
        "customer_id": [f"CUST{i}" for i in range(n)],  # 500 distinct groups -- too many for x
        "gross_profit": [float(i) for i in range(n)],
    })
    profile = profile_dataframe(df)
    result = VisualResult(spec=VisualSpec("row3_2", "row3", "chart", "x", "x"), status="ok",
                           dataframe=df, profile=profile)
    cleaned, problems = _validate_chart_choice(
        {"id": "row3_2", "chart_type": "box", "x": "customer_id", "y": "gross_profit",
         "color_by": None, "title": "x"}, result, "row3")
    assert cleaned is None
    assert any("x axis" in p for p in problems), problems
    print("PASS: a box plot's grouping (x) axis is still correctly capped")


def test_validate_chart_choice_accepts_high_cardinality_time_axis_on_heatmap():
    # the real bug found: month_seq spanning 61 months is an ORDERED time
    # axis -- a 61-column calendar-style heatmap is completely standard and
    # readable, unlike 61 unordered categories. Must not be rejected.
    n = 61
    df = pd.DataFrame({
        "month_seq": list(range(1200, 1200 + n)),          # numeric + name matches "month" -> classified datetime
        "store_type": [f"type_{i % 5}" for i in range(n)],   # 5 groups -- fine for y
        "total_store_sales_revenue": [float(i) * 137.5 for i in range(n)],  # continuous intensity for color_by
    })
    profile = profile_dataframe(df)
    result = VisualResult(spec=VisualSpec("row3_1", "row3", "chart", "x", "x"), status="ok",
                           dataframe=df, profile=profile)
    cleaned, problems = _validate_chart_choice(
        {"id": "row3_1", "chart_type": "heatmap", "x": "month_seq", "y": "store_type",
         "color_by": "total_store_sales_revenue", "title": "Revenue by month and store type"}, result, "row3")
    assert problems == [], problems
    assert cleaned["chart_type"] == "heatmap"
    print("PASS: a 61-value time axis and a continuous color_by on a heatmap are NOT rejected (the real bug found)")


def _fixture_plan_and_results():
    plan = DashboardPlan(
        insight_focus="Store profit by class",
        visuals=[
            VisualSpec("kpi_1", "row1", "kpi", "Total Profit", "total store net profit"),
            VisualSpec("row2_1", "row2", "chart", "Profit by Class", "profit by store class"),
        ],
    )
    kpi_df = pd.DataFrame({"total": [50000.0]})
    chart_df = pd.DataFrame({"CC_CLASS": ["large", "medium", "small"], "profit": [3.0, 2.0, 1.0]})
    results = [
        VisualResult(spec=plan.visuals[0], status="ok", dataframe=kpi_df, profile=profile_dataframe(kpi_df)),
        VisualResult(spec=plan.visuals[1], status="ok", dataframe=chart_df, profile=profile_dataframe(chart_df)),
    ]
    return plan, results


def test_finalize_dashboard_succeeds_first_try():
    plan, results = _fixture_plan_and_results()
    good_response = {
        "insight_text": "Store profit totals $50,000, led by the large-class stores.",
        "kpis": [{"id": "kpi_1", "format": "currency"}],
        "row2_charts": [{"id": "row2_1", "chart_type": "bar", "x": "CC_CLASS", "y": "profit", "color_by": None, "title": "Profit by class"}],
        "row3_charts": [],
    }
    client = ScriptedClient([good_response])
    outcome = finalize_dashboard("How is store profit by class?", plan, results, client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 1
    assert outcome.result.kpis[0].format == "currency"
    assert outcome.result.row2_charts[0].chart_type == "bar"
    print("PASS: finalize_dashboard succeeds on first try")


def test_finalize_dashboard_recovers_from_hallucinated_axis():
    plan, results = _fixture_plan_and_results()
    bad_response = {
        "insight_text": "Store profit totals $50,000.",
        "kpis": [{"id": "kpi_1", "format": "currency"}],
        "row2_charts": [{"id": "row2_1", "chart_type": "bar", "x": "CC_CLASS", "y": "MADE_UP_COL", "color_by": None, "title": "x"}],
        "row3_charts": [],
    }
    good_response = {
        "insight_text": "Store profit totals $50,000.",
        "kpis": [{"id": "kpi_1", "format": "currency"}],
        "row2_charts": [{"id": "row2_1", "chart_type": "bar", "x": "CC_CLASS", "y": "profit", "color_by": None, "title": "x"}],
        "row3_charts": [],
    }
    client = ScriptedClient([bad_response, good_response])
    outcome = finalize_dashboard("How is store profit by class?", plan, results, client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 2
    assert "MADE_UP_COL" in client.calls[1]
    print("PASS: finalize_dashboard recovers from a hallucinated axis column on retry")


def test_finalize_dashboard_omits_unavailable_visual_without_error():
    plan = DashboardPlan(
        insight_focus="x",
        visuals=[VisualSpec("kpi_1", "row1", "kpi", "Total Profit", "total store net profit")],
    )
    failed_result = VisualResult(spec=plan.visuals[0], status="failed", error="sql generation failed")
    response = {"insight_text": "No data available for this dashboard.", "kpis": [], "row2_charts": [], "row3_charts": []}
    client = ScriptedClient([response])
    outcome = finalize_dashboard("anything", plan, [failed_result], client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.result.kpis == []
    print("PASS: a failed visual is correctly omitted without being treated as an error")


def test_finalize_dashboard_accepts_explicit_unavailable_chart():
    # the real fix: a chart the model genuinely cannot finalize (e.g. every
    # column is too high-cardinality for every allowed chart type, from a
    # wrong SQL aggregation grain upstream) can be explicitly marked
    # unavailable instead of forcing an unfixable retry loop that would
    # otherwise take the whole dashboard's narrative down with it.
    plan = DashboardPlan(
        insight_focus="x",
        visuals=[
            VisualSpec("kpi_1", "row1", "kpi", "Total Profit", "total store net profit"),
            VisualSpec("row2_1", "row2", "chart", "Unfixable Chart", "daily-grain data that should have been monthly"),
        ],
    )
    kpi_df = pd.DataFrame({"total": [50000.0]})
    bad_df = pd.DataFrame({"d_date_id": [f"DAY{i}" for i in range(1000)], "revenue": [1.0] * 1000})
    results = [
        VisualResult(spec=plan.visuals[0], status="ok", dataframe=kpi_df, profile=profile_dataframe(kpi_df)),
        VisualResult(spec=plan.visuals[1], status="ok", dataframe=bad_df, profile=profile_dataframe(bad_df)),
    ]
    response = {
        "insight_text": "Store profit totals $50,000.",
        "kpis": [{"id": "kpi_1", "format": "currency"}],
        "row2_charts": [{"id": "row2_1", "unavailable": True}],
        "row3_charts": [],
    }
    client = ScriptedClient([response])
    outcome = finalize_dashboard("how is business", plan, results, client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 1  # succeeded immediately, no wasted retries on an unfixable constraint
    assert len(outcome.result.row2_charts) == 1
    assert outcome.result.row2_charts[0].unavailable is True
    assert len(outcome.result.kpis) == 1  # the other visual still finalized normally
    print("PASS: a chart explicitly marked unavailable is accepted without forcing a retry loop")


def test_finalize_dashboard_auto_excludes_chart_with_no_valid_type_without_model_help():
    # the real bug found: a chart whose data shape has NO valid chart type
    # at all (e.g. one bare numeric column, zero categorical columns -- a
    # box plot needs an x grouping column that doesn't exist here) was
    # already correctly told to the model as UNAVAILABLE in the prompt
    # context, and the model correctly excluded it -- but the OLD
    # validation logic didn't know that was expected, and treated the
    # correct exclusion as an omission error, forcing an unfixable retry
    # loop. This must now succeed on the first attempt with ZERO mention
    # of row2_1 in the model's response at all.
    plan = DashboardPlan(
        insight_focus="x",
        visuals=[
            VisualSpec("kpi_1", "row1", "kpi", "Total Profit", "total store net profit"),
            VisualSpec("row2_1", "row2", "chart", "No Valid Shape", "single bare numeric column, no grouping"),
        ],
    )
    kpi_df = pd.DataFrame({"total": [50000.0]})
    # single numeric column, zero categorical -- allowed_chart_types('row2') is []
    no_valid_shape_df = pd.DataFrame({"transaction_amount": [1.0, 2.0, 3.0, 4.0, 5.0]})
    results = [
        VisualResult(spec=plan.visuals[0], status="ok", dataframe=kpi_df, profile=profile_dataframe(kpi_df)),
        VisualResult(spec=plan.visuals[1], status="ok", dataframe=no_valid_shape_df,
                     profile=profile_dataframe(no_valid_shape_df)),
    ]
    # model's response says NOTHING about row2_1 -- correctly following the
    # UNAVAILABLE instruction already present in its prompt context
    response = {
        "insight_text": "Store profit totals $50,000.",
        "kpis": [{"id": "kpi_1", "format": "currency"}],
        "row2_charts": [],
        "row3_charts": [],
    }
    client = ScriptedClient([response])
    outcome = finalize_dashboard("how is business", plan, results, client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 1, f"should succeed immediately, not retry -- got {outcome.attempts} attempts"
    assert len(outcome.result.row2_charts) == 1
    assert outcome.result.row2_charts[0].unavailable is True
    print("PASS: a chart with no valid chart type for its shape is auto-excluded, no model help needed")


def test_finalize_dashboard_auto_excludes_chart_with_type_allowed_but_no_viable_column():
    # the real bug found from a live run: allowed_chart_types(row2) returns
    # ['bar'] here (one categorical + one numeric column IS a technically
    # valid bar-chart SHAPE), so the old check (empty list only) did NOT
    # pre-exclude this chart. But the only categorical column is a daily
    # business key with 1823 distinct values -- no real column can ever
    # satisfy bar's cardinality cap. bar is a valid TYPE; nothing makes it
    # a valid CHART for this data. Must be auto-excluded just like the
    # empty-list case, not left to the model to discover after 3 wasted
    # retries (which is exactly what happened in production).
    plan = DashboardPlan(
        insight_focus="x",
        visuals=[VisualSpec("row2_1", "row2", "chart", "Monthly Trend", "daily-grain data, 1823 distinct days")],
    )
    n = 1823
    daily_df = pd.DataFrame({
        "d_date_id": [f"DAY{i:04d}" for i in range(n)],  # 1823 distinct -- a string business key, not datetime-role
        "revenue": [float(i) for i in range(n)],
    })
    results = [
        VisualResult(spec=plan.visuals[0], status="ok", dataframe=daily_df, profile=profile_dataframe(daily_df)),
    ]
    response = {"insight_text": "x", "kpis": [], "row2_charts": [], "row3_charts": []}
    client = ScriptedClient([response])
    outcome = finalize_dashboard("monthly trend", plan, results, client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 1, f"should succeed immediately, not retry -- got {outcome.attempts} attempts"
    assert len(outcome.result.row2_charts) == 1
    assert outcome.result.row2_charts[0].unavailable is True
    print("PASS: a chart type that's technically allowed but has no viable column is auto-excluded (the real bug found)")


def main():
    test_extract_kpi_value_picks_numeric_column()
    test_extract_kpi_value_handles_empty()
    test_validate_chart_choice_rejects_disallowed_type()
    test_validate_chart_choice_rejects_fake_column()
    test_validate_chart_choice_accepts_valid()
    test_validate_chart_choice_rejects_high_cardinality_heatmap_axis()
    test_validate_chart_choice_accepts_top_n_ranking_on_id_column()
    test_validate_chart_choice_accepts_high_cardinality_box_plot_value_axis()
    test_validate_chart_choice_still_rejects_high_cardinality_box_plot_grouping_axis()
    test_validate_chart_choice_accepts_high_cardinality_time_axis_on_heatmap()
    test_finalize_dashboard_succeeds_first_try()
    test_finalize_dashboard_recovers_from_hallucinated_axis()
    test_finalize_dashboard_omits_unavailable_visual_without_error()
    test_finalize_dashboard_accepts_explicit_unavailable_chart()
    test_finalize_dashboard_auto_excludes_chart_with_no_valid_type_without_model_help()
    test_finalize_dashboard_auto_excludes_chart_with_type_allowed_but_no_viable_column()
    print("\nALL PHASE 4 FINALIZER TESTS PASSED")


if __name__ == "__main__":
    main()
