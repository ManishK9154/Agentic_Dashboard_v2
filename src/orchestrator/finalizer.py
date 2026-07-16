"""
The orchestrator's finalize stage: runs once, after every visual's data
has come back. Picks the exact chart type + axes for each Row 2/Row 3
chart (constrained to what src/db/profiler.allowed_chart_types actually
permits for that data shape), formats each KPI value, and writes the
Row 0 insight narrative grounded in the real numbers.

Chart spec validation mirrors the same pattern as schema/validator.py:
the model's choice is only trusted after being checked against real
constraints (allowed chart types, real column names) -- an invalid
choice triggers a repair retry, not a silent pass-through.
"""

from dataclasses import dataclass, field

import pandas as pd

from config.settings import settings
from src.clients.exceptions import LLMCallError, LLMJSONParseError
from src.db.profiler import allowed_chart_types
from src.formatting import abbreviate_numbers_in_text
from src.orchestrator.models import ChartResult, DashboardPlan, DashboardResult, KPIResult, VisualResult


FINALIZE_SYSTEM_PROMPT = """You are finalizing an auto-generated dashboard. You will be given the user's original question, the dashboard's intended insight focus, and the actual data returned for each KPI and chart (including, for each chart, the ONLY chart types allowed for its data shape).

For each KPI: pick a display format ("currency", "number", or "percent") appropriate to what it measures.

For each chart: pick chart_type from ONLY the allowed_chart_types list given for that chart -- never choose one outside that list. Pick x and y (and color_by if useful, else null) from ONLY the real column names given for that chart's data. For whichever axis acts as the GROUPING/category dimension (e.g. a bar chart's x, a box plot's x, a heatmap's x and y), avoid a column with a very large number of distinct unordered values -- it produces an unreadable chart. This does NOT apply to time-based columns (month, year, date) even with many distinct values -- an ordered time axis with many buckets is normal and readable. It also does NOT apply to a continuous measure axis (a box plot's y, or color_by on a heatmap/choropleth, which represents magnitude via color intensity, not a legend category) -- those are supposed to vary continuously. Write a short chart title.

Then write insight_text: a 2-3 sentence narrative for the top of the dashboard. Ground every number in it using ONLY the actual values shown below -- never invent or estimate a number that isn't given. If the underlying data looks like it contains synthetic-data artifacts (e.g. implausible negative values), describe the pattern factually without editorializing about data quality.

Any KPI or chart marked UNAVAILABLE in the data below could not be computed -- exclude it from the insight narrative and do not include it in your kpis/row2_charts/row3_charts response arrays at all.

If a chart's data genuinely has NO valid combination of chart_type/x/y/color_by that satisfies its allowed_chart_types and column constraints (for example, every available grouping column has too many distinct values for every allowed chart type), mark it unavailable instead of guessing: {"id": "row2_1", "unavailable": true}. This is a valid, acceptable response. Do NOT simply leave a chart's entry out of your response when you can't finalize it -- either give it a valid spec or explicitly mark it unavailable with that exact shape. The same applies to KPIs: {"id": "kpi_1", "unavailable": true}.

Respond with ONLY a JSON object in exactly this shape, no explanation, no markdown code fences:
{
  "insight_text": "...",
  "kpis": [{"id": "kpi_1", "format": "currency"}],
  "row2_charts": [{"id": "row2_1", "chart_type": "bar", "x": "COLNAME", "y": "COLNAME", "color_by": null, "title": "..."}],
  "row3_charts": [{"id": "row3_1", "chart_type": "box", "x": "COLNAME", "y": "COLNAME", "color_by": null, "title": "..."}]
}
"""


# Which axes act as a "grouping" role for each chart type, and the max
# distinct values tolerable there before the chart stops being readable.
# Deliberately axis-specific, not chart-type-blanket: a box plot's y axis
# IS SUPPOSED to be a continuous measure with many distinct values (that's
# the entire point of a box plot) so it must never be capped, while its x
# axis (which group each box belongs to) genuinely does need one. Same
# logic for color_by -- it's always a grouping/legend role regardless of
# chart type, so it's capped everywhere it's used.
CARDINALITY_CAPPED_AXES = {
    "bar": {"x": 50, "color_by": 50},
    "line": {},                                   # x is a time axis, not capped
    "pie": {"x": 12, "color_by": 12},
    "donut": {"x": 12, "color_by": 12},
    "scatter": {},                                  # both axes continuous
    "heatmap": {"x": 30, "y": 30},                    # color_by is the continuous intensity mapped to color -- never capped
    "box": {"x": 30, "color_by": 30},                 # y is the continuous distribution -- exempt
    "sunburst": {"x": 25},                             # color_by is often magnitude here too -- not capped
    "sankey": {"x": 15, "y": 15, "color_by": 15},
    "choropleth": {"x": 60},                            # color_by is the continuous intensity mapped to the map -- never capped
    "line_forecast": {},                              # x is a time axis, not capped
}


def _chart_type_has_viable_columns(profile, chart_type: str) -> bool:
    """A chart type being in allowed_chart_types() only means the overall
    DATA SHAPE fits (right mix of numeric/categorical columns) -- it says
    nothing about whether any REAL column is actually usable once
    cardinality is considered. This checks the latter: for each axis this
    chart type caps (its grouping axes), is there at least one real
    column that's either datetime-role (always fine) or within that
    axis's cardinality cap? If not, this chart type is only viable in the
    abstract, never in practice, for this specific data.
    """
    caps = CARDINALITY_CAPPED_AXES.get(chart_type, {})
    required_grouping_axes = [a for a in ("x", "y") if a in caps]
    if not required_grouping_axes:
        return True  # this chart type has no grouping-cardinality constraint at all (e.g. line, scatter)

    grouping_candidates = [c for c in profile.columns if c.role in ("categorical", "datetime")]
    for axis in required_grouping_axes:
        max_card = caps[axis]
        if not any(c.role == "datetime" or c.cardinality <= max_card for c in grouping_candidates):
            return False
    return True


def _any_chart_type_viable(profile, row: str) -> bool:
    """Used both when rendering the visual context (to tell the model
    upfront a chart is unavailable) and when validating its response (to
    exclude it deterministically without demanding an entry) -- using the
    same check in both places is what keeps those two contracts
    consistent, rather than the prompt saying one thing and validation
    enforcing another.
    """
    return any(_chart_type_has_viable_columns(profile, ct) for ct in allowed_chart_types(profile, row))


@dataclass
class FinalizeOutcome:
    succeeded: bool
    result: DashboardResult | None
    attempts: int
    raw_responses: list[str] = field(default_factory=list)
    total_latency_ms: float = 0.0
    error: str | None = None


def extract_kpi_value(df: pd.DataFrame) -> float | str | None:
    """KPI queries are expected to return a single row with a single
    meaningful (usually numeric) value -- generate_and_execute_sql's
    is_kpi retry loop is what actually enforces that. This is a
    defense-in-depth fallback for the rare case a multi-column result
    still gets here after exhausting retries: prefers the LAST numeric
    column over the first, since a final computed ratio/total is
    typically the last thing selected, with intermediate/explanatory
    values (if any slipped through) appearing earlier.
    """
    if df is None or df.empty:
        return None
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    col = numeric_cols[-1] if numeric_cols else df.columns[-1]
    value = df.iloc[0][col]
    if pd.isna(value):
        return None
    return float(value) if isinstance(value, (int, float)) else str(value)


def _render_visual_context(plan: DashboardPlan, results: dict[str, VisualResult]) -> str:
    lines = []
    for spec in plan.visuals:
        result = results.get(spec.id)
        lines.append(f"\n[{spec.id}] ({spec.row}, {spec.kind}) \"{spec.label}\"")

        if result is None or result.status == "failed" or not result.has_data:
            lines.append("  UNAVAILABLE -- could not be computed, exclude from output")
            continue

        if spec.kind == "kpi":
            value = extract_kpi_value(result.dataframe)
            lines.append(f"  value: {value}")
            if result.status == "empty":
                lines.append("  note: query returned no matching data")
            continue

        # chart
        profile = result.profile
        allowed = allowed_chart_types(profile, spec.row)
        if not allowed or not _any_chart_type_viable(profile, spec.row):
            lines.append("  UNAVAILABLE -- no valid chart type for this data shape, exclude from output")
            continue
        lines.append(f"  allowed_chart_types: {allowed}")
        lines.append(f"  columns: {[(c.name, c.role) for c in profile.columns]}")
        sample = result.dataframe.head(5).to_dict(orient="records")
        lines.append(f"  sample rows: {sample}")
        if result.status == "empty":
            lines.append("  note: query returned no matching data")

    return "\n".join(lines)


def _validate_chart_choice(raw: dict, result: VisualResult, row: str) -> tuple[dict | None, list[str]]:
    problems = []
    if not isinstance(raw, dict):
        return None, [f"chart entry for is not an object: {raw!r}"]

    chart_type = raw.get("chart_type")
    allowed = allowed_chart_types(result.profile, row)
    if chart_type not in allowed:
        problems.append(f"chart_type {chart_type!r} not in allowed list {allowed} for {raw.get('id')}")

    columns_by_name = {c.name: c for c in result.profile.columns}
    for axis in ("x", "y"):
        val = raw.get(axis)
        if val is not None and val not in columns_by_name:
            problems.append(f"{axis}={val!r} is not a real column for {raw.get('id')} (real columns: {sorted(columns_by_name)})")

    color_by = raw.get("color_by")
    if color_by is not None and color_by not in columns_by_name:
        problems.append(f"color_by={color_by!r} is not a real column for {raw.get('id')}")

    # Cardinality check: even a real, existing column can be a bad axis
    # choice if it has one distinct value per row (e.g. a raw customer ID
    # on ungrouped data) -- that produces an unreadable chart regardless
    # of chart_type validity or column existence. Only checked on axes
    # that play a GROUPING role for this chart type -- a box plot's y axis
    # is supposed to hold many distinct values (that's what a box plot
    # shows), so it's deliberately exempt; only its x axis is capped.
    if not problems:
        caps = CARDINALITY_CAPPED_AXES.get(chart_type, {})
        for axis, max_card in caps.items():
            val = raw.get(axis)
            if val is None:
                continue
            col = columns_by_name.get(val)
            if col is None:
                continue
            if col.role == "datetime":
                # ordered time axes (months, days, years) stay perfectly
                # readable at cardinalities that would be unreadable for
                # unordered categories -- a 61-month heatmap axis is the
                # standard calendar-heatmap pattern, not a wall of noise
                continue
            if col.cardinality > max_card:
                problems.append(
                    f"{axis}={val!r} has {col.cardinality} distinct values, too many for a "
                    f"{chart_type} chart's {axis} axis (max {max_card}) for {raw.get('id')} -- pick a "
                    f"lower-cardinality column for {axis}, or a different chart type from the allowed list"
                )

    if problems:
        return None, problems
    return raw, []


def _to_dashboard_result(
    raw: dict, plan: DashboardPlan, results: dict[str, VisualResult],
) -> tuple[DashboardResult | None, list[str]]:
    problems = []
    kpis = []
    row2_charts = []
    row3_charts = []

    raw_kpis = {v["id"]: v for v in raw.get("kpis", []) if isinstance(v, dict) and v.get("id")}
    raw_row2 = {v["id"]: v for v in raw.get("row2_charts", []) if isinstance(v, dict) and v.get("id")}
    raw_row3 = {v["id"]: v for v in raw.get("row3_charts", []) if isinstance(v, dict) and v.get("id")}

    for spec in plan.kpis:
        result = results.get(spec.id)
        if result is None or not result.has_data:
            continue  # correctly omitted -- not an error
        entry = raw_kpis.get(spec.id)
        if entry is None:
            problems.append(f"kpi {spec.id} has data but was omitted from the response")
            continue
        if entry.get("unavailable"):
            kpis.append(KPIResult(visual_id=spec.id, label=spec.label, value=None, unavailable=True))
            continue
        fmt = entry.get("format")
        if fmt not in ("currency", "number", "percent"):
            problems.append(f"kpi {spec.id} has invalid format {fmt!r}")
            continue
        kpis.append(KPIResult(visual_id=spec.id, label=spec.label,
                               value=extract_kpi_value(result.dataframe), format=fmt))

    for spec_list, bucket, raw_map, row_name in (
        (plan.row2_charts, row2_charts, raw_row2, "row2"),
        (plan.row3_charts, row3_charts, raw_row3, "row3"),
    ):
        for spec in spec_list:
            result = results.get(spec.id)
            if result is None or not result.has_data:
                continue  # correctly omitted
            # If no chart type is even possible for this data shape, we
            # already told the model so in the prompt (see
            # _render_visual_context) and it was correctly instructed to
            # exclude it -- so we must not then demand a response entry
            # for it. Excluding it here, deterministically, before ever
            # looking at the model's response, is what actually makes
            # that contract honest.
            if not allowed_chart_types(result.profile, row_name) or not _any_chart_type_viable(result.profile, row_name):
                bucket.append(ChartResult(visual_id=spec.id, label=spec.label, chart_type=None, unavailable=True))
                continue
            entry = raw_map.get(spec.id)
            if entry is None:
                problems.append(f"chart {spec.id} has data but was omitted from the response")
                continue
            if entry.get("unavailable"):
                bucket.append(ChartResult(visual_id=spec.id, label=spec.label, chart_type=None, unavailable=True))
                continue
            cleaned, chart_problems = _validate_chart_choice(entry, result, row_name)
            if chart_problems:
                problems.extend(chart_problems)
                continue
            bucket.append(ChartResult(
                visual_id=spec.id, label=spec.label, chart_type=cleaned["chart_type"],
                x=cleaned.get("x"), y=cleaned.get("y"), color_by=cleaned.get("color_by"),
                title=cleaned.get("title", spec.label), dataframe=result.dataframe,
            ))

    insight_text = raw.get("insight_text")
    if not insight_text or not isinstance(insight_text, str):
        problems.append("missing or empty 'insight_text'")

    if problems:
        return None, problems

    return DashboardResult(insight_text=abbreviate_numbers_in_text(insight_text), kpis=kpis,
                            row2_charts=row2_charts, row3_charts=row3_charts), []


def _build_repair_prompt(user_query: str, plan: DashboardPlan, visual_context: str,
                          problems: list[str], raw_text: str) -> str:
    return (
        f"User's dashboard question: {user_query}\n"
        f"Insight focus: {plan.insight_focus}\n"
        f"DATA:{visual_context}\n\n"
        f"Your previous response had these problems: {'; '.join(problems)}\n"
        f"Your previous response was: {raw_text[:800]}\n\n"
        f"Fix the problems -- remember chart_type must come from the allowed_chart_types list and "
        f"x/y/color_by must be real column names shown above. Respond again with ONLY the JSON object."
    )


def finalize_dashboard(
    user_query: str,
    plan: DashboardPlan,
    results: list[VisualResult],
    client,
    max_retries: int | None = None,
) -> FinalizeOutcome:
    max_retries = max_retries if max_retries is not None else settings.max_retries_per_task
    results_by_id = {r.spec.id: r for r in results}
    visual_context = _render_visual_context(plan, results_by_id)

    user_prompt = (
        f"User's dashboard question: {user_query}\n"
        f"Insight focus: {plan.insight_focus}\n"
        f"DATA:{visual_context}"
    )

    raw_responses: list[str] = []
    total_latency_ms = 0.0

    attempt = 0
    while attempt <= max_retries:
        attempt += 1
        try:
            response = client.complete_json(system_prompt=FINALIZE_SYSTEM_PROMPT, user_prompt=user_prompt,
                                              model=settings.openai_model_orchestrator)
        except LLMJSONParseError as e:
            raw_responses.append(e.raw_text)
            if attempt > max_retries:
                return FinalizeOutcome(succeeded=False, result=None, attempts=attempt,
                                        raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                                        error=f"Could not parse JSON after {attempt} attempts: {e}")
            user_prompt = _build_repair_prompt(user_query, plan, visual_context, [str(e)], e.raw_text)
            continue
        except LLMCallError as e:
            return FinalizeOutcome(succeeded=False, result=None, attempts=attempt,
                                    raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                                    error=f"OpenAI call failed: {e}")

        raw_responses.append(response.raw_text)
        total_latency_ms += response.latency_ms

        result, problems = _to_dashboard_result(response.parsed, plan, results_by_id)
        if problems:
            if attempt > max_retries:
                return FinalizeOutcome(succeeded=False, result=None, attempts=attempt,
                                        raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                                        error=f"Invalid finalize response after {attempt} attempts: {problems}")
            user_prompt = _build_repair_prompt(user_query, plan, visual_context, problems, response.raw_text)
            continue

        return FinalizeOutcome(succeeded=True, result=result, attempts=attempt,
                                raw_responses=raw_responses, total_latency_ms=total_latency_ms)

    return FinalizeOutcome(succeeded=False, result=None, attempts=attempt,
                            raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                            error="Exhausted retries")
