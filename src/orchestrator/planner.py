"""
The orchestrator's planning stage: turns a dashboard-level user question
into a fixed-shape dashboard plan (2-4 KPIs, exactly 2 Row 2 charts,
exactly 2 Row 3 charts), each with a focused, self-contained natural
language instruction that gets dispatched through the Phase 1-3 pipeline
independently.

Structural validation here checks not just JSON shape but the actual
business rules of the dashboard layout (row counts) -- a plan with 5 KPIs
or 1 Row 2 chart is just as invalid as malformed JSON, and gets the same
repair-retry treatment.
"""

from dataclasses import dataclass, field

from config.settings import settings
from src.clients.exceptions import LLMCallError, LLMJSONParseError
from src.orchestrator.models import DashboardPlan, VisualSpec


PLANNING_SYSTEM_PROMPT = """You are the planning brain for an auto-generated business dashboard over a TPC-DS retail data warehouse (store, catalog, and web sales channels, returns, customers, items, promotions, and related dimensions).

Given a user's question, design a complete dashboard with EXACTLY this structure:
- 2 to 4 KPI cards (row1) -- single headline numbers that summarize the story
- Exactly 2 higher-level charts (row2) -- suitable as bar, line, pie, donut, or scatter
- Exactly 2 deep-dive charts (row3) -- suitable as heatmap, box plot, sunburst, sankey, choropleth (geographic), or a trend with forecast

For each visual, write a focused, SELF-CONTAINED natural language instruction describing exactly what data it needs -- write it as if briefing a data analyst who has never seen the user's original question and cannot see any other visual. Do not reference "the dashboard", "above", or other visuals. Each instruction must stand completely alone and be answerable with a single SQL query against one fact table plus a small number of dimension tables.

Do NOT design a KPI or chart that compares the current period against a preceding period (e.g. "growth vs. last period", "change from prior month", period-over-period, year-over-year) -- this system has no concept of a "selected time period" or date-range filter, so any such comparison cannot be computed correctly and will produce a fabricated number. Prefer a plain total, trend over the full available range, or breakdown instead.

When an instruction concept could mean either revenue or profit, be explicit about which one you mean in the instruction text you write (e.g. write "total revenue (amount actually paid by customers)" rather than just "total sales", and write "gross profit (revenue minus cost)" rather than just "performance") -- these are frequently confused downstream and a precise instruction reduces that risk.

Respond with ONLY a JSON object in exactly this shape, no explanation, no markdown code fences:
{
  "insight_focus": "one sentence describing what story this dashboard should tell",
  "kpis": [{"id": "kpi_1", "label": "short title", "instruction": "..."}],
  "row2_charts": [{"id": "row2_1", "label": "short title", "instruction": "..."}, {"id": "row2_2", "label": "...", "instruction": "..."}],
  "row3_charts": [{"id": "row3_1", "label": "short title", "instruction": "..."}, {"id": "row3_2", "label": "...", "instruction": "..."}]
}
"""


@dataclass
class PlanningOutcome:
    succeeded: bool
    plan: DashboardPlan | None
    attempts: int
    raw_responses: list[str] = field(default_factory=list)
    total_latency_ms: float = 0.0
    error: str | None = None


def validate_plan_structure(raw: dict) -> list[str]:
    problems = []
    if not isinstance(raw, dict):
        return ["Expected a JSON object"]

    for key in ("insight_focus", "kpis", "row2_charts", "row3_charts"):
        if key not in raw:
            problems.append(f"Missing key '{key}'")

    kpis = raw.get("kpis")
    if kpis is not None and (not isinstance(kpis, list) or not (2 <= len(kpis) <= 4)):
        problems.append(f"'kpis' must be a list of 2-4 items, got {kpis!r}")

    for key, expected_count in (("row2_charts", 2), ("row3_charts", 2)):
        val = raw.get(key)
        if val is not None and (not isinstance(val, list) or len(val) != expected_count):
            problems.append(f"'{key}' must be a list of exactly {expected_count} items, got {val!r}")

    all_visuals = []
    for key in ("kpis", "row2_charts", "row3_charts"):
        all_visuals.extend(raw.get(key, None) or [])

    ids = []
    for v in all_visuals:
        if not isinstance(v, dict):
            problems.append(f"Visual entry is not an object: {v!r}")
            continue
        for field_name in ("id", "label", "instruction"):
            if not v.get(field_name):
                problems.append(f"Visual {v.get('id', v)!r} missing or empty '{field_name}'")
        if v.get("id"):
            ids.append(v["id"])

    if len(ids) != len(set(ids)):
        problems.append(f"Visual ids must be unique, got: {ids}")

    return problems


def _to_plan(raw: dict) -> DashboardPlan:
    visuals = []
    for v in raw.get("kpis", []):
        visuals.append(VisualSpec(id=v["id"], row="row1", kind="kpi", label=v["label"], instruction=v["instruction"]))
    for v in raw.get("row2_charts", []):
        visuals.append(VisualSpec(id=v["id"], row="row2", kind="chart", label=v["label"], instruction=v["instruction"]))
    for v in raw.get("row3_charts", []):
        visuals.append(VisualSpec(id=v["id"], row="row3", kind="chart", label=v["label"], instruction=v["instruction"]))
    return DashboardPlan(insight_focus=raw["insight_focus"], visuals=visuals)


def _build_repair_prompt(user_query: str, problems: list[str], raw_text: str) -> str:
    return (
        f"User's dashboard question: {user_query}\n\n"
        f"Your previous plan had these problems: {'; '.join(problems)}\n"
        f"Your previous response was: {raw_text[:800]}\n\n"
        f"Fix the problems and respond again with ONLY the JSON object in the exact shape described above."
    )


def plan_dashboard(user_query: str, client, max_retries: int | None = None) -> PlanningOutcome:
    """`client` needs a `complete_json(system_prompt, user_prompt, model=None,
    temperature=...) -> LLMResponse` method (normally OpenAIClient).
    """
    max_retries = max_retries if max_retries is not None else settings.max_retries_per_task
    user_prompt = f"User's dashboard question: {user_query}"

    raw_responses: list[str] = []
    total_latency_ms = 0.0

    attempt = 0
    while attempt <= max_retries:
        attempt += 1
        try:
            response = client.complete_json(system_prompt=PLANNING_SYSTEM_PROMPT, user_prompt=user_prompt,
                                              model=settings.openai_model_orchestrator)
        except LLMJSONParseError as e:
            raw_responses.append(e.raw_text)
            if attempt > max_retries:
                return PlanningOutcome(succeeded=False, plan=None, attempts=attempt,
                                        raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                                        error=f"Could not parse JSON after {attempt} attempts: {e}")
            user_prompt = _build_repair_prompt(user_query, [str(e)], e.raw_text)
            continue
        except LLMCallError as e:
            return PlanningOutcome(succeeded=False, plan=None, attempts=attempt,
                                    raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                                    error=f"OpenAI call failed: {e}")

        raw_responses.append(response.raw_text)
        total_latency_ms += response.latency_ms

        problems = validate_plan_structure(response.parsed)
        if problems:
            if attempt > max_retries:
                return PlanningOutcome(succeeded=False, plan=None, attempts=attempt,
                                        raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                                        error=f"Invalid plan after {attempt} attempts: {problems}")
            user_prompt = _build_repair_prompt(user_query, problems, response.raw_text)
            continue

        return PlanningOutcome(succeeded=True, plan=_to_plan(response.parsed), attempts=attempt,
                                raw_responses=raw_responses, total_latency_ms=total_latency_ms)

    return PlanningOutcome(succeeded=False, plan=None, attempts=attempt,
                            raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                            error="Exhausted retries")
