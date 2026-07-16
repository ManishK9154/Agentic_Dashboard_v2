"""
Routes a follow-up message to exactly one existing visual on the current
dashboard, and rewrites that visual's instruction to incorporate the
requested change. The rewritten instruction re-enters the SAME Phase
1-3 pipeline used for the original dashboard -- refinement isn't a
different code path from generation, it's generation of one visual,
triggered by a different starting point.

Deliberately narrow scope for v1: matches to exactly one EXISTING
visual (same id, same row, same kind) and only rewrites its instruction.
Does not add/remove visuals or move a visual between rows. If the
follow-up doesn't clearly refer to an existing visual, the router says
so explicitly (visual_id: null) rather than guessing -- the caller must
not silently apply a bad match.
"""

from dataclasses import dataclass, field

from config.settings import settings
from src.clients.exceptions import LLMCallError, LLMJSONParseError
from src.orchestrator.models import DashboardPlan


REFINE_SYSTEM_PROMPT = """You are refining an existing dashboard. The user has already seen a dashboard and is asking for a change to ONE part of it.

You are given the list of existing visuals (id, row, label, current instruction) and the user's follow-up message.

Determine which ONE existing visual the user wants changed, and write a new, focused, self-contained instruction for it -- same rules as the original: write it as if briefing a data analyst who has never seen the user's message, answerable with a single SQL query against one fact table plus a small number of dimension tables. Incorporate the requested change into that instruction (a different time grain, a different metric, a different breakdown dimension, a different chart type preference, etc).

If the message does not clearly refer to any ONE existing visual -- it's vague, it's an unrelated new question, or it seems to want multiple visuals changed at once -- respond with visual_id set to null instead of guessing.

Respond with ONLY a JSON object in exactly this shape, no explanation, no markdown code fences:
{"visual_id": "row2_1", "new_instruction": "..."}
or, if no confident match exists:
{"visual_id": null, "reason": "one sentence explaining why no visual matched"}
"""


@dataclass
class RefinementOutcome:
    succeeded: bool
    visual_id: str | None
    new_instruction: str | None
    reason: str | None
    attempts: int
    raw_responses: list[str] = field(default_factory=list)
    total_latency_ms: float = 0.0
    error: str | None = None


def _render_visuals_context(plan: DashboardPlan) -> str:
    lines = []
    for v in plan.visuals:
        lines.append(f'[{v.id}] ({v.row}, {v.kind}) "{v.label}" -- current instruction: {v.instruction}')
    return "\n".join(lines)


def validate_refine_structure(raw: dict) -> list[str]:
    problems = []
    if not isinstance(raw, dict):
        return ["Expected a JSON object"]
    if "visual_id" not in raw:
        problems.append("Missing key 'visual_id'")
        return problems
    if raw["visual_id"] is not None:
        if not isinstance(raw["visual_id"], str):
            problems.append("'visual_id' must be a string or null")
        if not raw.get("new_instruction") or not isinstance(raw.get("new_instruction"), str):
            problems.append("'new_instruction' must be a non-empty string when 'visual_id' is set")
    return problems


def _build_repair_prompt(message: str, visuals_context: str, problems: list[str], raw_text: str) -> str:
    return (
        f"User's follow-up message: {message}\n\n"
        f"EXISTING VISUALS:\n{visuals_context}\n\n"
        f"Your previous response had these problems: {'; '.join(problems)}\n"
        f"Your previous response was: {raw_text[:500]}\n\n"
        f"Fix the problems and respond again with ONLY the JSON object."
    )


def route_refinement(
    message: str, plan: DashboardPlan, client, max_retries: int | None = None,
) -> RefinementOutcome:
    max_retries = max_retries if max_retries is not None else settings.max_retries_per_task
    visuals_context = _render_visuals_context(plan)
    valid_ids = {v.id for v in plan.visuals}

    user_prompt = f"User's follow-up message: {message}\n\nEXISTING VISUALS:\n{visuals_context}"
    raw_responses: list[str] = []
    total_latency_ms = 0.0

    attempt = 0
    while attempt <= max_retries:
        attempt += 1
        try:
            response = client.complete_json(system_prompt=REFINE_SYSTEM_PROMPT, user_prompt=user_prompt,
                                              model=settings.openai_model_orchestrator)
        except LLMJSONParseError as e:
            raw_responses.append(e.raw_text)
            if attempt > max_retries:
                return RefinementOutcome(succeeded=False, visual_id=None, new_instruction=None, reason=None,
                                          attempts=attempt, raw_responses=raw_responses,
                                          total_latency_ms=total_latency_ms,
                                          error=f"Could not parse JSON after {attempt} attempts: {e}")
            user_prompt = _build_repair_prompt(message, visuals_context, [str(e)], e.raw_text)
            continue
        except LLMCallError as e:
            return RefinementOutcome(succeeded=False, visual_id=None, new_instruction=None, reason=None,
                                      attempts=attempt, raw_responses=raw_responses,
                                      total_latency_ms=total_latency_ms, error=f"OpenAI call failed: {e}")

        raw_responses.append(response.raw_text)
        total_latency_ms += response.latency_ms

        problems = validate_refine_structure(response.parsed)
        visual_id = response.parsed.get("visual_id") if isinstance(response.parsed, dict) else None
        if not problems and visual_id is not None and visual_id not in valid_ids:
            problems = [f"'{visual_id}' is not one of the existing visual ids: {sorted(valid_ids)}"]

        if problems:
            if attempt > max_retries:
                return RefinementOutcome(succeeded=False, visual_id=None, new_instruction=None, reason=None,
                                          attempts=attempt, raw_responses=raw_responses,
                                          total_latency_ms=total_latency_ms,
                                          error=f"Invalid response after {attempt} attempts: {problems}")
            user_prompt = _build_repair_prompt(message, visuals_context, problems, response.raw_text)
            continue

        return RefinementOutcome(
            succeeded=True, visual_id=visual_id,
            new_instruction=response.parsed.get("new_instruction") if visual_id else None,
            reason=response.parsed.get("reason") if not visual_id else None,
            attempts=attempt, raw_responses=raw_responses, total_latency_ms=total_latency_ms,
        )

    return RefinementOutcome(succeeded=False, visual_id=None, new_instruction=None, reason=None,
                              attempts=attempt, raw_responses=raw_responses,
                              total_latency_ms=total_latency_ms, error="Exhausted retries")
