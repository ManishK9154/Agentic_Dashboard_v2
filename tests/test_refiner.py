"""
Run:
    python -m tests.test_refiner
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.clients.common import LLMResponse
from src.clients.exceptions import LLMCallError
from src.orchestrator.models import DashboardPlan, VisualSpec
from src.orchestrator.refiner import route_refinement, validate_refine_structure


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
        if isinstance(step, Exception):
            raise step
        return LLMResponse(raw_text=str(step), parsed=step, model="fake", latency_ms=1.0)


def _fixture_plan():
    return DashboardPlan(
        insight_focus="test focus",
        visuals=[
            VisualSpec("kpi_1", "row1", "kpi", "Total Revenue", "total store net profit"),
            VisualSpec("row2_1", "row2", "chart", "Monthly Trend", "monthly trend of store net profit"),
            VisualSpec("row3_1", "row3", "chart", "By Category", "distribution by category"),
        ],
    )


def test_valid_match_passes_structure_check():
    problems = validate_refine_structure({"visual_id": "row2_1", "new_instruction": "quarterly trend instead"})
    assert problems == [], problems
    print("PASS: a valid match has no structural problems")


def test_no_match_with_reason_passes_structure_check():
    problems = validate_refine_structure({"visual_id": None, "reason": "unrelated new question"})
    assert problems == [], problems
    print("PASS: a null visual_id with a reason has no structural problems")


def test_match_without_instruction_rejected():
    problems = validate_refine_structure({"visual_id": "row2_1"})
    assert any("new_instruction" in p for p in problems), problems
    print("PASS: a match missing new_instruction is rejected")


def test_route_refinement_succeeds_first_try():
    plan = _fixture_plan()
    client = ScriptedClient([{"visual_id": "row2_1", "new_instruction": "quarterly trend of store net profit"}])
    outcome = route_refinement("show that by quarter instead", plan, client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 1
    assert outcome.visual_id == "row2_1"
    assert "quarterly" in outcome.new_instruction
    print("PASS: route_refinement succeeds on first try with a valid match")


def test_route_refinement_recovers_from_hallucinated_id():
    plan = _fixture_plan()
    client = ScriptedClient([
        {"visual_id": "row5_9", "new_instruction": "x"},  # doesn't exist on this dashboard
        {"visual_id": "row2_1", "new_instruction": "quarterly trend of store net profit"},
    ])
    outcome = route_refinement("show that by quarter instead", plan, client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 2
    assert outcome.visual_id == "row2_1"
    assert "row5_9" in client.calls[1]  # repair prompt names the bad id
    print("PASS: route_refinement recovers from a hallucinated visual id on retry")


def test_route_refinement_no_match_returns_reason_not_error():
    plan = _fixture_plan()
    client = ScriptedClient([{"visual_id": None, "reason": "this looks like a brand new, unrelated question"}])
    outcome = route_refinement("what's the weather like today", plan, client, max_retries=2)
    assert outcome.succeeded  # this IS a successful outcome -- "no match" is a valid answer, not a failure
    assert outcome.visual_id is None
    assert outcome.reason
    print("PASS: a confident 'no match' is a succeeded outcome carrying a reason, not an error")


def test_route_refinement_connectivity_failure_short_circuits():
    plan = _fixture_plan()
    client = ScriptedClient([LLMCallError("OpenAI unreachable")])
    outcome = route_refinement("anything", plan, client, max_retries=2)
    assert not outcome.succeeded
    assert outcome.attempts == 1
    print("PASS: connectivity failure short-circuits without retrying here")


def main():
    test_valid_match_passes_structure_check()
    test_no_match_with_reason_passes_structure_check()
    test_match_without_instruction_rejected()
    test_route_refinement_succeeds_first_try()
    test_route_refinement_recovers_from_hallucinated_id()
    test_route_refinement_no_match_returns_reason_not_error()
    test_route_refinement_connectivity_failure_short_circuits()
    print("\nALL REFINER TESTS PASSED")


if __name__ == "__main__":
    main()
