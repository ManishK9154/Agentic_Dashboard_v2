"""
Run:
    python -m tests.test_planner
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.clients.common import LLMResponse
from src.clients.exceptions import LLMCallError
from src.orchestrator.planner import plan_dashboard, validate_plan_structure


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


VALID_PLAN = {
    "insight_focus": "Store performance is declining in the northeast.",
    "kpis": [
        {"id": "kpi_1", "label": "Total Net Profit", "instruction": "total store net profit"},
        {"id": "kpi_2", "label": "Total Orders", "instruction": "total count of store sales tickets"},
    ],
    "row2_charts": [
        {"id": "row2_1", "label": "Monthly Trend", "instruction": "monthly trend of store net profit"},
        {"id": "row2_2", "label": "By State", "instruction": "total store sales by customer state"},
    ],
    "row3_charts": [
        {"id": "row3_1", "label": "Return Reasons", "instruction": "breakdown of store returns by reason"},
        {"id": "row3_2", "label": "Discount Distribution", "instruction": "distribution of discount amount by store"},
    ],
}


def test_valid_plan_passes_structure_check():
    problems = validate_plan_structure(VALID_PLAN)
    assert problems == [], problems
    print("PASS: valid plan has no structural problems")


def test_wrong_kpi_count_rejected():
    bad = dict(VALID_PLAN)
    bad["kpis"] = [VALID_PLAN["kpis"][0]]  # only 1, need 2-4
    problems = validate_plan_structure(bad)
    assert any("kpis" in p for p in problems), problems
    print("PASS: wrong KPI count is rejected")


def test_wrong_row2_count_rejected():
    bad = dict(VALID_PLAN)
    bad["row2_charts"] = VALID_PLAN["row2_charts"] + [VALID_PLAN["row2_charts"][0]]  # 3, need exactly 2
    problems = validate_plan_structure(bad)
    assert any("row2_charts" in p for p in problems), problems
    print("PASS: wrong row2_charts count is rejected")


def test_duplicate_ids_rejected():
    bad = {
        **VALID_PLAN,
        "kpis": [VALID_PLAN["kpis"][0], {**VALID_PLAN["kpis"][1], "id": "kpi_1"}],
    }
    problems = validate_plan_structure(bad)
    assert any("unique" in p for p in problems), problems
    print("PASS: duplicate visual ids are rejected")


def test_plan_dashboard_succeeds_first_try():
    client = ScriptedClient([VALID_PLAN])
    outcome = plan_dashboard("How is the store channel performing?", client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 1
    assert len(outcome.plan.kpis) == 2
    assert len(outcome.plan.row2_charts) == 2
    assert len(outcome.plan.row3_charts) == 2
    print("PASS: plan_dashboard succeeds on first try with a valid plan")


def test_plan_dashboard_recovers_from_wrong_shape():
    bad = dict(VALID_PLAN)
    bad["row3_charts"] = [VALID_PLAN["row3_charts"][0]]  # only 1, need exactly 2
    client = ScriptedClient([bad, VALID_PLAN])
    outcome = plan_dashboard("How is the store channel performing?", client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 2
    assert "row3_charts" in client.calls[1] or "exactly 2" in client.calls[1]
    print("PASS: plan_dashboard recovers from a wrong-shaped plan on retry")


def test_plan_dashboard_connectivity_failure_short_circuits():
    client = ScriptedClient([LLMCallError("OpenAI unreachable")])
    outcome = plan_dashboard("anything", client, max_retries=2)
    assert not outcome.succeeded
    assert outcome.attempts == 1
    print("PASS: connectivity failure short-circuits planning without retrying here")


def main():
    test_valid_plan_passes_structure_check()
    test_wrong_kpi_count_rejected()
    test_wrong_row2_count_rejected()
    test_duplicate_ids_rejected()
    test_plan_dashboard_succeeds_first_try()
    test_plan_dashboard_recovers_from_wrong_shape()
    test_plan_dashboard_connectivity_failure_short_circuits()
    print("\nALL PHASE 4 PLANNER TESTS PASSED")


if __name__ == "__main__":
    main()
