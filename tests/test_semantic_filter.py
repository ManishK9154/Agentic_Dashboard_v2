"""
Tests the semantic filter agent's retry loop against a scripted fake
client, so the repair logic (structural retry, hallucination retry,
exhaustion) can be verified without a real Ollama server -- useful both
here and for you to re-run after any future change to the retry logic.

Run:
    python -m tests.test_semantic_filter
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.clients.common import LLMResponse
from src.clients.exceptions import LLMCallError, LLMJSONParseError
from src.schema.catalog import build_schema_index
from src.schema.loader import load_semantic_schema
from src.agents.semantic_filter import filter_semantic_model
from config.settings import settings


class ScriptedClient:
    """Each entry in `script` is either:
      - an Exception instance -> raised on that call
      - a dict -> wrapped into an LLMResponse(parsed=dict, raw_text=str(dict))
    """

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


def _load_index():
    schema = load_semantic_schema(settings.semantic_schema_full_path)
    return build_schema_index(schema)


def test_succeeds_first_try(index):
    client = ScriptedClient([
        {"tables": ["STORE_SALES", "DATE_DIM"],
         "dimensions": {"DATE_DIM": ["D_YEAR", "D_MOY"]},
         "metrics": {"STORE_SALES": ["SS_NET_PROFIT"]}},
    ])
    outcome = filter_semantic_model("monthly trend of net profit", "CATALOG TEXT", index, client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 1
    assert outcome.validation.valid_tables == ["STORE_SALES", "DATE_DIM"]
    print("PASS: succeeds on first try")


def test_recovers_from_hallucination(index):
    client = ScriptedClient([
        # attempt 1: entirely hallucinated -- not usable, should trigger a semantic repair retry
        {"tables": ["SALES_FACT"], "dimensions": {}, "metrics": {"SALES_FACT": ["TOTAL_REVENUE"]}},
        # attempt 2: corrected
        {"tables": ["STORE_SALES"], "dimensions": {}, "metrics": {"STORE_SALES": ["SS_NET_PROFIT"]}},
    ])
    outcome = filter_semantic_model("total store net profit", "CATALOG TEXT", index, client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 2
    assert outcome.validation.valid_tables == ["STORE_SALES"]
    # confirm the repair prompt actually told the model what was wrong
    assert "SALES_FACT" in client.calls[1]
    print("PASS: recovers from hallucination on retry")


def test_recovers_from_malformed_json(index):
    client = ScriptedClient([
        LLMJSONParseError("not json at all", ValueError("boom")),
        {"tables": ["STORE_SALES"], "dimensions": {}, "metrics": {"STORE_SALES": ["SS_NET_PROFIT"]}},
    ])
    outcome = filter_semantic_model("total store net profit", "CATALOG TEXT", index, client, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 2
    print("PASS: recovers from malformed JSON on retry")


def test_exhausts_retries_and_fails_gracefully(index):
    always_bad = {"tables": ["MADE_UP_TABLE"], "dimensions": {}, "metrics": {}}
    client = ScriptedClient([always_bad, always_bad])  # max_retries=1 -> 2 total attempts
    outcome = filter_semantic_model("nonsense request", "CATALOG TEXT", index, client, max_retries=1)
    assert not outcome.succeeded
    assert outcome.attempts == 2
    assert "MADE_UP_TABLE" in (outcome.error or "") or outcome.validation.warnings
    print("PASS: exhausts retries and fails gracefully without raising")


def test_connectivity_failure_short_circuits(index):
    client = ScriptedClient([LLMCallError("Ollama unreachable")])
    outcome = filter_semantic_model("anything", "CATALOG TEXT", index, client, max_retries=2)
    assert not outcome.succeeded
    assert outcome.attempts == 1  # should NOT retry a connectivity failure -- that's the client's job, not ours
    print("PASS: connectivity failure short-circuits without retrying here")


def main():
    index = _load_index()
    test_succeeds_first_try(index)
    test_recovers_from_hallucination(index)
    test_recovers_from_malformed_json(index)
    test_exhausts_retries_and_fails_gracefully(index)
    test_connectivity_failure_short_circuits(index)
    print("\nALL PHASE 2 RETRY-LOOP TESTS PASSED")


if __name__ == "__main__":
    main()
