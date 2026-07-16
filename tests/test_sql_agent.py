"""
Tests the SQL generation agent's retry loop against a scripted fake
client AND a scripted fake executor, so both the "malformed response"
repair path and the "real DuckDB error" repair path can be verified
without spending real OpenAI calls or needing a real DuckDB file.

Run:
    python -m tests.test_sql_agent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.clients.common import LLMResponse
from src.clients.exceptions import LLMCallError, LLMJSONParseError
from src.db.executor import QueryResult
from src.schema.catalog import TableIndex
from src.schema.joins import JoinEdge, JoinHop, JoinPlan
from src.schema.validator import ValidationResult
from src.agents.sql_generation import generate_and_execute_sql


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


class ScriptedExecutor:
    """Each script entry is a QueryResult to return, in order."""

    def __init__(self, script: list[QueryResult]):
        self.script = script
        self.calls: list[str] = []

    def __call__(self, sql: str, db_path=None):
        self.calls.append(sql)
        idx = len(self.calls) - 1
        if idx >= len(self.script):
            raise AssertionError("ScriptedExecutor ran out of scripted results")
        return self.script[idx]


def _fixture_validation_and_plan():
    validation = ValidationResult(
        valid_tables=["STORE_SALES", "DATE_DIM"],
        valid_dimensions={"DATE_DIM": ["D_YEAR", "D_MOY"]},
        valid_metrics={"STORE_SALES": ["SS_NET_PROFIT"]},
    )
    schema_index = {
        "STORE_SALES": TableIndex(metrics={"SS_NET_PROFIT": "sum(SS_NET_PROFIT)"}),
        "DATE_DIM": TableIndex(),
    }
    edge = JoinEdge("STORE_SALES_TO_DATE_DIM", "STORE_SALES", "DATE_DIM",
                     [("SS_SOLD_DATE_SK", "D_DATE_SK")])
    plan = JoinPlan(anchor_table="STORE_SALES",
                     hops=[JoinHop("STORE_SALES", "DATE_DIM", candidates=[edge])])
    return validation, schema_index, plan


def _success_result(sql: str) -> QueryResult:
    import pandas as pd
    return QueryResult(success=True, dataframe=pd.DataFrame({"a": [1]}), row_count=1,
                        truncated=False, elapsed_ms=5.0, error=None, sql_executed=sql)


def _failure_result(sql: str, error: str) -> QueryResult:
    return QueryResult(success=False, dataframe=None, row_count=0, truncated=False,
                        elapsed_ms=5.0, error=error, sql_executed=sql)


def test_succeeds_first_try():
    validation, schema_index, plan = _fixture_validation_and_plan()
    client = ScriptedClient([{"sql": "SELECT 1"}])
    executor = ScriptedExecutor([_success_result("SELECT 1")])
    outcome = generate_and_execute_sql("monthly trend", validation, plan, schema_index,
                                        client, executor_fn=executor, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 1
    print("PASS: succeeds on first try")


def test_recovers_from_sql_execution_error():
    validation, schema_index, plan = _fixture_validation_and_plan()
    client = ScriptedClient([
        {"sql": "SELECT ss.SS_TYPO FROM STORE_SALES ss"},
        {"sql": "SELECT SUM(ss.SS_NET_PROFIT) FROM STORE_SALES ss"},
    ])
    executor = ScriptedExecutor([
        _failure_result("SELECT ss.SS_TYPO FROM STORE_SALES ss", "Binder Error: column SS_TYPO not found"),
        _success_result("SELECT SUM(ss.SS_NET_PROFIT) FROM STORE_SALES ss"),
    ])
    outcome = generate_and_execute_sql("total net profit", validation, plan, schema_index,
                                        client, executor_fn=executor, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 2
    # confirm the real DuckDB error text was actually fed back into the repair prompt
    assert "SS_TYPO not found" in client.calls[1]
    print("PASS: recovers from real SQL execution error on retry")


def test_recovers_from_malformed_json():
    validation, schema_index, plan = _fixture_validation_and_plan()
    client = ScriptedClient([
        LLMJSONParseError("not json", ValueError("boom")),
        {"sql": "SELECT SUM(ss.SS_NET_PROFIT) FROM STORE_SALES ss"},
    ])
    executor = ScriptedExecutor([
        _success_result("SELECT SUM(ss.SS_NET_PROFIT) FROM STORE_SALES ss"),
    ])
    outcome = generate_and_execute_sql("total net profit", validation, plan, schema_index,
                                        client, executor_fn=executor, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 2
    print("PASS: recovers from malformed JSON on retry")


def test_recovers_from_missing_sql_field():
    validation, schema_index, plan = _fixture_validation_and_plan()
    client = ScriptedClient([
        {"query": "SELECT 1"},  # wrong key name -- no 'sql' field
        {"sql": "SELECT SUM(ss.SS_NET_PROFIT) FROM STORE_SALES ss"},
    ])
    executor = ScriptedExecutor([
        _success_result("SELECT SUM(ss.SS_NET_PROFIT) FROM STORE_SALES ss"),
    ])
    outcome = generate_and_execute_sql("total net profit", validation, plan, schema_index,
                                        client, executor_fn=executor, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 2
    print("PASS: recovers from a response missing the 'sql' field")


def test_exhausts_retries_and_fails_gracefully():
    validation, schema_index, plan = _fixture_validation_and_plan()
    bad_sql = {"sql": "SELECT ss.NOPE FROM STORE_SALES ss"}
    client = ScriptedClient([bad_sql, bad_sql])  # max_retries=1 -> 2 total attempts
    executor = ScriptedExecutor([
        _failure_result(bad_sql["sql"], "Binder Error: column NOPE not found"),
        _failure_result(bad_sql["sql"], "Binder Error: column NOPE not found"),
    ])
    outcome = generate_and_execute_sql("nonsense", validation, plan, schema_index,
                                        client, executor_fn=executor, max_retries=1)
    assert not outcome.succeeded
    assert outcome.attempts == 2
    assert "NOPE not found" in outcome.error
    print("PASS: exhausts retries and fails gracefully without raising")


def test_connectivity_failure_short_circuits():
    validation, schema_index, plan = _fixture_validation_and_plan()
    client = ScriptedClient([LLMCallError("OpenAI unreachable")])
    executor = ScriptedExecutor([])  # should never be called
    outcome = generate_and_execute_sql("anything", validation, plan, schema_index,
                                        client, executor_fn=executor, max_retries=2)
    assert not outcome.succeeded
    assert outcome.attempts == 1
    assert len(executor.calls) == 0
    print("PASS: connectivity failure short-circuits without ever reaching the executor")


def test_recovers_from_multi_column_kpi_result():
    # the real bug found: a KPI query that adds explanatory intermediate
    # columns alongside the real answer (e.g. numerator, denominator, AND
    # the ratio) is ambiguous downstream -- extract_kpi_value has no way
    # to know which of N columns is the actual headline value. is_kpi=True
    # should treat a multi-column success as retriable, same as empty.
    import pandas as pd
    validation, schema_index, plan = _fixture_validation_and_plan()
    multi_col_sql = "SELECT SUM(a) AS total, SUM(b) AS returns, SUM(b)/SUM(a) AS rate FROM x"
    single_col_sql = "SELECT SUM(b)/SUM(a) AS rate FROM x"
    client = ScriptedClient([{"sql": multi_col_sql}, {"sql": single_col_sql}])
    multi_col_result = QueryResult(
        success=True, dataframe=pd.DataFrame({"total": [100.0], "returns": [50.0], "rate": [0.5]}),
        row_count=1, truncated=False, elapsed_ms=5.0, error=None, sql_executed=multi_col_sql,
    )
    single_col_result = _success_result(single_col_sql)
    executor = ScriptedExecutor([multi_col_result, single_col_result])
    outcome = generate_and_execute_sql("web return rate", validation, plan, schema_index,
                                        client, executor_fn=executor, max_retries=2, is_kpi=True)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 2
    assert "EXACTLY ONE column" in client.calls[1]
    print("PASS: a multi-column KPI result triggers a retry with a clear single-column instruction")


def test_does_not_retry_multi_column_result_when_not_a_kpi():
    # regression guard: charts are SUPPOSED to have multiple columns
    # (x, y, color_by) -- is_kpi=False (the default) must never trigger
    # this retry path.
    import pandas as pd
    validation, schema_index, plan = _fixture_validation_and_plan()
    sql = "SELECT D_YEAR, D_MOY, SUM(SS_NET_PROFIT) AS total FROM x GROUP BY D_YEAR, D_MOY"
    client = ScriptedClient([{"sql": sql}])
    multi_col_result = QueryResult(
        success=True, dataframe=pd.DataFrame({"D_YEAR": [2001], "D_MOY": [1], "total": [100.0]}),
        row_count=1, truncated=False, elapsed_ms=5.0, error=None, sql_executed=sql,
    )
    executor = ScriptedExecutor([multi_col_result])
    outcome = generate_and_execute_sql("monthly trend", validation, plan, schema_index,
                                        client, executor_fn=executor, max_retries=2, is_kpi=False)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 1
    print("PASS: a multi-column chart result is NOT treated as retriable (is_kpi=False)")


def test_ambiguous_join_renders_both_options():
    from src.agents.sql_generation import render_join_plan_text
    edge_a = JoinEdge("CATALOG_SALES_TO_DATE_DIM", "CATALOG_SALES", "DATE_DIM", [("CS_SOLD_DATE_SK", "D_DATE_SK")])
    edge_b = JoinEdge("CATALOG_SALES_TO_DATE_DIM_2", "CATALOG_SALES", "DATE_DIM", [("CS_SHIP_DATE_SK", "D_DATE_SK")])
    plan = JoinPlan(anchor_table="CATALOG_SALES",
                     hops=[JoinHop("CATALOG_SALES", "DATE_DIM", candidates=[edge_a, edge_b])])
    text = render_join_plan_text(plan)
    assert "AMBIGUOUS" in text
    assert "CS_SOLD_DATE_SK" in text and "CS_SHIP_DATE_SK" in text
    print("PASS: ambiguous join renders both candidate options for the model to choose from")


def test_recovers_from_empty_result():
    validation, schema_index, plan = _fixture_validation_and_plan()
    bad_filter_sql = "SELECT SUM(ss.SS_NET_PROFIT) FROM STORE_SALES ss WHERE 1=0"
    good_sql = "SELECT SUM(ss.SS_NET_PROFIT) FROM STORE_SALES ss"
    client = ScriptedClient([{"sql": bad_filter_sql}, {"sql": good_sql}])
    executor = ScriptedExecutor([
        QueryResult(success=True, dataframe=__import__("pandas").DataFrame(),
                    row_count=0, truncated=False, elapsed_ms=5.0, error=None, sql_executed=bad_filter_sql),
        _success_result(good_sql),
    ])
    outcome = generate_and_execute_sql("total net profit", validation, plan, schema_index,
                                        client, executor_fn=executor, max_retries=2)
    assert outcome.succeeded, outcome.error
    assert outcome.attempts == 2
    assert not outcome.empty_result
    # confirm the repair prompt actually nudged about the empty-result / date-range issue
    assert "0 rows" in client.calls[1]
    print("PASS: recovers from an empty (0-row) result on retry")


def test_persistent_empty_result_accepted_not_hard_failed():
    validation, schema_index, plan = _fixture_validation_and_plan()
    sql = "SELECT SUM(ss.SS_NET_PROFIT) FROM STORE_SALES ss WHERE 1=0"
    empty_result = QueryResult(success=True, dataframe=__import__("pandas").DataFrame(),
                                row_count=0, truncated=False, elapsed_ms=5.0, error=None, sql_executed=sql)
    client = ScriptedClient([{"sql": sql}, {"sql": sql}])  # max_retries=1 -> 2 total attempts
    executor = ScriptedExecutor([empty_result, empty_result])
    outcome = generate_and_execute_sql("total net profit", validation, plan, schema_index,
                                        client, executor_fn=executor, max_retries=1)
    # persistent emptiness is accepted (a 0-row chart beats a crashed pipeline) but flagged
    assert outcome.succeeded
    assert outcome.empty_result
    assert outcome.attempts == 2
    print("PASS: persistent empty result is accepted (not hard-failed) but flagged for the caller")


def main():
    test_succeeds_first_try()
    test_recovers_from_sql_execution_error()
    test_recovers_from_malformed_json()
    test_recovers_from_missing_sql_field()
    test_recovers_from_empty_result()
    test_persistent_empty_result_accepted_not_hard_failed()
    test_recovers_from_multi_column_kpi_result()
    test_does_not_retry_multi_column_result_when_not_a_kpi()
    test_exhausts_retries_and_fails_gracefully()
    test_connectivity_failure_short_circuits()
    test_ambiguous_join_renders_both_options()
    print("\nALL PHASE 3 RETRY-LOOP TESTS PASSED")


if __name__ == "__main__":
    main()
