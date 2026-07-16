"""
Phase 3: OpenAI-based per-visual SQL generation agent.

Takes one visual's instruction plus the validated, filtered sub-schema
from Phase 2 (src/agents/semantic_filter.py) and the resolved join plan
from Phase 1 (src/schema/joins.py), and produces the SQL for that visual.

Unlike the semantic filter agent, this one's retry loop is driven by real
DuckDB execution errors, not just structural/semantic validation --
generation and execution are interleaved: generate -> execute -> if it
fails, feed the *actual* DuckDB error back and try again. This is more
informative than a generic repair prompt, since the model gets to see
exactly what DuckDB objected to.

Disambiguation of ambiguous joins (e.g. CATALOG_SALES -> DATE_DIM having
both a sold-date and ship-date path) happens HERE, not in the
deterministic join resolver -- this is the one place in the pipeline
that genuinely needs semantic judgment about which join matches the
instruction's intent.
"""

from dataclasses import dataclass, field

from config.settings import settings
from src.clients.exceptions import LLMCallError, LLMJSONParseError
from src.db.executor import QueryResult, execute_guarded_query
from src.schema.catalog import TableIndex
from src.schema.joins import JoinPlan
from src.schema.validator import ValidationResult


SYSTEM_PROMPT = """You are a SQL generation assistant for a TPC-DS DuckDB data warehouse.

Given one chart/KPI instruction, the exact tables/columns/metrics available to you, and a resolved join plan, write a single DuckDB SQL SELECT query that answers the instruction.

Rules:
- Use ONLY the tables, columns, and metric expressions given -- never invent a column or table name.
- For each metric, use EXACTLY the aggregation function given (e.g. if told SS_NET_PROFIT = sum(SS_NET_PROFIT), write SUM(alias.SS_NET_PROFIT) -- do not switch to AVG or any other aggregation).
- Use the join plan exactly as given. If a join is marked AMBIGUOUS, pick whichever option's meaning best matches the instruction, and use ONLY that one option in your query.
- Alias each table with a short lowercase alias derived from its name (e.g. STORE_SALES -> ss, DATE_DIM -> dd) and use those aliases consistently throughout.
- If the AVAILABLE SCHEMA includes more than one fact table (a table whose name contains _SALES or _RETURNS) and the instruction asks to combine, compare, or total data ACROSS them (e.g. "web and catalog combined", "across channels"), query each fact table independently in its own SELECT and combine the results with UNION ALL. Do NOT join two fact tables to each other through a shared dimension table (e.g. joining CATALOG_RETURNS to WEB_RETURNS via CUSTOMER) -- that multiplies matching rows for any entity present on both sides (a fan-out) and silently produces wrong totals. Only join a fact table to its own dimension tables, never to another fact table.
  RULE: every branch of a UNION ALL must be a COMPLETE, SELF-CONTAINED query built from that branch's own fact table alone. Never reference a table alias that was introduced in a different branch -- each branch's FROM/JOIN clause should be written as if the other branch didn't exist. This applies even when a branch also needs its own dimension join (date, item, promotion, etc.) -- build that join fresh, from that branch's own fact table, using that fact table's own foreign key column. Do not reuse another branch's join path to reach the same dimension.
  EXAMPLE 1 -- simple combined total:
    WRONG (fan-out): SELECT SUM(cr.CR_RETURN_AMOUNT) + SUM(wr.WR_RETURN_AMT) FROM CATALOG_RETURNS cr JOIN CUSTOMER c ON cr.CR_RETURNING_CUSTOMER_SK = c.C_CUSTOMER_SK JOIN WEB_RETURNS wr ON c.C_CUSTOMER_SK = wr.WR_RETURNING_CUSTOMER_SK
    RIGHT: SELECT SUM(CR_RETURN_AMOUNT) AS amt FROM CATALOG_RETURNS UNION ALL SELECT SUM(WR_RETURN_AMT) AS amt FROM WEB_RETURNS
  EXAMPLE 2 -- each branch ALSO needs its own dimension join (this is where mistakes happen most):
    WRONG (second branch reaches for the first branch's alias to get a date column instead of using its own): SELECT dd.D_MONTH_SEQ, SUM(cr.CR_RETURN_AMOUNT) FROM CATALOG_RETURNS cr JOIN DATE_DIM dd ON cr.CR_RETURNED_DATE_SK = dd.D_DATE_SK GROUP BY dd.D_MONTH_SEQ UNION ALL SELECT dd.D_MONTH_SEQ, SUM(wr.WR_RETURN_AMT) FROM WEB_RETURNS wr JOIN CUSTOMER c ON wr.WR_RETURNING_CUSTOMER_SK = c.C_CUSTOMER_SK JOIN CATALOG_RETURNS cr ON cr.CR_RETURNING_CUSTOMER_SK = c.C_CUSTOMER_SK JOIN DATE_DIM dd ON cr.CR_RETURNED_DATE_SK = dd.D_DATE_SK GROUP BY dd.D_MONTH_SEQ
    RIGHT (each branch joins to DATE_DIM using its OWN fact table's OWN date column): SELECT dd.D_MONTH_SEQ, SUM(cr.CR_RETURN_AMOUNT) FROM CATALOG_RETURNS cr JOIN DATE_DIM dd ON cr.CR_RETURNED_DATE_SK = dd.D_DATE_SK GROUP BY dd.D_MONTH_SEQ UNION ALL SELECT dd.D_MONTH_SEQ, SUM(wr.WR_RETURN_AMT) FROM WEB_RETURNS wr JOIN DATE_DIM dd ON wr.WR_RETURNED_DATE_SK = dd.D_DATE_SK GROUP BY dd.D_MONTH_SEQ
  EXAMPLE 3 -- a RATIO combined across channels (each channel's numerator and denominator must be computed independently, never joined together):
    WRONG: one big join chain connecting CATALOG_SALES to WEB_RETURNS and WEB_SALES via shared CUSTOMER, fanning out every piece against every other piece
    RIGHT: compute each channel's (numerator, denominator) pair from that channel's own correctly-joined subquery, then combine only the final scalars, e.g. SELECT (web.ret + cat.ret) / NULLIF(web.sales + cat.sales, 0) AS return_rate FROM (SELECT SUM(wr.WR_RETURN_AMT) AS ret, SUM(ws.WS_NET_PAID) AS sales FROM WEB_SALES ws JOIN WEB_RETURNS wr ON ws.WS_ITEM_SK = wr.WR_ITEM_SK AND ws.WS_ORDER_NUMBER = wr.WR_ORDER_NUMBER) web, (SELECT SUM(cr.CR_RETURN_AMOUNT) AS ret, SUM(cs.CS_NET_PAID) AS sales FROM CATALOG_SALES cs JOIN CATALOG_RETURNS cr ON cs.CS_ITEM_SK = cr.CR_ITEM_SK AND cs.CS_ORDER_NUMBER = cr.CR_ORDER_NUMBER) cat
- If the instruction specifies a time grain (e.g. "month level", "monthly", "yearly", "weekly", "daily"), GROUP BY the column(s) that match that exact grain -- e.g. D_MONTH_SEQ (or D_YEAR + D_MOY together) for month-level, D_YEAR alone for yearly. Never group by a finer grain than requested (e.g. D_DATE_ID or D_DATE, which are daily business keys) -- that produces far more rows than the instruction asked for and defeats the requested aggregation.
- If the instruction asks for a single headline number (a KPI, not a chart), your SELECT must return EXACTLY ONE column -- the final computed value only. Do not include intermediate or explanatory columns alongside it (e.g. if computing a rate as A/B, select only the ratio, not A and B as extra columns) -- a downstream KPI card can only display one number and cannot guess which column is the real answer.
- Include a GROUP BY for every selected column that isn't wrapped in an aggregation function.
- Add a reasonable ORDER BY -- by the primary metric descending for a ranking, by date/time ascending for a trend.
- Do not add your own row limit unless the instruction explicitly asks for a top-N ranking (e.g. "top 10"), in which case use exactly that number.
- For relative time filters ("last N years", "most recent period", "this year"), never compute the reference point from DATE_DIM alone (e.g. `(SELECT MAX(D_YEAR) FROM DATE_DIM)`) -- DATE_DIM is generated with a much wider calendar span than any fact table's actual data, often extending decades past where real transactions stop, so anchoring to its own max/min will silently return zero rows. Instead, compute the reference point from the fact table you're actually querying, joined to DATE_DIM, e.g. `(SELECT MAX(dd2.D_YEAR) FROM STORE_SALES ss2 JOIN DATE_DIM dd2 ON ss2.SS_SOLD_DATE_SK = dd2.D_DATE_SK)`.
- Respond with ONLY a JSON object in exactly this shape, no explanation, no markdown code fences:
{"sql": "SELECT ..."}
"""


@dataclass
class SQLGenerationOutcome:
    succeeded: bool
    sql: str | None
    query_result: QueryResult | None
    attempts: int
    raw_responses: list[str] = field(default_factory=list)
    total_latency_ms: float = 0.0
    error: str | None = None
    empty_result: bool = False


def render_schema_context_text(validation: ValidationResult, schema_index: dict[str, TableIndex]) -> str:
    lines = []
    for table in validation.valid_tables:
        lines.append(f"{table}:")
        dims = validation.valid_dimensions.get(table, [])
        if dims:
            lines.append(f"  dimensions available: {', '.join(dims)}")
        metric_names = validation.valid_metrics.get(table, [])
        if metric_names:
            metric_bits = []
            for m in metric_names:
                expr = schema_index[table].metrics.get(m, m)
                metric_bits.append(f"{m} = {expr}")
            lines.append(f"  metrics available: {'; '.join(metric_bits)}")
    return "\n".join(lines)


def render_join_plan_text(plan: JoinPlan) -> str:
    if not plan.hops:
        return f"No join needed -- query FROM {plan.anchor_table} only."

    lines = [f"anchor table: {plan.anchor_table}"]
    for hop in plan.hops:
        if hop.is_ambiguous:
            lines.append(f"{hop.from_table} -> {hop.to_table} [AMBIGUOUS -- pick ONE option matching the instruction]:")
            for i, candidate in enumerate(hop.candidates):
                label = chr(ord("A") + i)
                cond = " AND ".join(
                    f"{hop.from_table}.{lc} = {hop.to_table}.{rc}" for lc, rc in candidate.columns
                )
                lines.append(f"  option {label} ({candidate.relationship_name}): {cond}")
        else:
            candidate = hop.candidates[0]
            cond = " AND ".join(
                f"{hop.from_table}.{lc} = {hop.to_table}.{rc}" for lc, rc in candidate.columns
            )
            lines.append(f"{hop.from_table} -> {hop.to_table}: {cond}")
    return "\n".join(lines)


def _build_initial_prompt(instruction: str, schema_context: str, join_context: str) -> str:
    return (
        f"Instruction: {instruction}\n\n"
        f"AVAILABLE SCHEMA:\n{schema_context}\n\n"
        f"JOIN PLAN:\n{join_context}"
    )


def _build_repair_prompt(
    instruction: str,
    schema_context: str,
    join_context: str,
    problem_description: str,
    previous_sql_or_text: str,
) -> str:
    base = _build_initial_prompt(instruction, schema_context, join_context)
    return (
        f"{base}\n\n"
        f"Your previous attempt failed: {problem_description}\n"
        f"Your previous response was: {previous_sql_or_text[:800]}\n\n"
        f"Fix the problem and respond again with ONLY the JSON object described above."
    )


def generate_and_execute_sql(
    instruction: str,
    validation: ValidationResult,
    join_plan: JoinPlan,
    schema_index: dict[str, TableIndex],
    client,
    db_path: str | None = None,
    max_retries: int | None = None,
    executor_fn=None,
    is_kpi: bool = False,
) -> SQLGenerationOutcome:
    """`client` needs a `complete_json(system_prompt, user_prompt, model=None,
    temperature=...) -> LLMResponse` method (normally OpenAIClient, kept
    duck-typed for tests -- see tests/test_sql_agent.py). `executor_fn`
    defaults to execute_guarded_query but is injectable so tests can run
    without a real DuckDB file. `is_kpi` enables an extra retry check: a
    KPI result with more than one column is ambiguous downstream (which
    column is the headline value?) and gets treated as retriable, same as
    an empty result.
    """
    executor_fn = executor_fn or execute_guarded_query
    max_retries = max_retries if max_retries is not None else settings.max_retries_per_task

    schema_context = render_schema_context_text(validation, schema_index)
    join_context = render_join_plan_text(join_plan)
    user_prompt = _build_initial_prompt(instruction, schema_context, join_context)

    raw_responses: list[str] = []
    total_latency_ms = 0.0
    last_sql: str | None = None

    attempt = 0
    while attempt <= max_retries:
        attempt += 1
        try:
            response = client.complete_json(system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt,
                                              model=settings.openai_model_sql)
        except LLMJSONParseError as e:
            raw_responses.append(e.raw_text)
            if attempt > max_retries:
                return SQLGenerationOutcome(
                    succeeded=False, sql=last_sql, query_result=None, attempts=attempt,
                    raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                    error=f"Could not parse JSON after {attempt} attempts: {e}",
                )
            user_prompt = _build_repair_prompt(
                instruction, schema_context, join_context,
                f"your response could not be parsed as JSON ({e})", e.raw_text,
            )
            continue
        except LLMCallError as e:
            return SQLGenerationOutcome(
                succeeded=False, sql=last_sql, query_result=None, attempts=attempt,
                raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                error=f"OpenAI call failed: {e}",
            )

        raw_responses.append(response.raw_text)
        total_latency_ms += response.latency_ms

        sql = response.parsed.get("sql") if isinstance(response.parsed, dict) else None
        if not sql or not isinstance(sql, str):
            if attempt > max_retries:
                return SQLGenerationOutcome(
                    succeeded=False, sql=last_sql, query_result=None, attempts=attempt,
                    raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                    error=f"Response missing a 'sql' string field after {attempt} attempts",
                )
            user_prompt = _build_repair_prompt(
                instruction, schema_context, join_context,
                "your response was valid JSON but had no 'sql' string field", response.raw_text,
            )
            continue

        last_sql = sql
        result = executor_fn(sql, db_path=db_path)

        if result.success and is_kpi and result.dataframe is not None and len(result.dataframe.columns) > 1:
            # a KPI is supposed to be a single headline number -- extra
            # columns (even well-intentioned intermediate/explanatory
            # ones) make it ambiguous which column is the actual answer
            # downstream, and silently picking one risks displaying the
            # wrong value under the right label
            if attempt <= max_retries:
                cols = list(result.dataframe.columns)
                user_prompt = _build_repair_prompt(
                    instruction, schema_context, join_context,
                    f"the query returned {len(cols)} columns ({cols}), but a KPI must return "
                    f"EXACTLY ONE column -- the final headline value only. Remove any intermediate "
                    f"or explanatory columns and select only the final computed result.",
                    sql,
                )
                continue
            # fall through to the empty-check/success path below with
            # whatever it is after exhausting retries -- better to return
            # a possibly-ambiguous result than fail the visual outright

        if result.success and result.row_count == 0:
            # DuckDB has no complaint, but an empty chart is a failure from
            # the dashboard's perspective and is almost always a filter bug
            # (see the DATE_DIM range rule above). Worth a couple of retries
            # with a nudge before accepting it as a genuine empty answer.
            if attempt <= max_retries:
                user_prompt = _build_repair_prompt(
                    instruction, schema_context, join_context,
                    "the query executed successfully but returned 0 rows. This usually means a "
                    "WHERE filter is wrong or too restrictive -- especially check any relative "
                    "date/year filters: make sure they're anchored to the actual fact table's date "
                    "range (via a join), not DATE_DIM's full range. Review your filters and try again.",
                    sql,
                )
                continue
            return SQLGenerationOutcome(
                succeeded=True, sql=sql, query_result=result, attempts=attempt,
                raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                empty_result=True,
                error="Query executed successfully but returned 0 rows after exhausting retries",
            )

        if result.success:
            return SQLGenerationOutcome(
                succeeded=True, sql=sql, query_result=result, attempts=attempt,
                raw_responses=raw_responses, total_latency_ms=total_latency_ms,
            )

        if attempt > max_retries:
            return SQLGenerationOutcome(
                succeeded=False, sql=sql, query_result=result, attempts=attempt,
                raw_responses=raw_responses, total_latency_ms=total_latency_ms,
                error=f"SQL failed to execute after {attempt} attempts: {result.error}",
            )
        user_prompt = _build_repair_prompt(
            instruction, schema_context, join_context,
            f"the query failed to execute against DuckDB with this error: {result.error}", sql,
        )

    return SQLGenerationOutcome(
        succeeded=False, sql=last_sql, query_result=None, attempts=attempt,
        raw_responses=raw_responses, total_latency_ms=total_latency_ms,
        error="Exhausted retries",
    )
