"""
Phase 2: Ollama-based per-visual semantic model filtering agent.

Takes one visual's natural-language instruction (e.g. "monthly trend of
total store net profit, last 3 years") plus the full compact catalog, and
asks the local Ollama model which tables/dimensions/metrics are relevant.

Every response is deterministically validated against the real schema
(src/schema/validator.py) before being trusted. This module owns the
retry loop that repairs:
  - a structurally broken response (missing keys, wrong types) -- caught
    by validate_structure, repaired by re-explaining the expected shape
  - a response with hallucinated names -- caught by validate_filtered_schema,
    repaired by pointing out exactly which names don't exist

Never raises for content problems (bad JSON, hallucinated names) -- those
come back as SemanticFilterOutcome(succeeded=False, ...) so the
orchestrator's fallback ladder can take over. Only raises for genuine
connectivity failures (Ollama unreachable), since no repair prompt fixes that.
"""

from dataclasses import dataclass, field

from config.settings import settings
from src.clients.exceptions import LLMCallError, LLMJSONParseError
from src.schema.catalog import TableIndex
from src.schema.validator import ValidationResult, validate_filtered_schema, validate_structure


SYSTEM_PROMPT_TEMPLATE = """You are a schema-filtering assistant for a TPC-DS data warehouse dashboard.

Given a natural language instruction describing what ONE chart or KPI needs to show, identify exactly which tables, dimension columns, and metrics from the catalog below are relevant to it.

Rules:
- Only use table, dimension, and metric names that appear EXACTLY as written in the catalog below (same spelling and case). Never invent, abbreviate, or guess a name.
- "dimensions" are for grouping, filtering, or breaking data down (a category, a date part, a region, an id).
- "metrics" are pre-aggregated measures (already wrapped in sum(...), avg(...), or count(...) in the catalog) -- use these for the numeric value being measured or charted, never a raw dimension column.
- NEVER put a raw dimension column (an id, a ticket/order number, any column that isn't listed under a table's "metrics") into the "metrics" section, even if the instruction asks to "count" something. If the instruction asks for a count of orders, transactions, or returns, look for a metric in the catalog whose synonyms match that concept (it will already be wrapped in count(...)) -- do not invent one from an order/ticket number column.
- REVENUE vs PROFIT are commonly confused and are NEVER interchangeable -- read carefully which one the instruction means: a *_NET_PAID metric (a.k.a. revenue, sales revenue, net sales revenue) is the amount actually charged/received -- select this for any instruction mentioning revenue, sales amount, sales total, or "how much was sold for". A *_NET_PROFIT metric (a.k.a. profit, gross profit, margin) is revenue minus cost -- select this ONLY when the instruction explicitly says profit, margin, profitability, or "how much was made/earned" (not just "sold"). If the instruction says "revenue" or "sales", the answer is a *_NET_PAID metric, never *_NET_PROFIT, even if a profit metric happens to be sitting right next to it in the catalog.
- TIME_DIM and DATE_DIM are NOT interchangeable despite both having "time" in their theme: DATE_DIM covers calendar dates (day/month/year/quarter) -- use this for any instruction about a date, month, year, quarter, period, trend over time, or date range. TIME_DIM covers only time-of-day (hour/minute/second within a single day) -- use this ONLY for instructions explicitly about time-of-day patterns (e.g. "sales by hour of day"). An instruction mentioning "period" or "time period" almost always means DATE_DIM, not TIME_DIM.
- The catalog shows each metric as NAME (aggregation type; synonyms) -- e.g. "SS_NET_PROFIT (sum; a.k.a. net profit)". When you output a metric name, use ONLY the bare NAME before the parentheses. Never include the aggregation type, "a.k.a.", or any synonym text in your output -- those are annotations for you to read, not part of the name.
- Include only tables that are actually needed. Most instructions need 1-3 tables: one fact table (a _SALES or _RETURNS table) plus 0-2 dimension tables (e.g. DATE_DIM, ITEM, STORE, CUSTOMER).
- Respond with ONLY a JSON object, no explanation, no markdown code fences, in exactly this shape:
{{"tables": ["TABLE_A", "TABLE_B"], "dimensions": {{"TABLE_B": ["COL1", "COL2"]}}, "metrics": {{"TABLE_A": ["METRIC1"]}}}}

CATALOG:
{catalog_text}
"""


@dataclass
class SemanticFilterOutcome:
    validation: ValidationResult
    succeeded: bool
    attempts: int
    raw_responses: list[str] = field(default_factory=list)
    total_latency_ms: float = 0.0
    error: str | None = None


def _build_repair_prompt(
    instruction: str,
    structural_problems: list[str] | None,
    semantic_warnings: list[str] | None,
    raw_text: str,
) -> str:
    lines = [f"Instruction: {instruction}"]
    if structural_problems:
        lines.append(
            "\nYour previous response could not be read as the expected JSON shape: "
            + "; ".join(structural_problems)
        )
        lines.append(f"Your previous response was: {raw_text[:500]}")
        lines.append("Respond again with ONLY valid JSON in the exact shape described above.")
    elif semantic_warnings:
        lines.append(
            "\nYour previous response used names that do not exist in the catalog: "
            + "; ".join(semantic_warnings)
        )
        lines.append(
            "Only use table/column/metric names that appear verbatim in the CATALOG section. Try again."
        )
    return "\n".join(lines)


def filter_semantic_model(
    instruction: str,
    catalog_text: str,
    schema_index: dict[str, TableIndex],
    client,
    max_retries: int | None = None,
) -> SemanticFilterOutcome:
    """`client` needs a `complete_json(system_prompt, user_prompt, model=None,
    temperature=...) -> LLMResponse` method -- normally an OllamaClient, but
    kept duck-typed so tests can pass a scripted fake without touching a
    real model (see tests/test_semantic_filter.py).
    """
    max_retries = max_retries if max_retries is not None else settings.max_retries_per_task
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(catalog_text=catalog_text)

    user_prompt = f"Instruction: {instruction}"
    raw_responses: list[str] = []
    total_latency_ms = 0.0
    last_validation: ValidationResult | None = None

    attempt = 0
    while attempt <= max_retries:
        attempt += 1
        try:
            response = client.complete_json(system_prompt, user_prompt)
        except LLMJSONParseError as e:
            raw_responses.append(e.raw_text)
            if attempt > max_retries:
                return SemanticFilterOutcome(
                    validation=ValidationResult(),
                    succeeded=False,
                    attempts=attempt,
                    raw_responses=raw_responses,
                    total_latency_ms=total_latency_ms,
                    error=f"Could not parse JSON after {attempt} attempts: {e}",
                )
            user_prompt = _build_repair_prompt(instruction, [str(e)], None, e.raw_text)
            continue
        except LLMCallError as e:
            return SemanticFilterOutcome(
                validation=ValidationResult(),
                succeeded=False,
                attempts=attempt,
                raw_responses=raw_responses,
                total_latency_ms=total_latency_ms,
                error=f"Ollama call failed: {e}",
            )

        raw_responses.append(response.raw_text)
        total_latency_ms += response.latency_ms

        structural_problems = validate_structure(response.parsed)
        if structural_problems:
            if attempt > max_retries:
                return SemanticFilterOutcome(
                    validation=ValidationResult(),
                    succeeded=False,
                    attempts=attempt,
                    raw_responses=raw_responses,
                    total_latency_ms=total_latency_ms,
                    error=f"Structurally invalid after {attempt} attempts: {structural_problems}",
                )
            user_prompt = _build_repair_prompt(instruction, structural_problems, None, response.raw_text)
            continue

        validation = validate_filtered_schema(response.parsed, schema_index)
        last_validation = validation

        if validation.is_usable:
            return SemanticFilterOutcome(
                validation=validation,
                succeeded=True,
                attempts=attempt,
                raw_responses=raw_responses,
                total_latency_ms=total_latency_ms,
            )

        if attempt > max_retries:
            return SemanticFilterOutcome(
                validation=validation,
                succeeded=False,
                attempts=attempt,
                raw_responses=raw_responses,
                total_latency_ms=total_latency_ms,
                error=(
                    f"No usable tables/columns/metrics survived validation after "
                    f"{attempt} attempts. Warnings: {validation.warnings}"
                ),
            )
        user_prompt = _build_repair_prompt(instruction, None, validation.warnings, response.raw_text)

    # Defensive fallback -- every failure branch above returns before the
    # loop could exit naturally, but keep this so the function always has
    # an explicit return.
    return SemanticFilterOutcome(
        validation=last_validation or ValidationResult(),
        succeeded=False,
        attempts=attempt,
        raw_responses=raw_responses,
        total_latency_ms=total_latency_ms,
        error="Exhausted retries",
    )
