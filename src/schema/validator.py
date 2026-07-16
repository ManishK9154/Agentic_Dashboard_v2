"""
Deterministic validation of the Ollama per-visual semantic filter's output.

This is the single most important piece of the self-healing design for
that step: instead of trusting a 7B model's JSON output, every table,
dimension, and metric name it returns gets checked against the real
schema index in O(1) time. Anything hallucinated is stripped and reported
-- cheap, instant, and catches the most common small-model failure mode
before it ever reaches SQL generation.
"""

from dataclasses import dataclass, field

from src.schema.catalog import TableIndex


EXPECTED_FILTER_KEYS = {"tables", "dimensions", "metrics"}


@dataclass
class ValidationResult:
    valid_tables: list[str] = field(default_factory=list)
    valid_dimensions: dict[str, list[str]] = field(default_factory=dict)  # table -> [cols]
    valid_metrics: dict[str, list[str]] = field(default_factory=dict)     # table -> [metric names]
    warnings: list[str] = field(default_factory=list)

    @property
    def is_usable(self) -> bool:
        """True if there's at least one valid table with at least one
        valid dimension or metric -- i.e. enough to attempt SQL generation.
        If False, the orchestrator should retry the Ollama call with the
        warnings fed back as a repair prompt, or fall back entirely.
        """
        if not self.valid_tables:
            return False
        return any(self.valid_dimensions.values()) or any(self.valid_metrics.values())

    def to_prompt_context(self) -> dict:
        """Shape this feeds forward to SQL generation -- only validated,
        real schema elements, nothing the model invented.
        """
        return {
            "tables": self.valid_tables,
            "dimensions": self.valid_dimensions,
            "metrics": self.valid_metrics,
        }


def validate_structure(raw: dict) -> list[str]:
    """Checks the raw LLM output has the expected top-level shape before
    we try to validate its contents. Returns a list of structural
    problems (empty if fine). A non-empty result should trigger a repair
    retry rather than proceeding to content validation.
    """
    problems = []
    if not isinstance(raw, dict):
        return [f"Expected a JSON object, got {type(raw).__name__}"]

    missing = EXPECTED_FILTER_KEYS - raw.keys()
    if missing:
        problems.append(f"Missing expected keys: {sorted(missing)}")

    if "tables" in raw and not isinstance(raw["tables"], list):
        problems.append("'tables' must be a list of table names")
    if "dimensions" in raw and not isinstance(raw["dimensions"], dict):
        problems.append("'dimensions' must be an object mapping table name -> list of column names")
    if "metrics" in raw and not isinstance(raw["metrics"], dict):
        problems.append("'metrics' must be an object mapping table name -> list of metric names")

    return problems


def validate_filtered_schema(
    raw: dict,
    schema_index: dict[str, TableIndex],
) -> ValidationResult:
    """Strips any table/column/metric name not present in schema_index.
    Assumes validate_structure(raw) has already passed (call it first and
    handle structural problems separately -- those need a different repair
    prompt than a hallucinated name does).
    """
    result = ValidationResult()

    raw_tables = raw.get("tables", []) or []
    raw_dimensions = raw.get("dimensions", {}) or {}
    raw_metrics = raw.get("metrics", {}) or {}

    for table_name in raw_tables:
        key = str(table_name).upper().strip()
        if key not in schema_index:
            result.warnings.append(f"Unknown table '{table_name}' -- dropped")
            continue
        result.valid_tables.append(key)

    valid_table_set = set(result.valid_tables)

    for table_name, cols in raw_dimensions.items():
        key = str(table_name).upper().strip()
        if key not in valid_table_set:
            result.warnings.append(
                f"Dimensions given for '{table_name}' but that table wasn't in a valid tables list -- dropped"
            )
            continue
        allowed = schema_index[key].all_columns
        kept = []
        for col in cols or []:
            col_key = str(col).upper().strip()
            if col_key in allowed:
                kept.append(col_key)
            else:
                result.warnings.append(f"Unknown column '{col}' on table '{table_name}' -- dropped")
        if kept:
            result.valid_dimensions[key] = kept

    for table_name, metric_names in raw_metrics.items():
        key = str(table_name).upper().strip()
        if key not in valid_table_set:
            result.warnings.append(
                f"Metrics given for '{table_name}' but that table wasn't in a valid tables list -- dropped"
            )
            continue
        allowed = schema_index[key].metrics
        kept = []
        for m in metric_names or []:
            m_key = str(m).upper().strip()
            if m_key in allowed:
                kept.append(m_key)
            else:
                result.warnings.append(f"Unknown metric '{m}' on table '{table_name}' -- dropped")
        if kept:
            result.valid_metrics[key] = kept

    return result
