"""
Loads and sanity-checks semantic_schema.yaml.

This is intentionally minimal -- it just confirms the file parses and has
the shape we expect (name/tables/relationships, each table has a
primary_key, etc). The real logic that matters for the pipeline -- join
path resolution across the relationships graph, per-visual sub-schema
filtering, deterministic validation of LLM output against real table/
column/metric names -- belongs to Phase 1 (deterministic core) and lives
in schema/catalog.py and schema/validator.py, not here.
"""

from pathlib import Path

import yaml


class SchemaLoadError(Exception):
    pass


def load_semantic_schema(path: Path | str) -> dict:
    path = Path(path)
    if not path.exists():
        raise SchemaLoadError(f"Semantic schema file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        try:
            schema = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise SchemaLoadError(f"Semantic schema is not valid YAML: {e}") from e

    for key in ("name", "tables", "relationships"):
        if key not in schema:
            raise SchemaLoadError(f"Semantic schema is missing top-level key: '{key}'")

    if not isinstance(schema["tables"], list) or not schema["tables"]:
        raise SchemaLoadError("Semantic schema 'tables' must be a non-empty list")

    for table in schema["tables"]:
        if "name" not in table:
            raise SchemaLoadError("A table entry is missing 'name'")
        if "primary_key" not in table:
            raise SchemaLoadError(f"Table '{table['name']}' is missing 'primary_key'")

    return schema


def summarize_schema(schema: dict) -> str:
    """One-line human-readable summary, used by verify_setup.py."""
    n_tables = len(schema["tables"])
    n_relationships = len(schema["relationships"])
    n_metrics = sum(len(t.get("metrics", [])) for t in schema["tables"])
    tables_without_metrics = [
        t["name"] for t in schema["tables"] if not t.get("metrics")
    ]
    lines = [
        f"{n_tables} tables, {n_relationships} relationships, {n_metrics} defined metrics",
    ]
    if tables_without_metrics:
        lines.append(
            f"Tables with no metrics block ({len(tables_without_metrics)}): "
            f"{', '.join(tables_without_metrics)}"
        )
    return "\n".join(lines)
