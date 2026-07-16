"""
Two views of the semantic schema, built once at startup and reused:

1. Compact catalog (build_compact_catalog / render_catalog_text) -- a
   stripped-down version of the schema (names + metric synonyms only, no
   sample_values/data_types/full descriptions) sized to fit comfortably in
   a 7B local model's context window. This is what gets embedded in the
   per-visual Ollama filtering prompt.

2. Schema index (build_schema_index) -- fast O(1) lookup structures used
   by validator.py to check whether a table/column/metric name the model
   returned actually exists, without re-parsing the YAML on every call.

Both are derived from the same loaded schema dict (see schema/loader.py)
so there's exactly one source of truth.
"""

from dataclasses import dataclass, field


def _first_sentence(text: str, max_chars: int = 140) -> str:
    if not text:
        return ""
    sentence = text.split(". ")[0].strip()
    if not sentence.endswith("."):
        sentence += "."
    if len(sentence) > max_chars:
        sentence = sentence[: max_chars - 1].rstrip() + "…"
    return sentence


def _extract_agg(expr: str) -> str:
    """metrics store expr like 'avg(CS_LIST_PRICE)' -- pull out the
    aggregation function name for display in the compact catalog.
    """
    if "(" in expr:
        return expr.split("(", 1)[0].strip().lower()
    return "expr"


# ---------------------------------------------------------------------
# 1. Compact catalog (for prompts)
# ---------------------------------------------------------------------

def build_compact_catalog(schema: dict) -> dict:
    """Returns {table_name: {description, dimensions: [name,...],
    time_dimensions: [name,...], metrics: [{name, agg, synonyms}]}}
    """
    catalog = {}
    for table in schema["tables"]:
        name = table["name"]
        catalog[name] = {
            "description": _first_sentence(table.get("description", "")),
            "dimensions": [d["name"] for d in table.get("dimensions", [])],
            "time_dimensions": [d["name"] for d in table.get("time_dimensions", [])],
            "metrics": [
                {
                    "name": m["name"],
                    "agg": _extract_agg(m.get("expr", "")),
                    "synonyms": m.get("synonyms", []),
                }
                for m in table.get("metrics", [])
            ],
        }
    return catalog


def render_catalog_text(catalog: dict, table_names: list[str] | None = None) -> str:
    """Renders the compact catalog as plain text for embedding in an
    Ollama prompt. Pass table_names to render only a subset (not used in
    Phase 1 -- per-visual filtering in Phase 2 sees the full catalog since
    it doesn't know which tables are relevant yet).
    """
    lines = []
    names = table_names or sorted(catalog.keys())
    for name in names:
        entry = catalog.get(name)
        if entry is None:
            continue
        lines.append(f"TABLE {name}: {entry['description']}")
        all_dims = entry["dimensions"] + entry["time_dimensions"]
        if all_dims:
            lines.append(f"  dimensions: {', '.join(all_dims)}")
        if entry["metrics"]:
            metric_bits = []
            for m in entry["metrics"]:
                info_parts = [m["agg"]]
                if m["synonyms"]:
                    info_parts.append(f"a.k.a. {', '.join(m['synonyms'])}")
                metric_bits.append(f"{m['name']} ({'; '.join(info_parts)})")
            lines.append(f"  metrics: {', '.join(metric_bits)}")
        lines.append("")
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------
# 2. Schema index (for validation)
# ---------------------------------------------------------------------

@dataclass
class TableIndex:
    dimensions: set[str] = field(default_factory=set)
    time_dimensions: set[str] = field(default_factory=set)
    metrics: dict[str, str] = field(default_factory=dict)  # name -> expr
    primary_key: list[str] = field(default_factory=list)

    @property
    def all_columns(self) -> set[str]:
        return self.dimensions | self.time_dimensions


def build_schema_index(schema: dict) -> dict[str, TableIndex]:
    """Table name -> TableIndex, all names upper-cased for
    case-insensitive lookups (LLMs are inconsistent about casing).
    """
    index: dict[str, TableIndex] = {}
    for table in schema["tables"]:
        name = table["name"].upper()
        idx = TableIndex(
            dimensions={d["name"].upper() for d in table.get("dimensions", [])},
            time_dimensions={d["name"].upper() for d in table.get("time_dimensions", [])},
            metrics={m["name"].upper(): m.get("expr", "") for m in table.get("metrics", [])},
            primary_key=[c.upper() for c in table.get("primary_key", {}).get("columns", [])],
        )
        index[name] = idx
    return index
