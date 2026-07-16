"""
Profiles a query result DataFrame and determines which chart types are
even valid for it. This is the deterministic guardrail on the "dynamic
charts" side of the design: the orchestrator can WANT any chart type it
likes when it finalizes chart specs, but the render layer only accepts
one that this module says is compatible with the actual data shape.

No LLM involvement -- pure pandas + heuristics.
"""

from dataclasses import dataclass, field

import pandas as pd


GEO_COLUMN_HINTS = {"state", "city", "county", "zip", "zipcode", "country", "region", "market"}
DATE_COLUMN_HINTS = {
    "date", "year", "month", "quarter", "day", "week", "dt",
    "_moy", "_doy", "_dow", "_qoy", "_dom",  # TPC-DS date_dim abbreviations
}
ID_COLUMN_HINTS = {"_sk", "_id", "ticket_number", "order_number"}


@dataclass
class ColumnProfile:
    name: str
    role: str  # 'numeric' | 'categorical' | 'datetime' | 'id'
    cardinality: int
    null_pct: float


@dataclass
class DataProfile:
    n_rows: int
    columns: list[ColumnProfile] = field(default_factory=list)

    @property
    def numeric_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.role == "numeric"]

    @property
    def categorical_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.role == "categorical"]

    @property
    def datetime_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.role == "datetime"]

    @property
    def geo_columns(self) -> list[str]:
        return [c.name for c in self.columns if _looks_geo(c.name)]

    @property
    def has_time_series(self) -> bool:
        return bool(self.datetime_columns) and bool(self.numeric_columns)

    @property
    def has_geo(self) -> bool:
        return bool(self.geo_columns) and bool(self.numeric_columns)

    @property
    def is_empty(self) -> bool:
        return self.n_rows == 0


def _looks_geo(col_name: str) -> bool:
    lower = col_name.lower()
    return any(hint in lower for hint in GEO_COLUMN_HINTS)


def _looks_date(col_name: str) -> bool:
    lower = col_name.lower()
    return any(hint in lower for hint in DATE_COLUMN_HINTS)


def _looks_id(col_name: str) -> bool:
    lower = col_name.lower()
    return any(hint in lower for hint in ID_COLUMN_HINTS)


def _classify_column(df: pd.DataFrame, col: str) -> str:
    series = df[col]

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if pd.api.types.is_numeric_dtype(series):
        # surrogate keys / ticket numbers are numeric but structurally IDs,
        # not measures -- they should never be treated as a metric axis
        if _looks_id(col):
            return "id"
        # a numeric column that's really an encoded date (e.g. D_YEAR as int)
        if _looks_date(col):
            return "datetime"
        return "numeric"

    return "categorical"


def profile_dataframe(df: pd.DataFrame) -> DataProfile:
    n_rows = len(df)
    columns = []
    for col in df.columns:
        role = _classify_column(df, col)
        cardinality = int(df[col].nunique(dropna=True)) if n_rows else 0
        null_pct = float(df[col].isna().mean()) if n_rows else 0.0
        columns.append(ColumnProfile(name=col, role=role, cardinality=cardinality, null_pct=null_pct))
    return DataProfile(n_rows=n_rows, columns=columns)


# ---------------------------------------------------------------------
# Chart-type compatibility -- the constrained menu discussed in the plan
# ---------------------------------------------------------------------

ROW2_CHART_TYPES = ("bar", "line", "pie", "donut", "scatter")
ROW3_CHART_TYPES = ("heatmap", "box", "sunburst", "sankey", "choropleth", "line_forecast")


def allowed_chart_types(profile: DataProfile, row: str) -> list[str]:
    """Returns the subset of the row's chart menu that's actually valid
    for this data shape. The orchestrator's finalize step must choose
    from this list -- if it picks something outside it, the chart spec
    validator (used by the render layer) rejects it and the fallback
    ladder kicks in.
    """
    if profile.is_empty:
        return []

    n_numeric = len(profile.numeric_columns)
    n_categorical = len(profile.categorical_columns)

    if row == "row2":
        allowed = []
        if profile.has_time_series:
            allowed += ["line", "bar"]
        if n_categorical >= 1 and n_numeric >= 1:
            allowed += ["bar"]
            # pie/donut only make sense for a reasonably small number of
            # categories -- a 200-category pie chart is unreadable
            top_categorical = next(
                (c for c in profile.columns if c.role == "categorical"), None
            )
            if top_categorical and top_categorical.cardinality <= 12:
                allowed += ["pie", "donut"]
        if n_numeric >= 2:
            allowed += ["scatter"]
        # de-dup, preserve first-seen order
        return list(dict.fromkeys(a for a in allowed if a in ROW2_CHART_TYPES))

    if row == "row3":
        allowed = []
        if profile.has_geo:
            allowed += ["choropleth"]
        if profile.has_time_series:
            allowed += ["line_forecast"]
        if n_numeric >= 1 and n_categorical >= 1:
            allowed += ["box", "heatmap"]
        if n_categorical >= 2 and n_numeric >= 1:
            allowed += ["sunburst"]
        if n_categorical >= 2 and n_numeric >= 1:
            allowed += ["sankey"]
        return list(dict.fromkeys(a for a in allowed if a in ROW3_CHART_TYPES))

    raise ValueError(f"Unknown row: {row!r} (expected 'row2' or 'row3')")
