"""
Shared data shapes passed between the orchestrator's planning, dispatch,
and finalize stages. Kept in one module since planner.py, pipeline.py,
finalizer.py, and orchestrator.py all need the same vocabulary.
"""

from dataclasses import dataclass, field

import pandas as pd

from src.agents.semantic_filter import SemanticFilterOutcome
from src.agents.sql_generation import SQLGenerationOutcome
from src.db.profiler import DataProfile
from src.schema.joins import JoinPlan


@dataclass
class VisualSpec:
    """One planned visual, produced by the planning call."""
    id: str
    row: str    # "row1" (KPI) | "row2" | "row3"
    kind: str   # "kpi" | "chart"
    label: str
    instruction: str


@dataclass
class DashboardPlan:
    insight_focus: str
    visuals: list[VisualSpec] = field(default_factory=list)

    @property
    def kpis(self) -> list[VisualSpec]:
        return [v for v in self.visuals if v.row == "row1"]

    @property
    def row2_charts(self) -> list[VisualSpec]:
        return [v for v in self.visuals if v.row == "row2"]

    @property
    def row3_charts(self) -> list[VisualSpec]:
        return [v for v in self.visuals if v.row == "row3"]


@dataclass
class VisualResult:
    """Outcome of running one visual through the Phase 1-3 pipeline."""
    spec: VisualSpec
    status: str  # "ok" | "empty" | "failed" | "skipped_budget"
    filter_outcome: SemanticFilterOutcome | None = None
    join_plan: JoinPlan | None = None
    sql_outcome: SQLGenerationOutcome | None = None
    dataframe: pd.DataFrame | None = None
    profile: DataProfile | None = None
    error: str | None = None

    @property
    def has_data(self) -> bool:
        return self.status in ("ok", "empty") and self.dataframe is not None


@dataclass
class KPIResult:
    visual_id: str
    label: str
    value: float | str | None
    format: str = "number"  # "currency" | "number" | "percent"
    unavailable: bool = False


@dataclass
class ChartResult:
    visual_id: str
    label: str
    chart_type: str | None
    x: str | None = None
    y: str | None = None
    color_by: str | None = None
    title: str = ""
    dataframe: pd.DataFrame | None = None
    unavailable: bool = False


@dataclass
class DashboardResult:
    insight_text: str
    kpis: list[KPIResult] = field(default_factory=list)
    row2_charts: list[ChartResult] = field(default_factory=list)
    row3_charts: list[ChartResult] = field(default_factory=list)
    diagnostics: list[dict] = field(default_factory=list)
    # Round-tripped so a stateless caller (e.g. Streamlit's per-session
    # state) can hand these back into Orchestrator.refine() later --
    # the Orchestrator itself must stay stateless since it's shared
    # across all users of the app (st.cache_resource is process-wide,
    # not per-session).
    plan: "DashboardPlan | None" = None
    visual_results: list["VisualResult"] = field(default_factory=list)
    # Set only when a refine() call couldn't confidently match the
    # follow-up to any existing visual -- the dashboard is returned
    # unchanged, and the UI should surface this as a distinct notice
    # rather than silently doing nothing.
    refinement_note: str | None = None
