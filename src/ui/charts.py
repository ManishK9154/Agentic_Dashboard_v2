"""
Renders a validated ChartResult (chart_type, x, y, color_by, dataframe --
already checked by finalizer.py against real columns and cardinality
caps) into a Plotly figure. One builder function per chart_type.

Deliberately dumb: no chart-type inference, no data reshaping beyond what
a given chart type structurally requires (e.g. heatmap's pivot). The
LLM already decided what to show; this module's only job is turning that
validated decision into pixels. If a specific chart type's build fails
for a reason the validators upstream couldn't have caught (e.g. a pivot
producing a degenerate shape), build_figure catches it and the caller
(app.py) falls back to a plain table rather than crashing the page.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.orchestrator.models import ChartResult


class ChartBuildError(Exception):
    pass


def _bar(df: pd.DataFrame, c: ChartResult) -> go.Figure:
    fig = px.bar(df, x=c.x, y=c.y, color=c.color_by, title=c.title)
    fig.update_yaxes(tickformat="~s")
    return fig


def _line(df: pd.DataFrame, c: ChartResult) -> go.Figure:
    fig = px.line(df, x=c.x, y=c.y, color=c.color_by, title=c.title, markers=True)
    fig.update_yaxes(tickformat="~s")
    return fig


def _pie(df: pd.DataFrame, c: ChartResult, hole: float = 0.0) -> go.Figure:
    return px.pie(df, names=c.x, values=c.y, title=c.title, hole=hole)


def _donut(df: pd.DataFrame, c: ChartResult) -> go.Figure:
    return _pie(df, c, hole=0.45)


def _scatter(df: pd.DataFrame, c: ChartResult) -> go.Figure:
    fig = px.scatter(df, x=c.x, y=c.y, color=c.color_by, title=c.title)
    fig.update_xaxes(tickformat="~s")
    fig.update_yaxes(tickformat="~s")
    return fig


def _box(df: pd.DataFrame, c: ChartResult) -> go.Figure:
    fig = px.box(df, x=c.x, y=c.y, color=c.color_by, title=c.title)
    fig.update_yaxes(tickformat="~s")
    return fig


def _heatmap(df: pd.DataFrame, c: ChartResult) -> go.Figure:
    if not c.color_by:
        raise ChartBuildError("heatmap requires color_by (the intensity value)")
    pivot = df.pivot_table(index=c.y, columns=c.x, values=c.color_by, aggfunc="mean")
    fig = go.Figure(data=go.Heatmap(
        z=pivot.values, x=pivot.columns, y=pivot.index, colorscale="Blues",
        colorbar=dict(tickformat="~s"),
    ))
    fig.update_layout(title=c.title, xaxis_title=c.x, yaxis_title=c.y)
    return fig


def _sunburst(df: pd.DataFrame, c: ChartResult) -> go.Figure:
    # best-effort: our chart spec is a flat (x, y, color_by) shape, not a
    # true multi-level hierarchy -- use x (and color_by, if present) as
    # the path levels, y as the segment size
    path = [c.x] + ([c.color_by] if c.color_by else [])
    return px.sunburst(df, path=path, values=c.y, title=c.title)


def _sankey(df: pd.DataFrame, c: ChartResult) -> go.Figure:
    if not c.color_by:
        raise ChartBuildError("sankey requires color_by (used as the target/flow-to node)")
    sources = df[c.x].astype(str).tolist()
    targets = df[c.color_by].astype(str).tolist()
    values = df[c.y].tolist()
    labels = sorted(set(sources) | set(targets))
    index = {label: i for i, label in enumerate(labels)}
    fig = go.Figure(data=go.Sankey(
        node=dict(label=labels, pad=15, thickness=15),
        link=dict(
            source=[index[s] for s in sources],
            target=[index[t] for t in targets],
            value=values,
        ),
    ))
    fig.update_layout(title=c.title)
    return fig


def _choropleth(df: pd.DataFrame, c: ChartResult) -> go.Figure:
    fig = px.choropleth(
        df, locations=c.x, locationmode="USA-states", color=c.y,
        scope="usa", title=c.title, color_continuous_scale="Blues",
    )
    fig.update_coloraxes(colorbar_tickformat="~s")
    return fig


def _line_forecast(df: pd.DataFrame, c: ChartResult) -> go.Figure:
    # rendered as a plain line chart -- the SQL agent is responsible for
    # producing whatever forecast values are in the y column (see
    # sql_generation.py); this builder doesn't distinguish historical
    # from forecasted points, it just plots what it's given
    return _line(df, c)


_BUILDERS = {
    "bar": _bar,
    "line": _line,
    "pie": _pie,
    "donut": _donut,
    "scatter": _scatter,
    "box": _box,
    "heatmap": _heatmap,
    "sunburst": _sunburst,
    "sankey": _sankey,
    "choropleth": _choropleth,
    "line_forecast": _line_forecast,
}


def build_figure(chart: ChartResult) -> go.Figure:
    """Raises ChartBuildError on any failure -- callers should catch this
    and fall back to a plain table rather than crashing the page. Never
    silently returns a blank/broken figure.
    """
    if chart.unavailable or chart.chart_type is None:
        raise ChartBuildError("chart is marked unavailable, nothing to build")
    if chart.dataframe is None or chart.dataframe.empty:
        raise ChartBuildError("no data to plot")
    builder = _BUILDERS.get(chart.chart_type)
    if builder is None:
        raise ChartBuildError(f"no renderer for chart_type {chart.chart_type!r}")
    try:
        fig = builder(chart.dataframe, chart)
    except ChartBuildError:
        raise
    except Exception as e:
        raise ChartBuildError(f"{chart.chart_type} build failed: {e}") from e
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=360)
    return fig
