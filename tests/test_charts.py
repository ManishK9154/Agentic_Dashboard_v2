"""
Tests the chart-spec-to-Plotly-figure builder's data transformation logic
(pivoting for heatmap, source/target indexing for sankey, error handling)
using real pandas but a stubbed plotly (kept lightweight so this doesn't
require plotly installed to verify the logic is correct).

Run:
    python -m tests.test_charts
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.orchestrator.models import ChartResult
from src.ui.charts import ChartBuildError, build_figure


def test_bar_chart_builds_with_correct_args():
    df = pd.DataFrame({"cat": ["a", "b", "c"], "val": [1.0, 2.0, 3.0]})
    c = ChartResult(visual_id="row2_1", label="x", chart_type="bar", x="cat", y="val",
                     title="Bar Test", dataframe=df)
    fig = build_figure(c)
    assert fig.call_name == "bar"
    assert fig.call_kwargs["x"] == "cat" and fig.call_kwargs["y"] == "val"
    print("PASS: bar chart builds with correct args")


def test_heatmap_pivots_correctly():
    df = pd.DataFrame({
        "month": [1, 1, 2, 2], "store_type": ["A", "B", "A", "B"], "revenue": [10.0, 20.0, 30.0, 40.0],
    })
    c = ChartResult(visual_id="row3_1", label="x", chart_type="heatmap", x="month", y="store_type",
                     color_by="revenue", title="Heatmap Test", dataframe=df)
    fig = build_figure(c)
    z = fig.data.kwargs["z"]
    assert z.shape == (2, 2)
    print("PASS: heatmap pivots correctly")


def test_heatmap_without_color_by_raises():
    df = pd.DataFrame({"month": [1, 2], "store_type": ["A", "B"]})
    c = ChartResult(visual_id="x", label="x", chart_type="heatmap", x="month", y="store_type",
                     color_by=None, title="x", dataframe=df)
    try:
        build_figure(c)
        raise AssertionError("should have raised ChartBuildError")
    except ChartBuildError:
        pass
    print("PASS: heatmap without color_by raises ChartBuildError")


def test_sankey_builds_node_index():
    df = pd.DataFrame({"src": ["a", "a", "b"], "tgt": ["x", "y", "x"], "val": [1.0, 2.0, 3.0]})
    c = ChartResult(visual_id="x", label="x", chart_type="sankey", x="src", y="val", color_by="tgt",
                     title="Sankey Test", dataframe=df)
    fig = build_figure(c)
    assert set(fig.data.kwargs["node"]["label"]) == {"a", "b", "x", "y"}
    print("PASS: sankey builds correct node index")


def test_unavailable_chart_raises():
    c = ChartResult(visual_id="x", label="x", chart_type=None, unavailable=True)
    try:
        build_figure(c)
        raise AssertionError("should have raised ChartBuildError")
    except ChartBuildError:
        pass
    print("PASS: unavailable chart raises ChartBuildError")


def test_empty_dataframe_raises():
    c = ChartResult(visual_id="x", label="x", chart_type="bar", x="a", y="b", dataframe=pd.DataFrame())
    try:
        build_figure(c)
        raise AssertionError("should have raised ChartBuildError")
    except ChartBuildError:
        pass
    print("PASS: empty dataframe raises ChartBuildError")


def test_unknown_chart_type_raises_cleanly():
    df = pd.DataFrame({"a": [1], "b": [2]})
    c = ChartResult(visual_id="x", label="x", chart_type="pyramid_3d", x="a", y="b", dataframe=df)
    try:
        build_figure(c)
        raise AssertionError("should have raised ChartBuildError")
    except ChartBuildError:
        pass
    print("PASS: unknown chart_type raises a clean ChartBuildError, not a KeyError")


def test_single_row_heatmap_does_not_crash():
    df = pd.DataFrame({"month": [1], "store_type": ["A"], "revenue": [10.0]})
    c = ChartResult(visual_id="x", label="x", chart_type="heatmap", x="month", y="store_type",
                     color_by="revenue", title="x", dataframe=df)
    build_figure(c)  # should not raise
    print("PASS: single-row heatmap (degenerate shape) builds without crashing")


def main():
    test_bar_chart_builds_with_correct_args()
    test_heatmap_pivots_correctly()
    test_heatmap_without_color_by_raises()
    test_sankey_builds_node_index()
    test_unavailable_chart_raises()
    test_empty_dataframe_raises()
    test_unknown_chart_type_raises_cleanly()
    test_single_row_heatmap_does_not_crash()
    print("\nALL PHASE 5 CHART BUILDER TESTS PASSED")


if __name__ == "__main__":
    main()
