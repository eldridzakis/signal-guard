"""Tests for signalguard/automl_utils.py (regression bin edges from Lift column names)."""

import pandas as pd
import pytest

from signalguard.automl_utils import get_regression_bins


@pytest.mark.parametrize("columns, edges", [
    (["x", "Lift_10", "Lift_20", "Lift_30"], [10, 20, 30]),  # the last edge must not be repeated
    (["Lift_10"], [10]),
    (["Lift_10_20"], [10, 20]),  # two numbers in one name: first from the loop, trailing one added
    (["x", "y"], []),
])
def test_regression_bins_have_no_repeated_edge(columns, edges):
    df = pd.DataFrame(columns=columns)
    assert get_regression_bins(df) == edges
    assert all(a < b for a, b in zip(edges, edges[1:]))
