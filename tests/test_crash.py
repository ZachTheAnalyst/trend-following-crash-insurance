"""Unit tests for the crash-cycle finder, on hand-built index series."""

import pandas as pd

from src.crash import crash_cycles, cycle_months


def _series(values):
    return pd.Series(values, index=pd.bdate_range("2000-01-03", periods=len(values)), dtype=float)


def test_hand_check_one_cycle():
    """paper example: peak 110, trough 85 (-22.7%), recovery at 112."""
    s = _series([100, 110, 95, 85, 90, 105, 112, 120])
    c = crash_cycles(s)
    assert len(c) == 1
    assert c.loc[0, "peak"] == s.index[1]
    assert c.loc[0, "trough"] == s.index[3]
    assert c.loc[0, "recovery"] == s.index[6]
    assert abs(c.loc[0, "depth"] - (85 / 110 - 1)) < 1e-12


def test_drop_under_20_percent_is_not_a_cycle():
    s = _series([100, 90, 81, 95, 101]) # worst is -19%
    assert crash_cycles(s).empty


def test_second_drop_stays_in_cycle_and_open_cycle_has_no_recovery():
    """Falls 25%, bounces but not to the peak, falls deeper, never recovers."""
    s = _series([100, 75, 90, 60, 70])
    c = crash_cycles(s)
    assert len(c) == 1
    assert c.loc[0, "trough"] == s.index[3]
    assert pd.isna(c.loc[0, "recovery"]) #open
    assert abs(c.loc[0, "depth"] - (-0.40)) < 1e-12


def test_cycle_months_peak_through_recovery():
    cycle = {"peak": pd.Timestamp("2000-01-04"), "recovery": pd.Timestamp("2000-03-15")}
    months = cycle_months(cycle)
    assert list(months.astype(str)) == ["2000-01", "2000-02", "2000-03"]
