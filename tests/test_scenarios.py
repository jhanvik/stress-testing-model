import numpy as np
import pandas as pd

from stress_testing_model.scenarios import (
    HORIZON,
    Shock,
    baseline_drift,
    drivers_from_levels,
    future_index,
    historical_anchors,
    hump,
    make_paths,
    make_scenarios,
    ramp,
    range_check,
)
from stress_testing_model.stationarity import transform_panel


def test_hump_shape():
    h = hump(9, 7, 0.9)
    assert h[6] == 1.0 and h[0] == 1 / 7
    assert np.isclose(h[-1], 0.9)
    assert (np.diff(h[:7]) > 0).all()


def test_ramp_caps_at_one():
    r = ramp(9, 4)
    assert r[3] == 1.0 and r[-1] == 1.0 and r[0] == 0.25


def test_drivers_from_levels_matches_transform_panel(panel):
    hist = transform_panel(panel)
    tail = panel.iloc[-6:]
    got = drivers_from_levels(tail.iloc[0], tail.iloc[1:])
    for col in ["d_unrate", "gdp_growth", "d_fedfunds", "hpi_growth"]:
        np.testing.assert_allclose(got[col].to_numpy(), hist[col].iloc[-5:].to_numpy())


def test_zero_shock_follows_baseline_drift(panel):
    drift = baseline_drift(panel)
    paths = make_paths(panel, Shock(0, 0, 0, 0), drift)
    d = drivers_from_levels(panel.iloc[-1], paths)
    np.testing.assert_allclose(d["gdp_growth"], drift["gdp"])
    np.testing.assert_allclose(d["hpi_growth"], drift["hpi"])
    np.testing.assert_allclose(d["d_unrate"], 0.0, atol=1e-12)
    np.testing.assert_allclose(d["d_fedfunds"], 0.0, atol=1e-12)


def test_shock_moves_paths_in_the_stress_direction(panel):
    drift = baseline_drift(panel)
    base = make_paths(panel, Shock(0, 0, 0, 0), drift)
    shocked = make_paths(panel, Shock(3, 4, 20, 2), drift)
    assert (shocked["unrate"] >= base["unrate"]).all()
    assert (shocked["gdp"] <= base["gdp"]).all()
    assert (shocked["hpi"] <= base["hpi"]).all()
    assert (shocked["fedfunds"] <= base["fedfunds"]).all()
    assert shocked["unrate"].max() - base["unrate"].iloc[0] > 2.5


def test_policy_rate_never_breaches_floor(panel):
    paths = make_paths(panel, Shock(0, 0, 0, 50.0), baseline_drift(panel))
    assert paths["fedfunds"].min() >= 0.1 - 1e-12


def test_future_index_continues_the_panel(panel):
    idx = future_index(panel)
    assert len(idx) == HORIZON and idx[0] == panel.index[-1] + pd.DateOffset(months=3)
    assert idx.freqstr == "QS-JAN"


def test_scaled_shock_scales_magnitudes_only():
    s = Shock(4, 4, 20, 2).scaled(0.5)
    assert (s.unrate_rise, s.gdp_decline, s.hpi_decline, s.fedfunds_cut) == (2, 2, 10, 1)
    assert s.peak_q == 7


def test_anchors_and_scenario_ordering(panel):
    a = historical_anchors(panel)
    assert all(v >= 0 for v in a.values())
    sc = make_scenarios(panel)
    assert sc["baseline"].unrate_rise == 0
    assert np.isclose(sc["adverse"].unrate_rise, 0.5 * sc["severely_adverse"].unrate_rise)


def test_range_check_flags_extrapolation():
    hist = pd.DataFrame({"x": [-1.0, 0.0, 1.0]})
    ok = pd.DataFrame({"x": [0.5, -0.5]})
    bad = pd.DataFrame({"x": [0.5, 2.0]})
    assert range_check(ok, hist)["x"]
    assert not range_check(bad, hist)["x"]
