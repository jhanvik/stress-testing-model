import numpy as np
import pandas as pd

from stress_testing_model.model import (
    ALL_DRIVERS,
    TARGET,
    Spec,
    build_frame,
    fit_hac,
    make_design,
)
from stress_testing_model.projection import replicate_episode, simulate


def _setup(panel, spec):
    frame = build_frame(panel)
    y, X = make_design(frame, spec)
    res = fit_hac(y, X)
    drivers = frame[list(ALL_DRIVERS)].iloc[-6:].copy()
    hist = frame.iloc[:-6]
    last_level = float(frame["delinq_lag"].iloc[-6])
    return frame, res, hist, last_level, drivers


def test_point_path_matches_manual_recursion(panel):
    spec = Spec((0,), (1,), drivers=("d_unrate", "gdp_growth"), level=True)
    frame, res, hist, level0, drivers = _setup(panel, spec)
    levels, d = simulate(res, spec, hist, level0, drivers, point=True)
    b = res.params
    prev_d, prev_l = float(hist[TARGET].iloc[-1]), level0
    for t in range(len(drivers)):
        row = drivers.iloc[t]
        mu = (
            b["const"]
            + b["d_unrate_L0"] * row["d_unrate"]
            + b["gdp_growth_L0"] * row["gdp_growth"]
            + b["d_delinq_L1"] * prev_d
            + b["delinq_lag"] * prev_l
        )
        mu = max(mu, -prev_l)
        assert np.isclose(d[0, t], mu)
        prev_d, prev_l = mu, prev_l + mu
        assert np.isclose(levels[0, t], prev_l)


def test_simulation_is_reproducible_and_shaped(panel):
    spec = Spec((0,), (1,), drivers=("d_unrate",))
    _, res, hist, level0, drivers = _setup(panel, spec)
    a, _ = simulate(res, spec, hist, level0, drivers, n_sims=300, seed=7)
    b, _ = simulate(res, spec, hist, level0, drivers, n_sims=300, seed=7)
    c, _ = simulate(res, spec, hist, level0, drivers, n_sims=300, seed=8)
    assert a.shape == (300, 6)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_level_never_falls_below_floor(panel):
    spec = Spec((0,), (1,), drivers=("d_unrate",))
    _, res, hist, level0, drivers = _setup(panel, spec)
    levels, _ = simulate(res, spec, hist, 0.05, drivers, n_sims=500, seed=1)
    assert levels.min() >= 0.0


def test_higher_unemployment_raises_projected_delinquency(panel):
    spec = Spec((0,), (1,), drivers=("d_unrate", "gdp_growth"))
    _, res, hist, level0, drivers = _setup(panel, spec)
    calm = drivers.copy()
    calm["d_unrate"] = 0.0
    stressed = drivers.copy()
    stressed["d_unrate"] = 0.8
    lo, _ = simulate(res, spec, hist, level0, calm, point=True)
    hi, _ = simulate(res, spec, hist, level0, stressed, point=True)
    assert res.params["d_unrate_L0"] > 0
    assert (hi[0] > lo[0]).all()


def test_replication_returns_aligned_actual_and_projection(panel):
    spec = Spec((0,), (1,), drivers=("d_unrate", "gdp_growth"), level=True)
    frame = build_frame(panel)
    start, end = str(frame.index[80].date()), str(frame.index[90].date())
    oos = replicate_episode(frame, spec, start, end)
    ins = replicate_episode(frame, spec, start, end, in_sample=True)
    assert list(oos.columns) == ["actual", "projected"] and len(oos) == 11
    assert np.isfinite(oos.to_numpy()).all()
    assert not np.allclose(oos["projected"], ins["projected"])
    pd.testing.assert_series_equal(oos["actual"], ins["actual"])
