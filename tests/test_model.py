import numpy as np
import pandas as pd

from stress_testing_model.model import (
    AR_ONLY,
    COVID_WINDOW,
    DRIVERS,
    GRID,
    TARGET,
    Spec,
    best_spec,
    compare_forecasts,
    diagnostics,
    diebold_mariano,
    evaluate,
    expanding_forecast,
    fit_hac,
    in_window,
    make_design,
    select_spec,
)


def _frame(n=160, seed=0, beta=0.5):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1991-04-01", periods=n, freq="QS")
    df = pd.DataFrame(rng.normal(size=(n, len(DRIVERS))), index=idx, columns=list(DRIVERS))
    df[TARGET] = beta * df["d_unrate"] + 0.3 * rng.normal(size=n)
    df["delinq_lag"] = 4.0 + df[TARGET].cumsum().shift(1).fillna(0.0)
    return df


def test_design_uses_only_past_and_present_values():
    df = _frame()
    spec = Spec(driver_lags=(0, 1), ar_lags=(1,))
    y, X = make_design(df, spec)
    t = y.index[10]
    prev = df.index[df.index.get_loc(t) - 1]
    assert X.loc[t, "d_unrate_L1"] == df.loc[prev, "d_unrate"]
    assert X.loc[t, "d_delinq_L1"] == df.loc[prev, TARGET]
    assert X.loc[t, "d_unrate_L0"] == df.loc[t, "d_unrate"]
    assert not X.isna().any().any()


def test_all_specs_share_the_same_sample():
    df = _frame()
    idx0 = make_design(df, Spec((0,), ()))[0].index
    idx2 = make_design(df, Spec((0, 1, 2), (1, 2)))[0].index
    assert idx0.equals(idx2)


def test_hac_regression_recovers_known_coefficient():
    df = _frame(n=400)
    y, X = make_design(df, Spec((0,), ()))
    res = fit_hac(y, X)
    assert abs(res.params["d_unrate_L0"] - 0.5) < 0.05
    assert res.pvalues["d_unrate_L0"] < 0.001


def test_selection_prefers_a_small_model_when_truth_is_simple():
    df = _frame(n=300)
    table = select_spec(df, train_end="2050-01-01")
    assert list(table.columns)[:3] == ["spec", "k", "n"]
    assert best_spec(table).driver_lags == (0,)
    assert table["bic"].is_monotonic_increasing


def test_forecast_for_a_date_ignores_the_future():
    df = _frame(n=120)
    spec = Spec((0,), (1,))
    cutoff = df.index[100]
    altered = df.copy()
    altered.loc[altered.index > cutoff, TARGET] += 50.0  # corrupt the future
    a = expanding_forecast(df, spec, first_test=str(df.index[90].date()))
    b = expanding_forecast(altered, spec, first_test=str(df.index[90].date()))
    keep = a.index <= cutoff
    pd.testing.assert_series_equal(a.loc[keep, "model"], b.loc[keep, "model"])
    pd.testing.assert_series_equal(a.loc[keep, "ar1"], b.loc[keep, "ar1"])


def test_model_beats_benchmarks_when_drivers_matter():
    df = _frame(n=200, beta=1.0)
    fc = expanding_forecast(df, Spec((0,), ()), first_test=str(df.index[120].date()))
    table = evaluate(fc)
    assert table.loc["model", "rmse"] < table.loc["zero", "rmse"]
    assert table.loc["model", "rmse"] < table.loc["ar1", "rmse"]
    assert table.loc["zero", "rmse_vs_zero"] == 1.0


def test_diagnostics_keys_and_ar_only_spec():
    df = _frame()
    y, X = make_design(df, Spec((0,), ()))
    out = diagnostics(y, X)
    assert {"durbin_watson", "breusch_godfrey_p(4)", "breusch_pagan_p", "jarque_bera_p"} <= set(out)
    assert list(make_design(df, AR_ONLY)[1].columns) == ["d_delinq_L1"]


def test_grid_labels_are_unique():
    labels = [s.label() for s in GRID]
    assert len(labels) == len(set(labels)) == 48


def test_seasonal_and_level_regressors_present():
    df = _frame()
    y, X = make_design(df, Spec((0,), (1,), seasonal=True, level=True))
    assert {"q2", "q3", "q4", "delinq_lag"} <= set(X.columns)
    assert set(np.unique(X["q2"])) <= {0.0, 1.0}


def test_excluded_window_not_used_for_estimation_but_still_scored():
    df = _frame(n=120)
    spec = Spec((0,), (1,))
    window = (str(df.index[100].date()), str(df.index[105].date()))
    first = str(df.index[95].date())
    a = expanding_forecast(df, spec, first)
    b = expanding_forecast(df, spec, first, exclude=window)
    assert list(a.index) == list(b.index)  # same test dates scored
    assert in_window(b.index, window).sum() == 6
    # predictions after the window differ because the window is dropped from training
    assert not np.allclose(a["model"].iloc[-3:], b["model"].iloc[-3:])
    # predictions before the window are unaffected
    pd.testing.assert_series_equal(a["model"].iloc[:5], b["model"].iloc[:5])


def test_diebold_mariano_detects_a_worse_forecast():
    rng = np.random.default_rng(1)
    good = rng.normal(0, 0.1, 80)
    bad = rng.normal(0, 0.5, 80)
    stat, p = diebold_mariano(good, bad)
    assert stat < 0 and p < 0.01
    stat2, p2 = diebold_mariano(bad, good)
    assert stat2 > 0 and p2 < 0.01


def test_diebold_mariano_degenerate_cases_return_nan():
    e = np.ones(10)
    assert np.isnan(diebold_mariano(e, e)[0])
    assert np.isnan(diebold_mariano(np.ones(2), np.zeros(2))[0])


def test_compare_forecasts_columns_and_windows():
    df = _frame(n=160)
    fc = expanding_forecast(df, Spec((0,), (1,)), first_test=str(df.index[100].date()))
    out = compare_forecasts(fc, window=(str(df.index[120].date()), str(df.index[125].date())))
    assert set(out["bench"]) == {"ar1", "zero"} and len(out) == 4
    assert out["n"].min() == len(fc) - 6
    assert COVID_WINDOW[0] < COVID_WINDOW[1]
