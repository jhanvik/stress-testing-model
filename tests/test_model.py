import numpy as np
import pandas as pd
from stress_testing_model.model import (
    AR_ONLY,
    DRIVERS,
    TARGET,
    Spec,
    best_spec,
    diagnostics,
    evaluate,
    expanding_forecast,
    fit_hac,
    make_design,
    select_spec,
)


def _frame(n=160, seed=0, beta=0.5):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1991-04-01", periods=n, freq="QS")
    df = pd.DataFrame(rng.normal(size=(n, len(DRIVERS))), index=idx, columns=list(DRIVERS))
    df[TARGET] = beta * df["d_unrate"] + 0.3 * rng.normal(size=n)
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
