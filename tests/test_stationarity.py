import numpy as np
import pandas as pd

from stress_testing_model.stationarity import stationarity_table, transform_panel


def _idx(n):
    return pd.date_range("1991-01-01", periods=n, freq="QS")


def test_random_walk_is_non_stationary_and_noise_is_stationary():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=400)
    df = pd.DataFrame({"walk": noise.cumsum(), "noise": rng.normal(size=400)}, index=_idx(400))
    table = stationarity_table(df)
    assert table.loc["walk", "verdict"] == "non-stationary"
    assert table.loc["noise", "verdict"] == "stationary"
    assert table.loc["walk", "adf_p"] > 0.05 > table.loc["noise", "adf_p"]


def test_table_has_expected_columns():
    df = pd.DataFrame({"x": np.random.default_rng(1).normal(size=100)}, index=_idx(100))
    cols = {"n_obs", "adf_stat", "adf_p", "adf_lags", "kpss_stat", "kpss_p", "verdict"}
    assert cols <= set(stationarity_table(df).columns)


def _panel(n=6):
    return pd.DataFrame(
        {
            "delinq": [1.0, 2.0, 4.0, 3.0, 3.5, 5.0][:n],
            "chargeoff": [0.5, 0.6, 0.9, 0.8, 0.7, 1.0][:n],
            "unrate": [5.0, 5.5, 6.0, 6.0, 5.5, 5.0][:n],
            "gdp": [100.0, 101.0, 102.01, 101.0, 103.0, 104.0][:n],
            "fedfunds": [2.0, 2.0, 1.5, 1.0, 1.0, 1.25][:n],
            "hpi": [100.0, 110.0, 121.0, 121.0, 100.0, 105.0][:n],
        },
        index=_idx(n),
    )


def test_transform_values_and_first_row_dropped():
    out = transform_panel(_panel())
    assert len(out) == 5
    assert out.index[0] == pd.Timestamp("1991-04-01")
    assert out.loc["1991-04-01", "d_delinq"] == 1.0
    assert np.isclose(out.loc["1991-04-01", "gdp_growth"], 100 * np.log(1.01))
    assert np.isclose(out.loc["1991-07-01", "hpi_growth"], 100 * np.log(1.1))
    assert not out.isna().any().any()
    assert list(out.columns) == [
        "d_delinq",
        "d_chargeoff",
        "d_unrate",
        "d_fedfunds",
        "gdp_growth",
        "hpi_growth",
    ]
