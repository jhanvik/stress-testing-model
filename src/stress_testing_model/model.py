"""Distributed-lag regression of the change in card delinquency on macro drivers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan
from statsmodels.stats.stattools import durbin_watson, jarque_bera

TARGET = "d_delinq"
DRIVERS = ("d_unrate", "gdp_growth", "d_fedfunds", "hpi_growth")
BURN = 2  # rows dropped from every design so all specs share one sample


@dataclass(frozen=True)
class Spec:
    driver_lags: tuple[int, ...]
    ar_lags: tuple[int, ...]
    drivers: tuple[str, ...] = DRIVERS

    def label(self) -> str:
        return f"drivers L{list(self.driver_lags)} | AR {list(self.ar_lags)}"


GRID = [Spec(dl, al) for dl in [(0,), (0, 1), (0, 1, 2)] for al in [(), (1,), (1, 2)]]
AR_ONLY = Spec(driver_lags=(), ar_lags=(1,), drivers=())


def make_design(df: pd.DataFrame, spec: Spec) -> tuple[pd.Series, pd.DataFrame]:
    """Target and lagged regressors. Every regressor at row t uses data <= t."""
    assert max((*spec.driver_lags, *spec.ar_lags), default=0) <= BURN
    cols = {}
    for d in spec.drivers:
        for lag in spec.driver_lags:
            cols[f"{d}_L{lag}"] = df[d].shift(lag)
    for lag in spec.ar_lags:
        cols[f"{TARGET}_L{lag}"] = df[TARGET].shift(lag)
    X = pd.DataFrame(cols, index=df.index)
    data = pd.concat([df[TARGET], X], axis=1).dropna()
    data = data.loc[data.index >= df.index[BURN]]
    return data[TARGET], data.drop(columns=TARGET)


def select_spec(df: pd.DataFrame, train_end: str) -> pd.DataFrame:
    """BIC for every spec, using the training window only (no look-ahead)."""
    train = df.loc[:train_end]
    rows = []
    for spec in GRID:
        y, X = make_design(train, spec)
        res = sm.OLS(y, sm.add_constant(X)).fit()
        rows.append(
            {
                "spec": spec.label(),
                "k": X.shape[1],
                "n": int(res.nobs),
                "bic": res.bic,
                "aic": res.aic,
                "adj_r2": res.rsquared_adj,
            }
        )
    return pd.DataFrame(rows).sort_values("bic").reset_index(drop=True)


def best_spec(table: pd.DataFrame) -> Spec:
    label = table.iloc[0]["spec"]
    return next(s for s in GRID if s.label() == label)


def fit_hac(y: pd.Series, X: pd.DataFrame, maxlags: int = 4):
    """OLS with Newey-West (HAC) standard errors."""
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})


def diagnostics(y: pd.Series, X: pd.DataFrame) -> dict[str, float]:
    res = sm.OLS(y, sm.add_constant(X)).fit()
    return {
        "n": int(res.nobs),
        "adj_r2": float(res.rsquared_adj),
        "durbin_watson": float(durbin_watson(res.resid)),
        "breusch_godfrey_p(4)": float(acorr_breusch_godfrey(res, nlags=4, result_object=False)[1]),
        "breusch_pagan_p": float(het_breuschpagan(res.resid, res.model.exog)[1]),
        "jarque_bera_p": float(jarque_bera(res.resid)[1]),
    }


def _predict_one(y: pd.Series, X: pd.DataFrame, t: pd.Timestamp) -> float:
    train = y.index < t
    res = sm.OLS(y[train], sm.add_constant(X[train])).fit()
    x = np.r_[1.0, X.loc[t].to_numpy()]
    return float(x @ res.params.to_numpy())


def expanding_forecast(df: pd.DataFrame, spec: Spec, first_test: str) -> pd.DataFrame:
    """One-step expanding-window predictions, refit on data strictly before each date.

    These are *conditional* forecasts: same-quarter macro drivers are treated as
    known, which is how a scenario model is used. Benchmarks: AR(1) on the change,
    and a zero-change (random walk in the level) forecast.
    """
    y, X = make_design(df, spec)
    y_ar, X_ar = make_design(df, AR_ONLY)
    rows = []
    for t in y.index[y.index >= pd.Timestamp(first_test)]:
        rows.append(
            {
                "quarter": t,
                "actual": float(y.loc[t]),
                "model": _predict_one(y, X, t),
                "ar1": _predict_one(y_ar, X_ar, t),
                "zero": 0.0,
            }
        )
    return pd.DataFrame(rows).set_index("quarter")


def evaluate(fc: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for name in ["model", "ar1", "zero"]:
        err = fc["actual"] - fc[name]
        out[name] = {"rmse": float(np.sqrt((err**2).mean())), "mae": float(err.abs().mean())}
    table = pd.DataFrame(out).T
    table["rmse_vs_zero"] = table["rmse"] / table.loc["zero", "rmse"]
    table["n"] = len(fc)
    return table
