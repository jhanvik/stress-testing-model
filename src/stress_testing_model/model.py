"""Distributed-lag regression of the change in card delinquency on macro drivers.

Design rules (each one guards against a leakage / look-ahead failure):

* every regressor at row t uses information dated <= t;
* the specification is chosen by BIC on a training window only;
* backtest forecasts for date t are fitted on data strictly before t;
* all candidate specifications are compared on one common sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from stress_testing_model.stationarity import transform_panel

TARGET = "d_delinq"
ALL_DRIVERS = ("d_unrate", "gdp_growth", "d_fedfunds", "hpi_growth")
DRIVER_SETS = {
    "all4": ALL_DRIVERS,
    "no_hpi": ("d_unrate", "gdp_growth", "d_fedfunds"),
    "core2": ("d_unrate", "gdp_growth"),
}
DRIVERS = ALL_DRIVERS  # backwards-compatible alias
BURN = 2  # rows dropped from every design so all specs share one sample
COVID_WINDOW = ("2020-01-01", "2021-10-01")  # pandemic-support period (quarter starts)


def build_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Modelling frame: stationary transforms plus the lagged delinquency *level*."""
    frame = transform_panel(panel)
    frame["delinq_lag"] = panel["delinq"].shift(1).reindex(frame.index)
    return frame


@dataclass(frozen=True)
class Spec:
    driver_lags: tuple[int, ...]
    ar_lags: tuple[int, ...]
    drivers: tuple[str, ...] = ALL_DRIVERS
    seasonal: bool = False
    level: bool = False  # error-correction term: lagged delinquency *level*

    def label(self) -> str:
        names = {v: k for k, v in DRIVER_SETS.items()}
        dset = names.get(self.drivers, "none" if not self.drivers else "custom")
        seas = " | seasonal" if self.seasonal else ""
        ecm = " | level" if self.level else ""
        return f"{dset} L{list(self.driver_lags)} | AR {list(self.ar_lags)}{seas}{ecm}"


GRID = [
    Spec(dl, al, drivers=ds, seasonal=seas, level=lev)
    for ds in DRIVER_SETS.values()
    for dl in [(0,), (0, 1)]
    for al in [(1,), (1, 2)]
    for seas in [False, True]
    for lev in [False, True]
]
AR_ONLY = Spec(driver_lags=(), ar_lags=(1,), drivers=())  # benchmark, not a candidate


def regressors(df: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Lagged regressors for every row (NaN where a lag is unavailable)."""
    cols: dict[str, pd.Series | np.ndarray] = {}
    for d in spec.drivers:
        for lag in spec.driver_lags:
            cols[f"{d}_L{lag}"] = df[d].shift(lag)
    for lag in spec.ar_lags:
        cols[f"{TARGET}_L{lag}"] = df[TARGET].shift(lag)
    if spec.level:
        cols["delinq_lag"] = df["delinq_lag"]
    if spec.seasonal:
        quarter = df.index.quarter
        for k in (2, 3, 4):
            cols[f"q{k}"] = (quarter == k).astype(float)
    return pd.DataFrame(cols, index=df.index)


def in_window(index: pd.Index, window: tuple[str, str] | None) -> np.ndarray:
    if window is None:
        return np.zeros(len(index), dtype=bool)
    return np.asarray((index >= pd.Timestamp(window[0])) & (index <= pd.Timestamp(window[1])))


def make_design(df: pd.DataFrame, spec: Spec, exclude: tuple[str, str] | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """Target and regressors on the common sample; optionally drop a window from estimation."""
    assert max((*spec.driver_lags, *spec.ar_lags), default=0) <= BURN
    data = pd.concat([df[TARGET], regressors(df, spec)], axis=1).dropna()
    data = data.loc[data.index >= df.index[BURN]]
    data = data.loc[~in_window(data.index, exclude)]
    return data[TARGET], data.drop(columns=TARGET)


def select_spec(df: pd.DataFrame, train_end: str, exclude: tuple[str, str] | None = None) -> pd.DataFrame:
    """BIC for every candidate, using the training window only (no look-ahead)."""
    train = df.loc[:train_end]
    rows = []
    for spec in GRID:
        y, X = make_design(train, spec, exclude)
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


def spec_from_label(label: str) -> Spec:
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


def _predict_one(y: pd.Series, X: pd.DataFrame, t: pd.Timestamp, exclude: tuple[str, str] | None) -> float:
    train = (y.index < t) & ~in_window(y.index, exclude)
    res = sm.OLS(y[train], sm.add_constant(X[train], has_constant="add")).fit()
    x = np.r_[1.0, X.loc[t].to_numpy()]
    return float(x @ res.params.to_numpy())


def expanding_forecast(
    df: pd.DataFrame,
    spec: Spec,
    first_test: str,
    exclude: tuple[str, str] | None = None,
) -> pd.DataFrame:
    """One-step expanding-window predictions, refit on data strictly before each date.

    These are *conditional* forecasts: same-quarter macro drivers are treated as
    known, which is how a scenario model is used. Benchmarks: AR(1) on the change,
    and a zero-change (random walk in the level) forecast. ``exclude`` removes a
    window from *estimation only*; every test date is still scored.
    """
    y, X = make_design(df, spec)
    y_ar, X_ar = make_design(df, AR_ONLY)
    rows = []
    for t in y.index[y.index >= pd.Timestamp(first_test)]:
        rows.append(
            {
                "quarter": t,
                "actual": float(y.loc[t]),
                "model": _predict_one(y, X, t, exclude),
                "ar1": _predict_one(y_ar, X_ar, t, exclude),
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


def diebold_mariano(e1: np.ndarray, e2: np.ndarray) -> tuple[float, float]:
    """One-step Diebold-Mariano test on squared errors with the Harvey-Leybourne-Newbold
    small-sample correction. H0: equal accuracy. Negative statistic: model 1 is better.
    Returns (statistic, two-sided p-value); NaN if the loss differential has no variance.
    """
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n = len(d)
    var = d.var(ddof=1)
    if n < 3 or var == 0:
        return float("nan"), float("nan")
    stat = d.mean() / np.sqrt(var / n) * np.sqrt((n - 1) / n)
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def compare_forecasts(fc: pd.DataFrame, window: tuple[str, str] | None = COVID_WINDOW):
    """Accuracy of model vs benchmarks, full test sample and excluding ``window``."""
    keep = ~in_window(fc.index, window)
    rows = []
    for label, frame in [("all quarters", fc), (f"excl. {window[0][:4]}-{window[1][:4]}", fc[keep])]:
        ev = evaluate(frame)
        for bench in ["ar1", "zero"]:
            stat, p = diebold_mariano(
                (frame["actual"] - frame["model"]).to_numpy(),
                (frame["actual"] - frame[bench]).to_numpy(),
            )
            rows.append(
                {
                    "sample": label,
                    "n": len(frame),
                    "model_rmse": ev.loc["model", "rmse"],
                    "bench": bench,
                    "bench_rmse": ev.loc[bench, "rmse"],
                    "dm_stat": stat,
                    "dm_p": p,
                }
            )
    return pd.DataFrame(rows)
