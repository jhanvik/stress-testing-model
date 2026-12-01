"""Stationarity tests (ADF + KPSS) and the transformations they motivate."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

ALPHA = 0.05


def stationarity_table(df: pd.DataFrame, alpha: float = ALPHA) -> pd.DataFrame:
    """ADF (H0: unit root) and KPSS (H0: stationary) for every column.

    Reading both together is more reliable than ADF alone: ADF has low power
    against persistent-but-stationary series and around structural breaks.
    """
    rows = []
    for col in df.columns:
        x = df[col].dropna()
        adf = adfuller(x, autolag="AIC", regression="c", result_object=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # KPSS p-value is table-bounded
            kp = kpss(x, regression="c", nlags="auto")
        adf_p, kpss_p = float(adf[1]), float(kp[1])
        if adf_p < alpha and kpss_p >= alpha:
            verdict = "stationary"
        elif adf_p >= alpha and kpss_p < alpha:
            verdict = "non-stationary"
        else:
            verdict = "ambiguous"
        rows.append(
            {
                "series": col,
                "n_obs": int(adf[3]),
                "adf_stat": float(adf[0]),
                "adf_p": adf_p,
                "adf_lags": int(adf[2]),
                "kpss_stat": float(kp[0]),
                "kpss_p": kpss_p,
                "verdict": verdict,
            }
        )
    return pd.DataFrame(rows).set_index("series")


def transform_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Rates -> first differences (percentage points); levels -> quarterly log growth (%).

    GDP and house prices are levels with trends, so they become 100 * dlog.
    GDPC1 is a seasonally adjusted annual rate, so this is the quarterly log
    change of that level (not annualised again).
    """
    out = pd.DataFrame(index=panel.index)
    out["d_delinq"] = panel["delinq"].diff()
    out["d_chargeoff"] = panel["chargeoff"].diff()
    out["d_unrate"] = panel["unrate"].diff()
    out["d_fedfunds"] = panel["fedfunds"].diff()
    out["gdp_growth"] = 100 * np.log(panel["gdp"]).diff()
    out["hpi_growth"] = 100 * np.log(panel["hpi"]).diff()
    return out.dropna()
