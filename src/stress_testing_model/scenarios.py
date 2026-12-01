"""Macro scenario paths.

The scenarios are *illustrative and self-built*. They are not the Federal Reserve's
published CCAR/DFAST scenarios. The severe scenario is anchored to the size of the
2007-2010 downturn measured from the same data; the adverse scenario is half of it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

HORIZON = 9  # quarters
FF_FLOOR = 0.1  # lower bound for the policy rate path (assumption)
LEVEL_COLS = ["unrate", "gdp", "fedfunds", "hpi"]


@dataclass(frozen=True)
class Shock:
    """Peak macro deviation from the baseline path."""

    unrate_rise: float  # percentage points
    gdp_decline: float  # % below the baseline GDP level at the trough
    hpi_decline: float  # % below the baseline house-price level at the trough
    fedfunds_cut: float  # percentage points of easing
    peak_q: int = 7  # quarter of the unemployment peak / GDP trough
    hpi_q: int = 8  # quarter in which house prices reach their trough

    def scaled(self, s: float) -> Shock:
        return replace(
            self,
            unrate_rise=self.unrate_rise * s,
            gdp_decline=self.gdp_decline * s,
            hpi_decline=self.hpi_decline * s,
            fedfunds_cut=self.fedfunds_cut * s,
        )


def hump(horizon: int, peak_q: int, end_frac: float) -> np.ndarray:
    """0 -> 1 linearly by ``peak_q``, then back to ``end_frac`` by the horizon."""
    i = np.arange(1, horizon + 1)
    up = i / peak_q
    down = 1 - (1 - end_frac) * (i - peak_q) / max(horizon - peak_q, 1)
    return np.where(i <= peak_q, up, down)


def ramp(horizon: int, q: int) -> np.ndarray:
    return np.minimum(np.arange(1, horizon + 1) / q, 1.0)


def baseline_drift(panel: pd.DataFrame, since: str = "2010-01-01") -> dict[str, float]:
    """Average quarterly log growth (%) of GDP and house prices since ``since``."""
    p = panel.loc[since:]
    return {
        "gdp": float(100 * np.log(p["gdp"]).diff().mean()),
        "hpi": float(100 * np.log(p["hpi"]).diff().mean()),
    }


def future_index(panel: pd.DataFrame, horizon: int = HORIZON) -> pd.DatetimeIndex:
    return pd.date_range(panel.index[-1] + pd.DateOffset(months=3), periods=horizon, freq="QS")


def make_paths(panel: pd.DataFrame, shock: Shock, drift: dict[str, float], horizon: int = HORIZON) -> pd.DataFrame:
    """Level paths for the four macro drivers over the projection horizon."""
    last = panel.iloc[-1]
    i = np.arange(1, horizon + 1)
    gdp_base = last["gdp"] * np.exp(drift["gdp"] * i / 100)
    hpi_base = last["hpi"] * np.exp(drift["hpi"] * i / 100)
    floor = min(FF_FLOOR, float(last["fedfunds"]))
    return pd.DataFrame(
        {
            "unrate": last["unrate"] + shock.unrate_rise * hump(horizon, shock.peak_q, 0.9),
            "gdp": gdp_base * (1 - shock.gdp_decline / 100 * hump(horizon, shock.peak_q, 0.8)),
            "fedfunds": np.maximum(last["fedfunds"] - shock.fedfunds_cut * ramp(horizon, 4), floor),
            "hpi": hpi_base * (1 - shock.hpi_decline / 100 * ramp(horizon, shock.hpi_q)),
        },
        index=future_index(panel, horizon),
    )


def drivers_from_levels(last_levels: pd.Series, future_levels: pd.DataFrame) -> pd.DataFrame:
    """Same transformations as ``stationarity.transform_panel``, for projected levels."""
    lv = pd.concat([last_levels[LEVEL_COLS].to_frame().T, future_levels[LEVEL_COLS]])
    lv = lv.astype(float)
    out = pd.DataFrame(
        {
            "d_unrate": lv["unrate"].diff(),
            "gdp_growth": 100 * np.log(lv["gdp"]).diff(),
            "d_fedfunds": lv["fedfunds"].diff(),
            "hpi_growth": 100 * np.log(lv["hpi"]).diff(),
        }
    )
    return out.iloc[1:].set_axis(future_levels.index)


def historical_anchors(panel: pd.DataFrame) -> dict[str, float]:
    """Size of the 2007-2010 downturn, measured from the data (window 2006-2012)."""
    w = panel.loc["2006-01-01":"2012-12-31"]
    u_peak = w["unrate"].idxmax()
    unrate_rise = float(w["unrate"].max() - w["unrate"].loc[:u_peak].min())
    g_trough = w["gdp"].loc["2007-01-01":"2010-12-31"].idxmin()
    gdp_decline = float(100 * (1 - w["gdp"].loc[g_trough] / w["gdp"].loc[:g_trough].max()))
    h_trough = w["hpi"].idxmin()
    hpi_decline = float(100 * (1 - w["hpi"].loc[h_trough] / w["hpi"].loc[:h_trough].max()))
    ff_cut = float(w["fedfunds"].loc[:"2007-12-31"].max() - w["fedfunds"].min())
    return {
        "unrate_rise": unrate_rise,
        "gdp_decline": gdp_decline,
        "hpi_decline": hpi_decline,
        "fedfunds_cut": ff_cut,
    }


def make_scenarios(panel: pd.DataFrame) -> dict[str, Shock]:
    severe = Shock(**historical_anchors(panel))
    return {
        "baseline": Shock(0.0, 0.0, 0.0, 0.0),
        "adverse": severe.scaled(0.5),
        "severely_adverse": severe,
    }


def range_check(drivers: pd.DataFrame, history: pd.DataFrame, exclude=None) -> pd.Series:
    """True where every projected value lies inside the estimation range of that driver."""
    from stress_testing_model.model import in_window

    hist = history.loc[~in_window(history.index, exclude)]
    return pd.Series(
        {
            c: bool(drivers[c].min() >= hist[c].min() - 1e-9 and drivers[c].max() <= hist[c].max() + 1e-9)
            for c in drivers.columns
        }
    )
