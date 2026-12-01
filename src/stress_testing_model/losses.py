"""Translate delinquency into expected loss: EL = PD x LGD x EAD (all assumptions explicit).

The charge-off rate is the observed, net-of-recovery loss rate, so PD x LGD equals it by
construction. The LGD assumption therefore only splits that loss rate into a PD and an
LGD, and matters for the total only through the *stress add-on* applied to LGD (lower
recoveries in a downturn).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stress_testing_model.model import COVID_WINDOW, in_window


@dataclass(frozen=True)
class Assumptions:
    ead: float = 10_000_000_000.0  # illustrative portfolio, held flat (no growth or run-off)
    lgd_base: float = 0.80  # illustrative; replace with portfolio data
    lgd_addon_severe: float = 0.10  # assumed fall in recoveries in the severe scenario


@dataclass(frozen=True)
class Link:
    """Charge-off rate (annualised %) as a multiple of last quarter's delinquency rate (%)."""

    k: float
    k_lo: float  # 25th percentile of the historical ratio
    k_hi: float  # 75th percentile
    k_ols: float  # least squares through the origin, as a cross-check
    k_pre2010: float
    k_post2010: float


def fit_link(panel: pd.DataFrame, exclude: tuple[str, str] | None = COVID_WINDOW) -> Link:
    ratio = (panel["chargeoff"] / panel["delinq"].shift(1)).dropna()
    keep = ~in_window(ratio.index, exclude)
    r = ratio[keep]
    d = panel["delinq"].shift(1).reindex(r.index)
    c = panel["chargeoff"].reindex(r.index)
    return Link(
        k=float(r.median()),
        k_lo=float(r.quantile(0.25)),
        k_hi=float(r.quantile(0.75)),
        k_ols=float((c * d).sum() / (d * d).sum()),
        k_pre2010=float(r[r.index < "2010-01-01"].median()),
        k_post2010=float(r[r.index >= "2010-01-01"].median()),
    )


def loss_paths(
    levels: np.ndarray,
    last_level: float,
    k: float,
    lgd_base: float,
    lgd: float,
    ead: float,
) -> dict[str, np.ndarray]:
    """Quarterly NCO (%), PD (fraction, annualised) and loss ($) for each simulated path."""
    n = levels.shape[0]
    prev = np.concatenate([np.full((n, 1), last_level), levels[:, :-1]], axis=1)
    nco = k * prev
    pd_ann = nco / 100 / lgd_base
    loss = ead * pd_ann / 4 * min(lgd, 1.0)
    return {"nco": nco, "pd": pd_ann, "loss": loss}
