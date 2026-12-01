"""Conditional projection of the delinquency rate under a macro path.

Uncertainty has two sources, both simulated: coefficient uncertainty (draws from the
HAC covariance of the estimates) and shock uncertainty (bootstrap of the fitted
residuals). Projections are conditional on the macro path; they are not forecasts of
the macro variables themselves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stress_testing_model.model import (
    ALL_DRIVERS,
    TARGET,
    Spec,
    fit_hac,
    make_design,
    regressors,
)


def _future_regressors(hist: pd.DataFrame, drivers: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    future = drivers[list(ALL_DRIVERS)].copy()
    future[TARGET] = np.nan
    future["delinq_lag"] = np.nan
    cols = [TARGET, *ALL_DRIVERS, "delinq_lag"]
    comb = pd.concat([hist[cols], future[cols]])
    return regressors(comb, spec).loc[drivers.index]


def simulate(
    res,
    spec: Spec,
    hist: pd.DataFrame,
    last_level: float,
    drivers: pd.DataFrame,
    n_sims: int = 2000,
    seed: int = 0,
    point: bool = False,
    floor: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (level paths, quarterly changes), each shaped (n_sims, horizon).

    ``point=True`` gives the single deterministic path at the point estimates
    (no coefficient or shock noise). The level is floored at ``floor`` (a rate
    cannot be negative).
    """
    X = _future_regressors(hist, drivers, spec)
    cols = list(res.params.index)
    horizon = len(X)
    max_lag = max(spec.ar_lags, default=0)
    rng = np.random.default_rng(seed)
    if point:
        n = 1
        beta = res.params.to_numpy()[None, :]
        eps = np.zeros((1, horizon))
    else:
        n = n_sims
        beta = rng.multivariate_normal(res.params.to_numpy(), res.cov_params().to_numpy(), size=n)
        eps = rng.choice(np.asarray(res.resid), size=(n, horizon), replace=True)
    ys = np.zeros((n, max_lag + horizon))
    if max_lag:
        ys[:, :max_lag] = hist[TARGET].to_numpy()[-max_lag:]
    level = np.zeros((n, horizon + 1))
    level[:, 0] = last_level
    for t in range(horizon):
        mu = np.zeros(n)
        for j, c in enumerate(cols):
            if c == "const":
                x = 1.0
            elif c.startswith(f"{TARGET}_L"):
                x = ys[:, max_lag + t - int(c.rsplit("L", 1)[1])]
            elif c == "delinq_lag":
                x = level[:, t]
            else:
                x = float(X.iloc[t][c])
            mu = mu + beta[:, j] * x
        d = np.maximum(mu + eps[:, t], floor - level[:, t])
        ys[:, max_lag + t] = d
        level[:, t + 1] = level[:, t] + d
    return level[:, 1:], ys[:, max_lag:]


def replicate_episode(
    frame: pd.DataFrame,
    spec: Spec,
    start: str,
    end: str,
    exclude: tuple[str, str] | None = None,
    in_sample: bool = False,
) -> pd.DataFrame:
    """Stress replication.

    Out-of-sample (default): fit on data strictly before ``start``. In-sample: fit on
    the whole frame (the production fit). Either way, feed the *actual* macro path for
    ``start``..``end``, and compare the projected delinquency level to the outcome.
    A stress model that cannot reproduce a known stress is not fit for purpose.
    """
    train = frame.loc[frame.index < pd.Timestamp(start)]
    y, X = make_design(frame if in_sample else train, spec, exclude)
    res = fit_hac(y, X)
    ep = frame.loc[start:end]
    last_level = float(ep["delinq_lag"].iloc[0])
    level, _ = simulate(res, spec, train, last_level, ep[list(ALL_DRIVERS)], point=True)
    actual = last_level + ep[TARGET].cumsum()
    return pd.DataFrame({"actual": actual, "projected": level[0]}, index=ep.index)
