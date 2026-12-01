import numpy as np
import pandas as pd
import pytest


def make_panel(n: int = 140, seed: int = 0) -> pd.DataFrame:
    """Synthetic quarterly panel in which delinquency responds positively to unemployment."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1991-01-01", periods=n, freq="QS")
    unrate = 6 + np.cumsum(rng.normal(0, 0.25, n)) * 0.3
    unrate = np.clip(unrate, 3, 12)
    gdp = 10000 * np.exp(np.cumsum(rng.normal(0.006, 0.008, n)))
    hpi = 100 * np.exp(np.cumsum(rng.normal(0.01, 0.015, n)))
    ff = np.clip(3 + np.cumsum(rng.normal(0, 0.3, n)) * 0.3, 0.1, 8)
    delinq = np.zeros(n)
    delinq[0] = 4.0
    du = np.diff(unrate, prepend=unrate[0])
    for t in range(1, n):
        delinq[t] = max(0.5, delinq[t - 1] + 0.3 * (4.0 - delinq[t - 1]) + 0.5 * du[t] + rng.normal(0, 0.08))
    chargeoff = 1.3 * np.r_[delinq[0], delinq[:-1]] + rng.normal(0, 0.05, n)
    return pd.DataFrame(
        {"delinq": delinq, "chargeoff": chargeoff, "unrate": unrate, "gdp": gdp, "fedfunds": ff, "hpi": hpi},
        index=pd.Index(idx, name="quarter"),
    )


@pytest.fixture(scope="session")
def panel() -> pd.DataFrame:
    return make_panel()
