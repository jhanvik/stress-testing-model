import numpy as np
import pandas as pd

from stress_testing_model.losses import Assumptions, fit_link, loss_paths


def test_link_recovers_known_ratio():
    idx = pd.date_range("2000-01-01", periods=40, freq="QS")
    d = pd.Series(np.linspace(2, 6, 40), index=idx)
    panel = pd.DataFrame({"delinq": d, "chargeoff": 1.5 * d.shift(1)})
    link = fit_link(panel, exclude=None)
    assert np.isclose(link.k, 1.5, atol=0.05)
    assert link.k_lo <= link.k <= link.k_hi


def test_link_excludes_the_window():
    idx = pd.date_range("2000-01-01", periods=12, freq="QS")
    d = pd.Series(3.0, index=idx)
    c = pd.Series(3.0, index=idx)
    c.iloc[5:8] = 30.0  # contaminated quarters
    panel = pd.DataFrame({"delinq": d, "chargeoff": c})
    w = (str(idx[5].date()), str(idx[8].date()))
    assert np.isclose(fit_link(panel, exclude=w).k, 1.0)
    assert fit_link(panel, exclude=None).k_hi > 1.0


def test_loss_formula_known_numbers():
    levels = np.array([[3.0, 3.0]])
    out = loss_paths(levels, last_level=2.0, k=1.5, lgd_base=0.75, lgd=0.75, ead=1_000.0)
    # quarter 1 uses the starting level, quarter 2 the first projected level
    assert np.allclose(out["nco"], [[3.0, 4.5]])
    assert np.allclose(out["pd"], [[0.04, 0.06]])
    assert np.allclose(out["loss"], 1_000 * np.array([[0.04, 0.06]]) / 4 * 0.75)


def test_lgd_addon_scales_loss_proportionally_and_is_capped():
    levels = np.full((3, 4), 3.0)
    base = loss_paths(levels, 3.0, 1.2, 0.8, 0.8, 1e6)["loss"]
    stressed = loss_paths(levels, 3.0, 1.2, 0.8, 0.9, 1e6)["loss"]
    capped = loss_paths(levels, 3.0, 1.2, 0.8, 1.7, 1e6)["loss"]
    assert np.allclose(stressed, base * 0.9 / 0.8)
    assert np.allclose(capped, base * 1.0 / 0.8)


def test_lgd_split_does_not_change_total_loss_without_addon():
    levels = np.full((2, 5), 3.5)
    a = loss_paths(levels, 3.0, 1.3, 0.6, 0.6, 1e9)["loss"]
    b = loss_paths(levels, 3.0, 1.3, 0.9, 0.9, 1e9)["loss"]
    assert np.allclose(a, b)  # PD x LGD is pinned by the observed charge-off rate


def test_default_assumptions_are_labelled_illustrative_values():
    a = Assumptions()
    assert 0 < a.lgd_base < 1 and a.ead > 0 and a.lgd_addon_severe >= 0
