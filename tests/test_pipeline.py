import numpy as np

from stress_testing_model.pipeline import Engine
from stress_testing_model.scenarios import Shock


def test_scenarios_are_ordered_by_severity(panel):
    eng = Engine(panel, train_end="2015-10-01")
    res = eng.run_named(n_sims=400, seed=3)
    med = {k: v["summary"]["cum_loss_median"] for k, v in res.items()}
    assert med["baseline"] < med["adverse"] < med["severely_adverse"]
    assert res["baseline"]["levels"].shape == (400, 9)


def test_run_is_deterministic_given_seed(panel):
    eng = Engine(panel)
    sh = eng.scenarios["adverse"]
    a = eng.run(sh, 0.05, n_sims=200, seed=5)["cum_loss"]
    b = eng.run(sh, 0.05, n_sims=200, seed=5)["cum_loss"]
    np.testing.assert_array_equal(a, b)


def test_lgd_addon_increases_loss(panel):
    eng = Engine(panel)
    sh = eng.scenarios["severely_adverse"]
    lo = eng.run(sh, 0.0, point=True)["summary"]["cum_loss_median"]
    hi = eng.run(sh, 0.10, point=True)["summary"]["cum_loss_median"]
    assert hi > lo


def test_reverse_stress_hits_the_threshold(panel):
    eng = Engine(panel)
    base = eng.run(eng.scenarios["baseline"], point=True)["summary"]["cum_loss_pct_ead_median"]
    sev = eng.run(eng.scenarios["severely_adverse"], 0.1, point=True)["summary"]["cum_loss_pct_ead_median"]
    target = (base + sev) / 2
    rs = eng.reverse_stress(target)
    assert rs["reached"] and 0 < rs["severity"] < 1.5
    check = eng.run(
        eng.scenarios["severely_adverse"].scaled(rs["severity"]),
        eng.assumptions.lgd_addon_severe * min(rs["severity"], 1.5),
        point=True,
    )
    assert abs(check["summary"]["cum_loss_pct_ead_median"] - target) < 0.05


def test_reverse_stress_reports_unreachable_threshold(panel):
    rs = Engine(panel).reverse_stress(10_000.0)
    assert rs["reached"] is False


def test_sensitivity_is_monotone_in_lgd_and_link(panel):
    sens = Engine(panel).sensitivity(n_sims=200, seed=1)
    cols = [c for c in sens.columns if c.startswith("LGD")]
    assert (np.diff(sens[cols].to_numpy(), axis=1) >= 0).all()
    assert (np.diff(sens[cols].to_numpy(), axis=0) >= 0).all()


def test_range_checks_cover_all_scenarios(panel):
    rc = Engine(panel).range_checks()
    assert set(rc.index) == {"baseline", "adverse", "severely_adverse"}
    assert rc.loc["baseline"].all()


def test_custom_shock_runs(panel):
    eng = Engine(panel)
    r = eng.run(Shock(2.0, 2.0, 10.0, 1.0), 0.02, n_sims=100)
    assert r["summary"]["cum_loss_median"] > 0
