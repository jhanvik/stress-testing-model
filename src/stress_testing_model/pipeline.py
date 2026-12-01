"""End-to-end engine: fit, project scenarios, translate to losses, reverse stress."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from stress_testing_model.losses import Assumptions, Link, fit_link, loss_paths
from stress_testing_model.model import (
    ALL_DRIVERS,
    COVID_WINDOW,
    best_spec,
    build_frame,
    fit_hac,
    make_design,
    select_spec,
    spec_from_label,
)
from stress_testing_model.projection import simulate
from stress_testing_model.scenarios import (
    Shock,
    baseline_drift,
    drivers_from_levels,
    make_paths,
    make_scenarios,
    range_check,
)

TRAIN_END = "2015-10-01"


@dataclass
class Engine:
    panel: pd.DataFrame
    assumptions: Assumptions = field(default_factory=Assumptions)
    train_end: str = TRAIN_END
    exclude: tuple[str, str] | None = COVID_WINDOW
    spec_label: str | None = None  # override the BIC choice (used for model-uncertainty checks)

    def __post_init__(self) -> None:
        self.frame = build_frame(self.panel)
        self.selection = select_spec(self.frame, self.train_end)
        self.spec = spec_from_label(self.spec_label) if self.spec_label else best_spec(self.selection)
        y, X = make_design(self.frame, self.spec, self.exclude)
        self.res = fit_hac(y, X)
        self.link: Link = fit_link(self.panel, self.exclude)
        self.drift = baseline_drift(self.panel)
        self.scenarios = make_scenarios(self.panel)
        self.last_level = float(self.panel["delinq"].iloc[-1])
        self.last_quarter = self.panel.index[-1]

    # ---- scenario machinery -------------------------------------------------
    def drivers(self, shock: Shock) -> pd.DataFrame:
        paths = make_paths(self.panel, shock, self.drift)
        return drivers_from_levels(self.panel.iloc[-1], paths)

    def levels(self, shock: Shock) -> pd.DataFrame:
        return make_paths(self.panel, shock, self.drift)

    def project(self, shock: Shock, n_sims: int = 2000, seed: int = 0, point: bool = False):
        return simulate(
            self.res,
            self.spec,
            self.frame,
            self.last_level,
            self.drivers(shock),
            n_sims=n_sims,
            seed=seed,
            point=point,
        )[0]

    def run(
        self,
        shock: Shock,
        lgd_addon: float = 0.0,
        n_sims: int = 2000,
        seed: int = 0,
        k: float | None = None,
        point: bool = False,
    ) -> dict:
        a = self.assumptions
        levels = self.project(shock, n_sims, seed, point)
        out = loss_paths(
            levels,
            self.last_level,
            self.link.k if k is None else k,
            a.lgd_base,
            a.lgd_base + lgd_addon,
            a.ead,
        )
        cum = out["loss"].sum(axis=1)
        q = lambda x, p: float(np.percentile(x, p))  # noqa: E731
        return {
            "levels": levels,
            "nco": out["nco"],
            "pd": out["pd"],
            "loss_q": out["loss"],
            "cum_loss": cum,
            "peak_delinq": levels.max(axis=1),
            "summary": {
                "peak_delinq_median": q(levels.max(axis=1), 50),
                "peak_delinq_p05": q(levels.max(axis=1), 5),
                "peak_delinq_p95": q(levels.max(axis=1), 95),
                "peak_nco_median": q(out["nco"].max(axis=1), 50),
                "cum_loss_median": q(cum, 50),
                "cum_loss_p05": q(cum, 5),
                "cum_loss_p95": q(cum, 95),
                "cum_loss_pct_ead_median": 100 * q(cum, 50) / a.ead,
                "pd_peak_median": q(out["pd"].max(axis=1), 50),
                "lgd": a.lgd_base + lgd_addon,
            },
        }

    def lgd_addon_for(self, name: str) -> float:
        return {
            "baseline": 0.0,
            "adverse": self.assumptions.lgd_addon_severe / 2,
            "severely_adverse": self.assumptions.lgd_addon_severe,
        }[name]

    def run_named(self, n_sims: int = 2000, seed: int = 0) -> dict[str, dict]:
        return {name: self.run(shock, self.lgd_addon_for(name), n_sims, seed) for name, shock in self.scenarios.items()}

    # ---- checks and analyses ----------------------------------------------------
    def range_checks(self) -> pd.DataFrame:
        rows = {
            name: range_check(self.drivers(sh), self.frame[list(ALL_DRIVERS)], self.exclude)
            for name, sh in self.scenarios.items()
        }
        return pd.DataFrame(rows).T

    def sensitivity(self, n_sims: int = 2000, seed: int = 0) -> pd.DataFrame:
        """Severe-scenario cumulative loss (% of EAD, median) by loss-link and LGD add-on."""
        shock = self.scenarios["severely_adverse"]
        rows = []
        for k_name, k in [("k low (p25)", self.link.k_lo), ("k median", self.link.k), ("k high (p75)", self.link.k_hi)]:
            row = {"loss link": k_name, "k": round(k, 3)}
            for add in [0.0, 0.05, 0.10, 0.15]:
                r = self.run(shock, add, n_sims, seed, k=k)
                row[f"LGD +{int(add * 100)}pp"] = r["summary"]["cum_loss_pct_ead_median"]
            rows.append(row)
        return pd.DataFrame(rows)

    def reverse_stress(self, threshold_pct: float = 15.0, s_max: float = 2.0) -> dict:
        """Smallest multiple of the severe scenario whose point-estimate 9-quarter
        loss reaches ``threshold_pct`` of EAD. Returns ``reached=False`` if none does
        within ``s_max`` times the severe scenario.
        """
        severe = self.scenarios["severely_adverse"]
        addon = self.assumptions.lgd_addon_severe

        def loss_pct(s: float) -> float:
            r = self.run(severe.scaled(s), addon * min(s, 1.5), point=True)
            return float(r["summary"]["cum_loss_pct_ead_median"])

        grid = np.linspace(0, s_max, 41)
        curve = pd.DataFrame({"severity": grid, "loss_pct_ead": [loss_pct(s) for s in grid]})
        if curve["loss_pct_ead"].iloc[-1] < threshold_pct:
            return {"reached": False, "curve": curve, "threshold_pct": threshold_pct}
        hit = int(np.argmax(curve["loss_pct_ead"].to_numpy() >= threshold_pct))
        if hit == 0:
            s_star = 0.0
        else:
            s_star = brentq(lambda s: loss_pct(s) - threshold_pct, grid[hit - 1], grid[hit])
        sh = severe.scaled(s_star)
        return {
            "reached": True,
            "severity": float(s_star),
            "unrate_peak": float(self.panel["unrate"].iloc[-1] + sh.unrate_rise),
            "gdp_decline": sh.gdp_decline,
            "hpi_decline": sh.hpi_decline,
            "curve": curve,
            "threshold_pct": threshold_pct,
        }
