"""Project scenarios, translate to losses, run sensitivity, reverse stress and replication."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from stress_testing_model.losses import Assumptions
from stress_testing_model.model import COVID_WINDOW
from stress_testing_model.pipeline import Engine
from stress_testing_model.plots import fan_chart, loss_bars, reverse_stress_plot
from stress_testing_model.projection import replicate_episode
from stress_testing_model.scenarios import future_index, historical_anchors

N_SIMS = 5000
SEED = 20261201
THRESHOLD_PCT = 15.0  # illustrative loss-absorption capacity, % of EAD


def main() -> int:
    panel = pd.read_csv("data/processed/panel.csv", index_col=0, parse_dates=True)
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 170)
    a = Assumptions()
    eng = Engine(panel, assumptions=a)
    print("spec:", eng.spec.label())
    print("last observed quarter:", eng.last_quarter.date(), "| delinquency:", eng.last_level)
    print("historical anchors:", {k: round(v, 2) for k, v in historical_anchors(panel).items()})
    print("baseline drift (quarterly %):", {k: round(v, 3) for k, v in eng.drift.items()})
    print("\n== loss link (charge-off / lagged delinquency) ==")
    link = pd.Series(eng.link.__dict__)
    print(link.round(3).to_string())
    link.to_csv("reports/loss_link.csv", header=["value"])

    print("\n== scenario inputs inside the estimation range? ==")
    rc = eng.range_checks()
    print(rc.to_string())
    rc.to_csv("reports/range_checks.csv")

    res = eng.run_named(N_SIMS, SEED)
    rows, path_rows = {}, []
    idx = future_index(panel)
    for name, r in res.items():
        rows[name] = {**r["summary"], "ead": a.ead}
        lv = r["levels"]
        lv_lo, lv_med, lv_hi = (np.percentile(lv, p, axis=0) for p in (5, 50, 95))
        macro = eng.levels(eng.scenarios[name])
        for i, q in enumerate(idx):
            path_rows.append(
                {
                    "scenario": name,
                    "quarter": q.date(),
                    **macro.iloc[i].to_dict(),
                    "delinq_p05": lv_lo[i],
                    "delinq_median": lv_med[i],
                    "delinq_p95": lv_hi[i],
                }
            )
    summary = pd.DataFrame(rows).T
    print(f"\n== scenario results ({N_SIMS} simulations, seed {SEED}) ==")
    print(summary.drop(columns="ead").round(3).to_string())
    summary.to_csv("reports/scenario_summary.csv")
    pd.DataFrame(path_rows).to_csv("reports/scenario_paths.csv", index=False)
    base = summary.loc["baseline", "cum_loss_median"]
    inc = (summary["cum_loss_median"] - base) / a.ead * 100
    print("\nincremental 9Q loss vs baseline (% of EAD):", inc.round(2).to_dict())

    fan_chart(panel, idx, res).savefig("reports/figures/scenarios.png", dpi=150)
    loss_bars(summary).savefig("reports/figures/losses.png", dpi=150)

    print("\n== sensitivity: severe scenario, 9Q loss % of EAD (median) ==")
    sens = eng.sensitivity(2000, SEED)
    print(sens.round(2).to_string(index=False))
    sens.to_csv("reports/sensitivity.csv", index=False)

    rs = eng.reverse_stress(THRESHOLD_PCT)
    print(f"\n== reverse stress test: threshold {THRESHOLD_PCT:.0f}% of EAD ==")
    info = {k: v for k, v in rs.items() if k != "curve"}
    print(json.dumps(info, indent=1, default=float))
    rs["curve"].to_csv("reports/reverse_stress_curve.csv", index=False)
    pd.Series(info).to_csv("reports/reverse_stress.csv", header=["value"])
    reverse_stress_plot(rs["curve"], THRESHOLD_PCT, rs.get("severity")).savefig(
        "reports/figures/reverse_stress.png", dpi=150
    )

    print("\n== model uncertainty: same scenarios, best specification without mean reversion ==")
    alt_label = next(s for s in eng.selection["spec"] if "level" not in s)
    alt = Engine(panel, assumptions=a, spec_label=alt_label)
    alt_rows = {n: alt.run(sh, alt.lgd_addon_for(n), N_SIMS, SEED)["summary"] for n, sh in alt.scenarios.items()}
    alt_df = pd.DataFrame(alt_rows).T[["peak_delinq_median", "cum_loss_pct_ead_median"]]
    chosen_df = summary[["peak_delinq_median", "cum_loss_pct_ead_median"]]
    cmp = alt_df.add_suffix("_alt").join(chosen_df.add_suffix("_chosen"))
    print(alt_label)
    print(cmp.round(2).to_string())
    cmp.to_csv("reports/model_uncertainty.csv")

    print("\n== stress replication: actual macro path, 2007Q4-2010Q4 ==")
    ep = {}
    for name, e in [("chosen", eng), ("no mean reversion", alt)]:
        for mode, ins in [("out-of-sample (fit before 2007Q4)", False), ("in-sample (production fit)", True)]:
            r = replicate_episode(e.frame, e.spec, "2007-10-01", "2010-10-01", COVID_WINDOW, ins)
            start = float(e.frame.loc["2007-10-01", "delinq_lag"])
            ep[(name, mode)] = {
                "start": start,
                "actual_peak": r["actual"].max(),
                "projected_peak": r["projected"].max(),
                "actual_rise": r["actual"].max() - start,
                "projected_rise": r["projected"].max() - start,
            }
            ep[(name, mode)]["share_of_rise_captured"] = (
                ep[(name, mode)]["projected_rise"] / ep[(name, mode)]["actual_rise"]
            )
    rep = pd.DataFrame(ep).T
    rep.index.names = ["model", "fit"]
    print(rep.round(2).to_string())
    rep.to_csv("reports/replication.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
