"""Select a specification on the training window, fit, diagnose, and backtest."""

from pathlib import Path

import pandas as pd

from stress_testing_model.model import (
    COVID_WINDOW,
    best_spec,
    build_frame,
    compare_forecasts,
    diagnostics,
    expanding_forecast,
    fit_hac,
    make_design,
    select_spec,
)
from stress_testing_model.pipeline import TRAIN_END
from stress_testing_model.plots import backtest_plot

FIRST_TEST = "2016-01-01"  # backtest starts here and includes the pandemic


def main() -> int:
    panel = pd.read_csv("data/processed/panel.csv", index_col=0, parse_dates=True)
    frame = build_frame(panel)
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 160)

    table = select_spec(frame, TRAIN_END)
    print(f"== specification search: {len(table)} candidates, BIC, training window to {TRAIN_END} ==")
    print(table.head(8).round(2).to_string())
    spec = best_spec(table)
    alt = next(s for s in table["spec"] if "level" not in s)
    from stress_testing_model.model import spec_from_label

    alt_spec = spec_from_label(alt)
    print("\nchosen:", spec.label(), "| best without mean reversion:", alt_spec.label())

    for title, sp in [("chosen", spec), ("no mean reversion", alt_spec)]:
        y, X = make_design(frame, sp, COVID_WINDOW)
        res = fit_hac(y, X)
        print(f"\n== {title}: production fit, full sample excl. pandemic quarters (HAC SE) ==")
        print(
            pd.DataFrame({"coef": res.params, "se": res.bse, "t": res.tvalues, "p": res.pvalues}).round(3).to_string()
        )
        print(pd.Series(diagnostics(y, X)).round(4).to_string())
        if sp is spec:
            pd.DataFrame({"coef": res.params, "se": res.bse, "t": res.tvalues, "p": res.pvalues}).to_csv(
                "reports/model_coefficients.csv"
            )
            pd.Series(diagnostics(y, X)).to_csv("reports/model_diagnostics.csv", header=["value"])

    rows = []
    for name, sp in [("chosen", spec), ("no mean reversion", alt_spec)]:
        for est, ex in [("all data", None), ("excl. pandemic", COVID_WINDOW)]:
            fc = expanding_forecast(frame, sp, FIRST_TEST, exclude=ex)
            cmp = compare_forecasts(fc)
            cmp.insert(0, "estimation", est)
            cmp.insert(0, "model", name)
            rows.append(cmp)
            if name == "chosen" and est == "excl. pandemic":
                fc.to_csv("reports/model_backtest.csv")
                backtest_plot(fc, COVID_WINDOW).savefig("reports/figures/backtest.png", dpi=150)
    out = pd.concat(rows, ignore_index=True)
    print(f"\n== one-step conditional backtest from {FIRST_TEST} (Diebold-Mariano vs benchmark) ==")
    print(out.round(3).to_string(index=False))
    out.to_csv("reports/backtest_comparison.csv", index=False)
    table.to_csv("reports/model_selection.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
