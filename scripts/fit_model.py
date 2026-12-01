"""Select a specification on the training window, fit, diagnose, and backtest."""

from pathlib import Path

import pandas as pd
from stress_testing_model.model import (
    best_spec,
    diagnostics,
    evaluate,
    expanding_forecast,
    fit_hac,
    make_design,
    select_spec,
)

TRAIN_END = "2015-10-01"  # specification chosen on data up to here
FIRST_TEST = "2016-01-01"  # backtest starts here and includes 2020


def main() -> int:
    df = pd.read_csv("data/processed/transformed.csv", index_col=0, parse_dates=True)
    Path("reports").mkdir(exist_ok=True)
    pd.set_option("display.width", 140)

    table = select_spec(df, TRAIN_END)
    print("== specification search (BIC, training window only) ==")
    print(table.round(2).to_string())
    spec = best_spec(table)
    print("\nchosen:", spec.label())

    y, X = make_design(df.loc[:TRAIN_END], spec)
    res = fit_hac(y, X)
    print(f"\n== coefficients, train to {TRAIN_END} (HAC SE) ==")
    coef = pd.DataFrame({"coef": res.params, "se": res.bse, "t": res.tvalues, "p": res.pvalues})
    print(coef.round(3).to_string())
    print("\n== residual diagnostics (train) ==")
    diag = pd.Series(diagnostics(y, X))
    print(diag.round(3).to_string())

    fc = expanding_forecast(df, spec, FIRST_TEST)
    covid = (fc.index >= "2020-01-01") & (fc.index <= "2021-10-01")
    print(f"\n== one-step conditional backtest {FIRST_TEST} onward ==")
    print(evaluate(fc).round(3).to_string())
    print("\n== same, excluding 2020Q1-2021Q4 ==")
    print(evaluate(fc.loc[~covid]).round(3).to_string())

    table.to_csv("reports/model_selection.csv", index=False)
    coef.to_csv("reports/model_coefficients.csv")
    diag.to_csv("reports/model_diagnostics.csv", header=["value"])
    fc.to_csv("reports/model_backtest.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
