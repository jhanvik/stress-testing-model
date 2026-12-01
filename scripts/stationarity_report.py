"""Run ADF/KPSS on levels and on the transformed series; save CSV reports."""

from pathlib import Path

import pandas as pd

from stress_testing_model.stationarity import stationarity_table, transform_panel


def main() -> int:
    panel = pd.read_csv("data/processed/panel.csv", index_col=0, parse_dates=True)
    transformed = transform_panel(panel)
    Path("reports").mkdir(exist_ok=True)
    transformed.to_csv("data/processed/transformed.csv")
    pd.set_option("display.width", 120)
    for name, frame in [("levels", panel), ("transformed", transformed)]:
        table = stationarity_table(frame)
        table.to_csv(f"reports/stationarity_{name}.csv")
        print(f"\n== {name} ({frame.index.min().date()} to {frame.index.max().date()}) ==")
        print(table.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
