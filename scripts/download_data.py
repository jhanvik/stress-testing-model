"""Download FRED data, cache raw files, and write the quarterly panel."""

import os
from pathlib import Path

from dotenv import load_dotenv
from fredapi import Fred

from stress_testing_model.data import MONTHLY, build_panel, download_raw, interior_gaps


def main() -> int:
    load_dotenv()
    key = os.getenv("FRED_API_KEY")
    if not key:
        print("FRED_API_KEY missing in .env")
        return 1
    raw = download_raw(Fred(api_key=key), Path("data/raw"))
    for name in MONTHLY:
        gaps = [d.strftime("%Y-%m") for d in interior_gaps(raw[name])]
        if gaps:
            print(f"interpolated {name}: {gaps}")
    panel = build_panel(raw)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    panel.to_csv("data/processed/panel.csv")
    print(panel.shape, panel.index.min().date(), "to", panel.index.max().date())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
