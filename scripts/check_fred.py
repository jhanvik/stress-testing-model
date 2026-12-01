"""Print FRED metadata for candidate series so IDs are verified, not assumed."""

import os

from dotenv import load_dotenv
from fredapi import Fred

CANDIDATES = ["DRCCLACBS", "CORCCACBS", "UNRATE", "GDPC1", "FEDFUNDS", "CSUSHPINSA"]


def main() -> int:
    load_dotenv()
    key = os.getenv("FRED_API_KEY")
    if not key or key == "your_key_here":
        print("FRED_API_KEY is missing or still the placeholder in .env")
        return 1
    fred = Fred(api_key=key)
    for sid in CANDIDATES:
        try:
            info = fred.get_series_info(sid)
        except Exception as exc:  # bad id, bad key or network; message withheld (may contain the key)
            print(f"{sid}: FAILED ({type(exc).__name__})")
            continue
        print(
            f"{sid}: {info.get('title', '?')} | {info.get('frequency', '?')} | "
            f"{info.get('observation_start', '?')} to {info.get('observation_end', '?')} | "
            f"{info.get('units', '?')} | {info.get('seasonal_adjustment', '?')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
