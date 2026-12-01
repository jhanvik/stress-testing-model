"""Download and align the FRED series used by the stress-testing model."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Protocol

import pandas as pd

SERIES: dict[str, str] = {
    "delinq": "DRCCLACBS",
    "chargeoff": "CORCCACBS",
    "unrate": "UNRATE",
    "gdp": "GDPC1",
    "fedfunds": "FEDFUNDS",
    "hpi": "CSUSHPINSA",
}
MONTHLY = {"unrate", "fedfunds", "hpi"}


class FredLike(Protocol):
    def get_series(self, series_id: str) -> pd.Series: ...


def download_raw(fred: FredLike, raw_dir: Path, *, refresh: bool = False) -> dict[str, pd.Series]:
    """Fetch each series (or read the cached CSV) and return {name: float Series}."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, pd.Series] = {}
    fetched = False
    for name, sid in SERIES.items():
        path = raw_dir / f"{sid}.csv"
        if path.exists() and not refresh:
            s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            s = fred.get_series(sid)
            s.rename(sid).to_csv(path, index_label="date")
            fetched = True
        s = s.astype(float)
        s.index = pd.to_datetime(s.index)
        s.name = name
        out[name] = s
    if fetched:
        manifest = {"retrieved": date.today().isoformat(), "series": SERIES}
        (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


def interior_gaps(s: pd.Series) -> list[pd.Timestamp]:
    """Missing observations between the first and last valid value."""
    valid = s.loc[s.first_valid_index() : s.last_valid_index()]
    return list(valid.index[valid.isna()])


def to_quarterly(s: pd.Series, *, monthly: bool) -> pd.Series:
    """Quarter-start index. Monthly series are averaged, complete quarters only.

    A single missing month inside a monthly series is linearly interpolated
    (``limit=1``); longer gaps leave the quarter missing, so it is dropped.
    """
    if monthly:
        s = s.interpolate(limit=1, limit_area="inside")
    grouped = s.dropna().resample("QS")
    needed = 3 if monthly else 1
    return grouped.mean().where(grouped.count() >= needed)


def build_panel(raw: dict[str, pd.Series]) -> pd.DataFrame:
    """Join all series on a common quarterly index and drop incomplete rows."""
    cols = {n: to_quarterly(s, monthly=n in MONTHLY) for n, s in raw.items()}
    panel = pd.DataFrame(cols).dropna()
    panel.index.name = "quarter"
    return panel
