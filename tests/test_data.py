import pandas as pd

from stress_testing_model.data import (
    SERIES,
    build_panel,
    download_raw,
    interior_gaps,
    to_quarterly,
)


class FakeFred:
    def __init__(self):
        self.calls = []

    def get_series(self, series_id):
        self.calls.append(series_id)
        if series_id in {"UNRATE", "FEDFUNDS", "CSUSHPINSA"}:
            idx = pd.date_range("2000-01-01", "2002-11-01", freq="MS")
        else:
            idx = pd.date_range("2000-01-01", "2002-07-01", freq="QS")
        return pd.Series(range(len(idx)), index=idx, dtype=float)


def test_incomplete_quarter_is_dropped_for_monthly_data():
    idx = pd.date_range("2000-01-01", "2000-11-01", freq="MS")  # Q4 has 2 months
    q = to_quarterly(pd.Series(1.0, index=idx), monthly=True)
    assert q.notna().sum() == 3
    assert pd.isna(q.iloc[-1])


def test_quarterly_series_passes_through_unchanged():
    idx = pd.date_range("2000-01-01", periods=4, freq="QS")
    s = pd.Series([1.0, 2.0, 3.0, 4.0], index=idx)
    assert to_quarterly(s, monthly=False).tolist() == [1.0, 2.0, 3.0, 4.0]


def test_monthly_values_are_averaged():
    idx = pd.date_range("2000-01-01", "2000-03-01", freq="MS")
    q = to_quarterly(pd.Series([3.0, 6.0, 9.0], index=idx), monthly=True)
    assert q.iloc[0] == 6.0


def test_panel_has_all_columns_no_gaps_and_common_window(tmp_path):
    panel = build_panel(download_raw(FakeFred(), tmp_path))
    assert list(panel.columns) == list(SERIES)
    assert not panel.isna().any().any()
    assert panel.index.min() == pd.Timestamp("2000-01-01")
    assert panel.index.max() == pd.Timestamp("2002-07-01")


def test_cache_is_used_and_refresh_refetches(tmp_path):
    fred = FakeFred()
    download_raw(fred, tmp_path)
    assert len(fred.calls) == len(SERIES)
    download_raw(fred, tmp_path)
    assert len(fred.calls) == len(SERIES)  # served from cache
    download_raw(fred, tmp_path, refresh=True)
    assert len(fred.calls) == 2 * len(SERIES)
    assert (tmp_path / "manifest.json").exists()


def test_single_missing_month_is_interpolated():
    idx = pd.date_range("2000-01-01", "2000-06-01", freq="MS")
    s = pd.Series([1.0, 2.0, 3.0, 4.0, None, 6.0], index=idx)  # May missing
    q = to_quarterly(s, monthly=True)
    assert q.notna().all()
    assert q.iloc[1] == 5.0  # mean of 4, 5 (interpolated), 6


def test_two_consecutive_missing_months_leave_the_quarter_missing():
    idx = pd.date_range("2000-01-01", "2000-06-01", freq="MS")
    s = pd.Series([1.0, 2.0, 3.0, 4.0, None, None], index=idx)
    q = to_quarterly(s, monthly=True)
    assert q.iloc[0] == 2.0
    assert q.dropna().shape[0] == 1


def test_interior_gaps_ignores_leading_and_trailing_nans():
    idx = pd.date_range("2000-01-01", "2000-06-01", freq="MS")
    s = pd.Series([None, 1.0, None, 3.0, 4.0, None], index=idx)
    assert interior_gaps(s) == [pd.Timestamp("2000-03-01")]
