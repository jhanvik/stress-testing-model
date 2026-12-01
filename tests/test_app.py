from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from tests.conftest import make_panel  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_runs_on_synthetic_data(tmp_path, monkeypatch):
    (tmp_path / "data" / "processed").mkdir(parents=True)
    make_panel().to_csv(tmp_path / "data" / "processed" / "panel.csv")
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert len(at.metric) == 4
    assert len(at.slider) >= 7


def test_app_explains_missing_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Data not found" in e.value for e in at.error)
