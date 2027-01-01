"""Artifact integrity tests: CSV/JSON reports, PNG figures, Plotly dashboard size."""

import json
from pathlib import Path
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
DASHBOARD = ROOT / "dashboard" / "index.html"


@pytest.mark.skipif(not REPORTS.exists(), reason="Reports not generated yet")
def test_reports_csv_json_valid_and_no_nans():
    csv_files = list(REPORTS.glob("*.csv"))
    json_files = list(REPORTS.glob("*.json"))
    assert len(csv_files) >= 6, f"Expected >=6 CSV reports, found {len(csv_files)}"
    assert len(json_files) >= 4, f"Expected >=4 JSON summaries, found {len(json_files)}"

    for f in csv_files:
        df = pd.read_csv(f)
        assert len(df) > 0, f"Empty CSV: {f}"
        num_cols = df.select_dtypes(include="number")
        assert not num_cols.isna().all().any(), f"All-NaN numeric column in {f}"

    for f in json_files:
        data = json.loads(f.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0


@pytest.mark.skipif(not FIGURES.exists(), reason="Figures not generated yet")
def test_figures_and_dashboard_size():
    pngs = sorted(FIGURES.glob("*.png"))
    assert len(pngs) >= 3, f"Expected >=3 PNG figures, found {len(pngs)}"
    for p in pngs:
        assert p.stat().st_size > 20_000, f"Figure suspiciously small: {p}"

    if DASHBOARD.exists():
        sz = DASHBOARD.stat().st_size
        assert 5_000 < sz < 300_000, f"Dashboard size out of bounds: {sz} bytes"
        html = DASHBOARD.read_text(encoding="utf-8")
        assert "plotly" in html.lower()
