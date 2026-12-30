"""Streamlit app smoke tests using the in-process AppTest harness."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from pricing_opt.data.loader import load_and_normalize  # noqa: E402
from pricing_opt.models import forecast_horizon  # noqa: E402


def _demo_panel():
    df = pd.read_csv(ROOT / "data" / "demo" / "frn50k_demo_sample.csv")
    return load_and_normalize(df)[0]


@pytest.mark.skipif(
    not (ROOT / "artifacts" / "models" / "demo_bundle.joblib").exists(),
    reason="Run scripts/run_phase2.py to build the small demo bundle first",
)
def test_streamlit_pages_end_to_end():
    landing = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py")).run()
    assert not landing.exception

    data = AppTest.from_file(str(ROOT / "app" / "pages" / "1_Data.py")).run()
    assert not data.exception
    assert data.session_state["panel"] is not None

    train = AppTest.from_file(str(ROOT / "app" / "pages" / "2_Train.py"))
    train.session_state["panel"] = _demo_panel()
    train.session_state["active_source_kind"] = "Demo data"
    train.run()
    assert not train.exception
    demo_btn = next(b for b in train.button if "pre-trained demo model" in b.label)
    demo_btn.click().run(timeout=30)
    assert not train.exception
    assert train.session_state["bundle"] is not None

    bundle = joblib.load(ROOT / "artifacts" / "models" / "demo_bundle.joblib")
    panel = _demo_panel()
    fc = forecast_horizon(bundle, panel, horizon=7)
    elasticity = bundle.elasticity

    forecast = AppTest.from_file(str(ROOT / "app" / "pages" / "3_Forecast.py"))
    forecast.session_state["panel"] = panel
    forecast.session_state["bundle"] = bundle
    forecast.session_state["elasticity"] = elasticity
    forecast.run()
    assert not forecast.exception
    next(b for b in forecast.button if b.label == "Generate forecast").click().run()
    assert not forecast.exception
    assert len(forecast.session_state["forecast"]) == len(fc)

    optimize = AppTest.from_file(str(ROOT / "app" / "pages" / "4_Optimize.py"))
    optimize.session_state["panel"] = panel
    optimize.session_state["forecast"] = fc
    optimize.session_state["elasticity"] = elasticity
    optimize.run()
    assert not optimize.exception
    next(b for b in optimize.button if b.label == "Run MILP optimizer").click().run()
    assert not optimize.exception
    assert optimize.session_state["opt_info"]["status"] in ("OPTIMAL", "FEASIBLE")
    assert all(optimize.session_state["opt_checks"].values())

    performance = AppTest.from_file(str(ROOT / "app" / "pages" / "5_Performance.py"))
    performance.session_state["bundle"] = bundle
    performance.run()
    assert not performance.exception

    # Upload cap and privacy messaging on the Data page.
    assert "Do not upload confidential" in data.sidebar.caption[0].value
