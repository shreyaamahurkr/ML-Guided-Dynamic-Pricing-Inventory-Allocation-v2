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


def test_use_my_data_alternate_schema_and_upload_cap():
    from app.state import MAX_UPLOAD_MB
    from app.ui import read_uploaded_file

    rng = pd.date_range("2024-01-01", periods=40, freq="D")
    rows = []
    for dt in rng:
        for store in ("East", "West"):
            for sku in ("A1", "B2"):
                rows.append(
                    {
                        "InvoiceDate": dt.strftime("%Y-%m-%d"),
                        "Store": store,
                        "SKU": sku,
                        "Qty": int(rng.tolist().index(dt) % 5 + 3),
                        "UnitPrice": 2.50 if rng.tolist().index(dt) % 3 else 2.25,
                        "Promo": int(rng.tolist().index(dt) % 3 == 0),
                        "Inventory": 20,
                        "Cost": 1.40,
                    }
                )
    alt = pd.DataFrame(rows)
    csv_bytes = alt.to_csv(index=False).encode("utf-8")

    at = AppTest.from_file(str(ROOT / "app" / "pages" / "1_Data.py")).run()
    at.sidebar.radio[0].set_value("Use my data").run()
    at.file_uploader[0].set_value(("alternate_retail.csv", csv_bytes, "text/csv")).run()
    assert not at.exception
    validate = next(b for b in at.button if b.label == "Validate and prepare panel")
    validate.click().run()
    assert not at.exception
    assert at.session_state["notes"]["source_format"] == "mapped_daily_panel"
    assert len(at.session_state["panel"]) == len(alt)
    assert at.session_state["panel"]["effective_price"].notna().all()
    assert any("Data quality checks" in s.value for s in at.subheader)

    class _FakeUpload:
        name = "huge.csv"
        size = (MAX_UPLOAD_MB + 1) * 1024 * 1024

        def getvalue(self):
            return b""

    capped = AppTest.from_file(str(ROOT / "app" / "pages" / "1_Data.py")).run()
    capped.sidebar.radio[0].set_value("Use my data").run()
    capped.file_uploader[0].set_value(("huge.csv", b"col\n1\n", "text/csv")).run()
    assert not capped.exception
    assert read_uploaded_file(_FakeUpload()) is None
