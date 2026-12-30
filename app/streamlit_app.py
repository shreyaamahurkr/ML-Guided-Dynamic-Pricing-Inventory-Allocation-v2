"""Streamlit landing page (About) for ML-Guided Dynamic Pricing & Inventory Allocation."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.state import MAX_UPLOAD_MB, MAX_UPLOAD_ROWS, init_state  # noqa: E402
from app.ui import source_selector

st.set_page_config(
    page_title="ML-Guided Dynamic Pricing & Inventory Allocation",
    page_icon="ðŸ“¦",
    layout="wide",
)
init_state()
choice = source_selector()

st.title("ML-Guided Dynamic Pricing & Inventory Allocation")
st.markdown(
    "Turn historical storeâ€“product sales into **recommended prices and warehouse stock "
    "allocations** per store. Everything runs on CPU inside your own browser session."
)

st.subheader("What the pipeline does")
st.markdown(
    """
    1. **Data** â€” choose the small CC BY 4.0 demo sample or upload your own CSV/Excel/Parquet file,
       map columns and inspect data quality.
    2. **Train** â€” engineer leakage-free lag features, estimate price elasticity with fixed effects
       while excluding stockout-censored rows, compare seasonal naive / linear / LightGBM with
       rolling-origin backtests, and compute P10/P50/P90 quantile forecasts and SHAP drivers.
    3. **Forecast** â€” generate horizon demand forecasts at reference or user-planned prices.
    4. **Optimize** â€” solve an open-source MILP (CBC) that picks one price-ladder price per store
       and allocates limited warehouse stock to maximize expected profit over
       low / medium / high demand scenarios.
    5. **Performance** â€” review backtest metrics, actual-vs-forecast plots, elasticity and sensitivity.
    """
)

st.info(
    f"**Resource limits:** CPU only, â‰¤1 GB memory, uploads capped at {MAX_UPLOAD_MB} MB "
    f"and {MAX_UPLOAD_ROWS:,} rows. No model trains automatically on startup; all data and "
    "models live only in this session and are never written to disk."
)

with st.expander("Data license and synthetic assumptions"):
    st.markdown(
        "Demo data derived from [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) "
        "(Dingdong-Inc, CC BY 4.0; 96 complete storeâ€“product series Ã— 90 days = 8,640 rows). "
        "Sales are normalized and some are censored by stockouts. `unit_cost_synthetic`, "
        "warehouse stock, store capacity and salvage value are **synthetic configurable "
        "assumptions**, so all expected profits and simulated lifts are decision-support "
        "estimates, not realized results."
    )

st.caption(f"Active data source: **{choice}** â€” use the sidebar to switch.")

