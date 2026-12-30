"""Forecast page: generate P10/P50/P90 demand forecasts at planned prices."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.state import download_csv_button, init_state, synthetic_warning  # noqa: E402
from app.ui import require_bundle, require_panel, source_selector  # noqa: E402

init_state()
source_selector()
st.title("Forecast")
st.markdown(
    "Generate storeâ€“product demand forecasts for the next days with **P10 / P50 / P90** "
    "quantiles. Quantile forecasts feed the low / medium / high demand scenarios in **Optimize**. "
    "Forecasts are generated recursively: each predicted day becomes the lag history for the next."
)
synthetic_warning()
panel = require_panel()
bundle = require_bundle()

with st.expander("Planned price and promotion inputs (optional)"):
    st.markdown(
        "By default, the last observed price and promotion are carried forward, and weather / "
        "holiday flags are held at their last observed values (future weather is unknown). "
        "Override the planned price index here to see how demand changes under your pricing plan."
    )
    override_price = st.checkbox("Override planned price for all stores")
    planned_price = None
    if override_price:
        last_price = float(panel["effective_price"].median())
        planned_price = st.number_input(
            "Planned price index",
            min_value=0.1,
            max_value=5.0,
            value=round(last_price, 3),
            step=0.05,
            help="1.0 is the reference price index; FreshRetailNet prices are normalized, not currency.",
        )
    override_promo = st.selectbox(
        "Planned promotion",
        ["Keep last observed", "No promotion (0)", "Promotion (1)"],
    )
    planned_promo = None if override_promo.startswith("Keep") else int(override_promo.endswith("(1)"))

horizon = st.number_input("Forecast horizon (days)", min_value=1, max_value=14, value=7)
if st.button("Generate forecast", type="primary"):
    try:
        from pricing_opt.models import forecast_horizon

        with st.spinner("Forecasting next days..."):
            fc = forecast_horizon(
                bundle,
                panel,
                horizon=int(horizon),
                planned_price=planned_price,
                planned_promo=planned_promo,
            )
        st.session_state["forecast"] = fc
        st.session_state["forecast_params"] = {
            "horizon": int(horizon),
            "planned_price": planned_price,
            "planned_promo": planned_promo,
        }
        st.session_state["opt_info"] = None
        st.success(f"Generated {len(fc):,} storeâ€“productâ€“day forecast rows.")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Forecast failed: {exc}")

fc = st.session_state.get("forecast")
if fc is None:
    st.info("Press **Generate forecast** to create a demand forecast.")
    st.stop()

st.subheader("Forecast summary")
st.caption(
    f"Horizon: {fc['dt'].min().date()} â†’ {fc['dt'].max().date()} Â· "
    f"{fc['store_id'].nunique()} stores Â· {fc['product_id'].nunique()} products Â· "
    "P10 = low, P50 = medium, P90 = high demand scenario"
)
daily = fc.groupby("dt", as_index=False)[["p10", "p50", "p90"]].sum()
fig = px.line(
    daily.melt(id_vars="dt", var_name="quantile", value_name="units"),
    x="dt",
    y="units",
    color="quantile",
    title="Total forecast demand by day",
)
st.plotly_chart(fig, width="stretch")

st.subheader("Forecast rows (sample)")
st.dataframe(fc.head(200), width="stretch")
download_csv_button(fc, "demand_forecast.csv", "Download full forecast CSV")

