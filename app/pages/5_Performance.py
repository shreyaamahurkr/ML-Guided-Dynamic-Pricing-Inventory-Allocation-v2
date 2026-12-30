"""Performance page: backtests, plots, elasticity, SHAP and local benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.state import BENCHMARK_METRICS, DEMO_METRICS, init_state, synthetic_warning  # noqa: E402
from app.ui import require_bundle, source_selector  # noqa: E402

init_state()
source_selector()
st.title("Performance")
st.markdown(
    "Honest out-of-sample diagnostics: chronological holdout metrics, rolling-origin "
    "backtests, actual-vs-forecast comparison, elasticity and documented limitations."
)
synthetic_warning()
bundle = require_bundle()

st.subheader("Rolling-origin backtest comparison")
bt = bundle.backtest
summary = (
    bt[bt["subset"] == "uncensored"]
    .groupby("model")[["wape", "rmse", "bias", "mae"]]
    .mean()
    .reset_index()
)
st.dataframe(summary.round(4), width="stretch", hide_index=True)
st.caption("WAPE = weighted absolute percentage error; bias = mean(forecast âˆ’ actual). Lower WAPE/RMSE is better.")

st.subheader("Per-fold details")
st.dataframe(bt.round(4), width="stretch", hide_index=True)

if DEMO_METRICS.exists():
    demo = json.loads(DEMO_METRICS.read_text(encoding="utf-8"))
    daily = pd.DataFrame(demo["actual_vs_forecast"])
    if not daily.empty:
        st.subheader("Demo holdout: actual vs forecast daily mean sales")
        fig = px.line(
            daily,
            x="dt",
            y=["sale_amount", "forecast"],
            labels={"value": "Normalized sales", "variable": "Series"},
        )
        st.plotly_chart(fig, width="stretch")
    st.subheader("Demo SHAP feature drivers")
    shap_df = pd.DataFrame(demo["shap_top10"])
    if not shap_df.empty:
        st.plotly_chart(
            px.bar(shap_df, x="mean_abs_shap", y="feature", orientation="h", title="Top 10 drivers"),
            width="stretch",
        )

if BENCHMARK_METRICS.exists():
    with st.expander("Local ~1M-row benchmark results (not committed to GitHub)"):
        bm = json.loads(BENCHMARK_METRICS.read_text(encoding="utf-8"))
        st.caption(
            f"{bm['rows']:,} rows Â· {bm['series']:,} complete series Â· "
            f"elasticity {bm['elasticity']['elasticity']:.3f} "
            f"(95% CI {bm['elasticity']['ci95_low']:.3f} to {bm['elasticity']['ci95_high']:.3f})"
        )
        st.json(bm["test_metrics"])

st.subheader("Known limitations")
st.markdown(
    """
    - **Censored demand:** full-day stockout rows are excluded from model training and metrics;
      partial-day stockouts can still understate true demand.
    - **Short window:** the 90-day FreshRetailNet training window limits long-seasonality estimation.
    - **Normalized units:** sales are normalized quantities and discounts are multipliers, not
      currency prices; the price ladder uses a synthetic reference index of 1.0.
    - **Counterfactual demand:** demand at each candidate price uses a constant-elasticity
      scaling of quantile forecasts rather than re-training ML per price.
    - **Synthetic economics:** unit cost, warehouse stock, capacity and salvage are assumptions;
      expected profit and lift are simulated estimates, not realized outcomes.
    """
)

