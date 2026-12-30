"""Train page: elasticity, leakage-free forecasting comparison and SHAP drivers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.state import DEMO_BUNDLE, DEMO_METRICS, init_state, synthetic_warning  # noqa: E402
from app.ui import require_panel, source_selector  # noqa: E402

init_state()
choice = source_selector()
st.title("Train")
st.markdown(
    "We estimate price elasticity on uncensored days (excluding full-day stockouts), "
    "then compare a seasonal naive baseline, a linear model and LightGBM using "
    "strictly chronological splits and rolling-origin backtests. No future sales ever "
    "enter a feature; models train only when you press a button."
)
synthetic_warning()
panel = require_panel()

st.caption(
    f"Session data: {len(panel):,} rows Â· {panel['dt'].min().date()} to {panel['dt'].max().date()} Â· "
    f"{panel['censored'].mean():.1%} stockout-censored rows excluded from training targets"
)

col1, col2 = st.columns(2)
with col1:
    train_clicked = st.button("Train model on this session's data", type="primary")
with col2:
    load_demo_clicked = (
        st.button("Load pre-trained demo model (fast)")
        if choice == "Demo data" and DEMO_BUNDLE.exists()
        else False
    )

if load_demo_clicked:
    try:
        st.session_state["bundle"] = joblib.load(DEMO_BUNDLE)
        if DEMO_METRICS.exists():
            st.session_state["elasticity"] = json.loads(
                DEMO_METRICS.read_text(encoding="utf-8")
            )["elasticity"]
        st.session_state["forecast"] = None
        st.session_state["opt_info"] = None
        st.success("Loaded the pre-trained demo model (no training performed).")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load the demo model: {exc}")

if train_clicked:
    try:
        from pricing_opt.elasticity import estimate_price_elasticity
        from pricing_opt.models import train_forecast_bundle

        with st.spinner("Estimating price elasticity and training forecasts (CPU)..."):
            elasticity = estimate_price_elasticity(panel)
            bundle = train_forecast_bundle(panel, elasticity, backtest_folds=3)
        st.session_state["elasticity"] = elasticity
        st.session_state["bundle"] = bundle
        st.session_state["forecast"] = None
        st.session_state["opt_info"] = None
        st.success(
            f"Training complete: elasticity {elasticity['elasticity']:.3f}, "
            f"trained on {bundle.n_train_rows:,} uncensored rows."
        )
    except Exception as exc:  # noqa: BLE001
        st.error(
            f"Training failed: {exc}. Ensure enough dates, series and uncensored price variation."
        )

bundle = st.session_state.get("bundle")
if bundle is None:
    st.info("Press one of the buttons above to get a model, then continue to **Forecast**.")
    st.stop()

elasticity = st.session_state.get("elasticity") or bundle.elasticity
st.subheader("Estimated price elasticity")
m1, m2, m3 = st.columns(3)
m1.metric("Elasticity (logâ€“log)", f"{elasticity['elasticity']:.3f}")
m2.metric("95% CI low", f"{elasticity['ci95_low']:.3f}")
m3.metric("95% CI high", f"{elasticity['ci95_high']:.3f}")
st.caption(
    f"{elasticity['method']}; {elasticity['n_rows_used']:,} uncensored rows, "
    f"{elasticity['n_censored_excluded']:,} censored rows excluded, "
    f"{elasticity['n_invalid_price_excluded']:,} invalid prices excluded. "
    + elasticity["note"]
)

st.subheader("Holdout metrics (chronological test period, uncensored rows)")
metrics = bundle.metrics
test_m = metrics["lightgbm_test_uncensored"]
naive_m = metrics["seasonal_naive_test_uncensored"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("LightGBM WAPE", f"{test_m['wape']:.3f}", delta=f"{test_m['wape'] - naive_m['wape']:+.3f} vs naive")
c2.metric("LightGBM RMSE", f"{test_m['rmse']:.3f}")
c3.metric("Bias", f"{test_m['bias']:+.3f}")
c4.metric("Naive WAPE", f"{naive_m['wape']:.3f}")
st.caption(
    f"Train/validation end: {bundle.train_end} / {bundle.val_end}; test end: {bundle.test_end}. "
    "Lower WAPE and RMSE are better; bias is mean(forecast âˆ’ actual)."
)

st.subheader("Rolling-origin backtest (mean across expanding time folds)")
backtest = bundle.backtest
summary = (
    backtest[backtest["subset"] == "uncensored"]
    .groupby("model")[["wape", "rmse", "bias", "mae"]]
    .mean()
    .reset_index()
)
st.dataframe(summary.style.format({"wape": "{:.4f}", "rmse": "{:.4f}", "bias": "{:+.4f}", "mae": "{:.4f}"}), width="stretch")
st.bar_chart(summary.set_index("model")["wape"], width="stretch")

# SHAP drivers
try:
    from pricing_opt.models import shap_feature_importance

    with st.spinner("Computing SHAP feature importance on a small sample..."):
        shap_df = shap_feature_importance(bundle, panel, max_rows=150)
    st.subheader("What drives the forecast? (mean |SHAP|)")
    fig = px.bar(shap_df.head(12), x="mean_abs_shap", y="feature", orientation="h", title="Top forecast drivers")
    fig.update_layout(yaxis={"categoryarray": shap_df.head(12)["feature"].tolist()[::-1]}, height=380)
    st.plotly_chart(fig, width="stretch")
except Exception as exc:  # noqa: BLE001
    st.caption(f"SHAP explanation unavailable for this model: {exc}")

# Demo actual vs forecast plot (precomputed artifact)
if DEMO_METRICS.exists():
    demo_results = json.loads(DEMO_METRICS.read_text(encoding="utf-8"))
    daily = pd.DataFrame(demo_results["actual_vs_forecast"])
    if not daily.empty:
        st.subheader("Demo holdout: actual vs forecast daily mean sales")
        fig = px.line(daily, x="dt", y=["sale_amount", "forecast"], labels={"value": "Normalized sales", "variable": "Series"})
        st.plotly_chart(fig, width="stretch")

