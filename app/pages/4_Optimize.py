"""Optimize page: MILP price ladder + warehouse stock allocation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.state import download_csv_button, init_state, synthetic_warning  # noqa: E402
from app.ui import require_panel, source_selector  # noqa: E402

init_state()
choice = source_selector()
st.title("Optimize")
st.markdown(
    "The MILP chooses **one price from the ladder per store** and allocates **limited warehouse "
    "stock** to maximize expected profit across low / medium / high demand scenarios. "
    "See `docs/formulation.md` for the complete equations."
)
synthetic_warning()
panel = require_panel()
if st.session_state.get("forecast") is None:
    st.info("Generate a forecast on the **Forecast** page first.")
    st.stop()
fc = st.session_state["forecast"]
elasticity = (st.session_state.get("elasticity") or {}).get("elasticity", -1.0)

st.subheader("Editable planning inputs")
products = sorted(fc["product_id"].unique().tolist())
product_id = st.selectbox("Product to optimize", products, index=0)

col1, col2 = st.columns(2)
with col1:
    ladder_text = st.text_input(
        "Price ladder multipliers (relative to reference price)",
        value="0.85, 0.90, 0.95, 1.00, 1.05, 1.10",
        help="Comma-separated positive multipliers; bounds, min margin and max price change filter them.",
    )
    elasticity_override = st.number_input(
        "Elasticity (override)",
        value=float(elasticity),
        min_value=-5.0,
        max_value=-0.05,
        step=0.05,
        format="%.3f",
    )
    min_margin = st.number_input("Minimum gross margin", 0.0, 0.9, 0.10, 0.01)
    max_price_change = st.number_input("Max price change vs reference", 0.01, 0.5, 0.15, 0.01)
with col2:
    scenario_weights = {
        "low": st.number_input("Low demand weight", 0.0, 1.0, 0.25, 0.05),
        "medium": st.number_input("Medium demand weight", 0.0, 1.0, 0.50, 0.05),
        "high": st.number_input("High demand weight", 0.0, 1.0, 0.25, 0.05),
    }
    warehouse_multiplier = st.number_input(
        "Synthetic warehouse stock (Ã— total P50 demand)", 0.1, 3.0, 1.10, 0.1
    )
    capacity_multiplier = st.number_input(
        "Synthetic store capacity (Ã— store P90 demand)", 0.5, 4.0, 1.50, 0.1
    )
    salvage_ratio = st.number_input(
        "Synthetic salvage value (Ã— unit cost)", 0.0, 1.0, 0.40, 0.05
    )

if st.button("Run MILP optimizer", type="primary"):
    try:
        from pricing_opt.optimizer import (
            optimize,
            prepare_inputs,
            sensitivity_analysis,
            verify_solution,
        )

        ladder = [float(x.strip()) for x in ladder_text.split(",") if x.strip()]
        inputs = prepare_inputs(
            fc,
            product_id=product_id,
            price_ladder=ladder,
            elasticity=float(elasticity_override),
            scenario_weights=scenario_weights,
            min_margin=float(min_margin),
            max_price_change=float(max_price_change),
            warehouse_multiplier=float(warehouse_multiplier),
            capacity_multiplier=float(capacity_multiplier),
            salvage_ratio=float(salvage_ratio),
        )
        with st.spinner("Solving MILP with CBC..."):
            info, rec, demand = optimize(inputs)
            checks = verify_solution(inputs, rec, demand)
            sensitivity = sensitivity_analysis(inputs)
        st.session_state["opt_inputs"] = inputs
        st.session_state["opt_info"] = info
        st.session_state["opt_recommendations"] = rec
        st.session_state["opt_demand"] = demand
        st.session_state["opt_checks"] = checks
        st.session_state["sensitivity"] = sensitivity
        st.success("Optimization complete; all hard constraints verified.")
    except Exception as exc:  # noqa: BLE001
        st.session_state["opt_info"] = None
        st.error(
            f"Optimization could not produce a feasible plan: {exc} "
            "Adjust the price ladder, margin, max price change or stock assumptions and retry."
        )

info = st.session_state.get("opt_info")
rec = st.session_state.get("opt_recommendations")
if info is None or rec is None:
    st.info("Set parameters and press **Run MILP optimizer**.")
    st.stop()

st.subheader("Expected profit (simulated)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("MILP expected profit", f"{info['objective']:.2f}")
c2.metric("vs reference-price fixed plan", f"{info['expected_profit_lift_vs_reference_price']:+.2f}")
c3.metric("vs best uniform fixed price", f"{info['expected_profit_lift_vs_best_fixed_price']:+.2f}")
c4.metric("Stock used / available", f"{info['warehouse_stock_used']:.1f} / {info['warehouse_stock']:.1f}")
st.caption(
    f"Status: {info['status']} ({info['solver_backend']}, {info['solve_time_seconds']:.3f}s) Â· "
    f"Mean price index: {info['mean_price']:.3f} Â· "
    f"Expected service level: {info['expected_service_level']:.1%} Â· "
    f"Reference baseline profit: {info['reference_price_baseline']['objective']:.2f} Â· "
    f"Best fixed-price baseline profit: {info['best_fixed_price_baseline']['objective']:.2f}"
)

checks = st.session_state["opt_checks"]
st.subheader("Hard constraint verification")
st.dataframe(
    pd.DataFrame([{"constraint": k, "satisfied": v} for k, v in checks.items()]),
    width="stretch",
    hide_index=True,
)

st.subheader("Recommended price and allocation per store")
st.dataframe(rec.round(3), width="stretch")
download_csv_button(rec, "pricing_stock_recommendations.csv", "Download recommendations CSV")

st.subheader("Sensitivity to synthetic assumptions")
sens = st.session_state["sensitivity"]
fig = px.bar(sens, x="variant", y="expected_profit", title="Expected profit by assumption variant")
fig.update_layout(xaxis_title="", yaxis_title="Expected profit (normalized units)")
st.plotly_chart(fig, width="stretch")
st.dataframe(sens.round(3), width="stretch", hide_index=True)

