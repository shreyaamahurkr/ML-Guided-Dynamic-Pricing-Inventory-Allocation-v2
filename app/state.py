"""Session-scoped state helpers and resource limits for the Streamlit app."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MAX_UPLOAD_MB = 25
MAX_UPLOAD_ROWS = 200_000
DEMO_CSV = ROOT / "data" / "demo" / "frn50k_demo_sample.csv"
DEMO_BUNDLE = ROOT / "artifacts" / "models" / "demo_bundle.joblib"
DEMO_METRICS = ROOT / "artifacts" / "reports" / "phase2_metrics.json"
BENCHMARK_METRICS = ROOT / "artifacts" / "reports" / "benchmark_metrics.json"

STATE_KEYS = (
    "active_source_kind",
    "raw_df",
    "panel",
    "notes",
    "mapping",
    "bundle",
    "elasticity",
    "forecast",
    "forecast_params",
    "opt_inputs",
    "opt_info",
    "opt_recommendations",
    "opt_demand",
    "opt_checks",
    "sensitivity"
)


def init_state() -> None:
    """Initialize per-session keys (never shared between users)."""
    for key in STATE_KEYS:
        if key not in st.session_state:
            st.session_state[key] = None
    if st.session_state["active_source_kind"] is None:
        st.session_state["active_source_kind"] = "Demo data"


def clear_model_results() -> None:
    for key in ("bundle", "elasticity", "forecast", "opt_inputs", "opt_info",
                "opt_recommendations", "opt_demand", "opt_checks", "sensitivity"):
        st.session_state[key] = None


def load_demo_panel():
    """Load the small derived CC BY 4.0 demo sample into this session."""
    import pandas as pd

    from pricing_opt.data.loader import load_and_normalize

    df = pd.read_csv(DEMO_CSV)
    panel, notes = load_and_normalize(df)
    st.session_state["raw_df"] = df
    st.session_state["panel"] = panel
    st.session_state["notes"] = notes
    st.session_state["mapping"] = None
    return panel, notes


def download_csv_button(df, filename: str, label: str) -> None:
    st.download_button(
        label=label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv"
    )


def synthetic_warning() -> None:
    st.warning(
        "**Synthetic assumptions:** unit cost, warehouse stock, store capacity and salvage value "
        "are configurable assumptions (not observed data). All expected profits and simulated "
        "lifts are decision-support estimates, not realized business results."
    )

