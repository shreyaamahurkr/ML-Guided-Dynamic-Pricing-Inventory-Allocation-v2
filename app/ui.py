"""Shared Streamlit UI components with plain-language explanations."""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from app.state import MAX_UPLOAD_MB, MAX_UPLOAD_ROWS

TEMPLATE_CSV = """date,store_id,product_id,units_sold,price,promotion,stock,unit_cost
2024-01-01,S1,P1,12,2.50,0,30,1.40
2024-01-02,S1,P1,15,2.50,0,28,1.40
2024-01-03,S1,P1,19,2.25,1,25,1.40
2024-01-01,S2,P1,8,2.50,0,20,1.40
2024-01-02,S2,P1,9,2.25,1,19,1.40
2024-01-03,S2,P1,11,2.50,0,18,1.40
"""


def source_selector() -> str:
    """Sidebar radio for Demo data vs Use my data with privacy warning."""
    with st.sidebar:
        st.header("Data source")
        choice = st.radio(
            "Choose how to provide data",
            ["Demo data", "Use my data"],
            key="source_kind",
            help="Demo data is a tiny derived CC BY 4.0 sample; 'Use my data' processes your upload only in this session.",
        )
        st.divider()
        st.caption(
            "Privacy: uploads stay in this session's memory only. No files are saved to disk "
            "or shared between users. Do not upload confidential or regulated data."
        )
    return choice


def read_uploaded_file(uploaded) -> pd.DataFrame | None:
    """Read a size- and row-capped CSV / Excel / Parquet upload with clear errors."""
    limit_bytes = MAX_UPLOAD_MB * 1024 * 1024
    if uploaded.size > limit_bytes:
        st.error(
            f"File is {uploaded.size / 1024 / 1024:.1f} MB, above the {MAX_UPLOAD_MB} MB limit. "
            "Aggregate or shorten your file and try again."
        )
        return None
    suffix = uploaded.name.lower().rsplit(".", 1)[-1]
    try:
        if suffix == "csv":
            df = pd.read_csv(io.BytesIO(uploaded.getvalue()), nrows=MAX_UPLOAD_ROWS + 1)
        elif suffix in ("xlsx", "xls"):
            df = pd.read_excel(io.BytesIO(uploaded.getvalue()), nrows=MAX_UPLOAD_ROWS + 1)
        elif suffix == "parquet":
            df = pd.read_parquet(io.BytesIO(uploaded.getvalue()))
        else:
            st.error("Unsupported file type. Upload a .csv, .xlsx, .xls or .parquet file.")
            return None
    except Exception as exc:  # noqa: BLE001 - user-facing error handling
        st.error(f"Could not read the file: {exc}")
        return None
    if len(df) > MAX_UPLOAD_ROWS:
        st.error(
            f"File has more than {MAX_UPLOAD_ROWS:,} rows. Keep at most {MAX_UPLOAD_ROWS:,} rows "
            "so the app stays within its CPU and 1 GB memory budget."
        )
        return None
    if df.empty:
        st.error("The uploaded file has no data rows.")
        return None
    return df


def template_download() -> None:
    with st.expander("Download a CSV template / required columns"):
        st.markdown(
            "Required: **date**, **store**, **product**, **units_sold**, **price**. "
            "Optional: **promotion**, **stock**, **unit_cost**. "
            "One row per storeâ€“productâ€“day is ideal; transaction-level rows are aggregated automatically."
        )
        st.download_button(
            "Download template CSV",
            data=TEMPLATE_CSV.encode("utf-8"),
            file_name="pricing_upload_template.csv",
            mime="text/csv",
        )


def show_quality_report(audit: dict) -> None:
    st.subheader("Data quality checks")
    cols = st.columns(4)
    cols[0].metric("Rows", f"{audit['rows']:,}")
    cols[1].metric("Storeâ€“product series", f"{audit['series']:,}")
    cols[2].metric("Duplicate keys", audit["duplicate_keys"])
    cols[3].metric("Null cells", audit["null_cells"])
    st.caption(
        f"Date range: {audit['date_min']} â†’ {audit['date_max']} "
        f"({audit['unique_dates']} distinct dates) Â· "
        f"Stores: {audit['stores']} Â· Products: {audit['products']} Â· "
        f"Mean units: {audit['units_mean']:.3f} Â· Zero-sale rows: {audit['units_zero_pct']:.1%}"
    )
    if audit["duplicate_keys"] > 0 or audit["bad_dates"] > 0 or audit["units_negative_rows"] > 0:
        st.warning(
            f"Found {audit['duplicate_keys']} duplicate keys, {audit['bad_dates']} invalid dates "
            f"and {audit['units_negative_rows']} negative unit rows. Clean these before training."
        )
    if audit["unique_dates"] < 25:
        st.warning(
            "Fewer than 25 distinct dates: rolling-origin backtests and reliable forecasting "
            "need a longer daily history."
        )


def require_panel():
    """Return current session panel or show a helpful prompt and stop."""
    panel = st.session_state.get("panel")
    if panel is None:
        st.info("Go to the **Data** page to load demo data or upload your file first.")
        st.stop()
    return panel


def require_bundle():
    bundle = st.session_state.get("bundle")
    if bundle is None:
        st.info("Train a model (or load the pre-trained demo model) on the **Train** page first.")
        st.stop()
    return bundle

