"""Data page: load demo or upload a file, map columns and inspect quality."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.state import clear_model_results, init_state, load_demo_panel  # noqa: E402
from app.ui import (  # noqa: E402
    read_uploaded_file,
    show_quality_report,
    source_selector,
    template_download,
)

init_state()
choice = source_selector()
st.title("Data")
st.markdown(
    "Pick the built-in demo sample or upload your own retail history. Uploaded files stay "
    "in this session's memory only â€” they are never saved to disk or shared."
)

if choice == "Demo data":
    st.subheader("Demo data (FreshRetailNet-50K derived, CC BY 4.0)")
    st.markdown(
        "8,640 rows Â· 96 complete storeâ€“product series Ã— 90 days Â· 12 stores Â· 8 products. "
        "Real normalized sales, discounts, stockout hours and weather; "
        "`unit_cost_synthetic` is explicitly synthetic."
    )
    demo_loaded = (
        (st.session_state.get("notes") or {}).get("source_format") == "FreshRetailNet-50K"
        and st.session_state.get("active_source_kind") == "Demo data"
    )
    if st.button("Load demo data", type="primary") or not demo_loaded:
        clear_model_results()
        load_demo_panel()
        st.session_state["active_source_kind"] = "Demo data"
        st.success("Demo panel loaded into this session.")
    else:
        st.stop()
else:
    st.subheader("Use my data")
    template_download()
    uploaded = st.file_uploader(
        "Upload CSV, Excel or Parquet",
        type=["csv", "xlsx", "xls", "parquet"],
        help="Maximum 25 MB and 200,000 rows; no upload is stored permanently.",
    )
    if uploaded is None:
        st.info("Upload a file to continue, or switch to **Demo data** in the sidebar.")
        st.stop()
    if (
        st.session_state.get("raw_df") is None
        or st.session_state.get("active_source_kind") != "Use my data"
    ):
        raw = read_uploaded_file(uploaded)
        if raw is None:
            st.stop()
        st.session_state["raw_df"] = raw
        st.session_state["active_source_kind"] = "Use my data"
        st.session_state["mapping"] = None
        st.session_state["panel"] = None
        st.session_state["notes"] = None
        clear_model_results()

    raw = st.session_state["raw_df"]
    st.caption(f"Loaded `{uploaded.name}`: {len(raw):,} rows Ã— {raw.shape[1]} columns")
    with st.expander("Preview first 5 rows"):
        st.dataframe(raw.head(), width="stretch")

    from pricing_opt.data.schema import audit_frame, suggest_mapping

    st.subheader("Column mapping")
    st.markdown(
        "Match your columns to the fields the model needs. Price can be an absolute shelf price "
        "(it is normalized to a price index per storeâ€“product); dates must be parseable."
    )
    default_mapping = suggest_mapping(raw.columns)
    fields = [
        ("date", "Date (required)"),
        ("store", "Store (required)"),
        ("product", "Product (required)"),
        ("units_sold", "Units sold (required)"),
        ("price", "Price (required)"),
        ("promotion", "Promotion flag (optional)"),
        ("stock", "Stock / stockout hours (optional)"),
        ("unit_cost", "Unit cost (optional; synthetic otherwise)"),
    ]
    options = [None, *map(str, raw.columns)]
    mapping = {}
    for field, label in fields:
        current = default_mapping.get(field)
        idx = options.index(current) if current in options else 0
        mapping[field] = st.selectbox(label, options, index=idx, key=f"map_{field}")

    if st.button("Validate and prepare panel", type="primary"):
        try:
            from pricing_opt.data.loader import load_and_normalize

            panel, notes = load_and_normalize(raw, mapping=mapping, uploaded=True)
            st.session_state["panel"] = panel
            st.session_state["notes"] = notes
            st.session_state["mapping"] = mapping
            clear_model_results()
            st.success(f"Prepared {len(panel):,} storeâ€“productâ€“day rows via {notes['source_format']}.")
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            st.error(f"Could not prepare data: {exc}")
            st.stop()

panel = st.session_state.get("panel")
if panel is None:
    st.stop()

from pricing_opt.data.schema import audit_frame  # noqa: E402

audit = audit_frame(
    panel,
    date_col="dt",
    product_col="product_id",
    store_col="store_id",
    units_col="sale_amount",
    stockout_col="stockout_hours",
)
show_quality_report(audit)
st.caption(
    f"Full-day stockout / censored rows: {panel['censored'].mean():.1%} Â· "
    f"Invalid or missing prices: {panel['effective_price'].isna().mean():.1%} Â· "
    f"Price index range: {panel['effective_price'].min():.3f}â€“{panel['effective_price'].max():.3f}"
)
if st.session_state.get("active_source_kind") == "Demo data":
    st.caption(
        "Attribution: derived from FreshRetailNet-50K (Dingdong-Inc, CC BY 4.0); "
        "rows and columns subsetted, `base_price_index`, `promo_flag`, `discount_valid` and "
        "`unit_cost_synthetic` added."
    )

