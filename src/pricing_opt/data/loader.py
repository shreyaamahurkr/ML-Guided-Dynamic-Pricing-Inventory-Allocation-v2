"""Adapters that convert heterogeneous retail files into the canonical panel schema."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pricing_opt.data.schema import suggest_mapping, validate_mapping

CANONICAL_COLUMNS = [
    "dt",
    "store_id",
    "product_id",
    "sale_amount",
    "effective_price",
    "promo_flag",
    "stockout_hours",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
    "unit_cost_synthetic",
    "censored",
]

CENSORING_THRESHOLD_HOURS = 16


def _as_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def from_freshretailnet(
    df: pd.DataFrame,
    *,
    base_price_index: float = 1.0,
    censoring_threshold_hours: int = CENSORING_THRESHOLD_HOURS,
) -> pd.DataFrame:
    """Normalize a FreshRetailNet-50K-style frame into the canonical panel."""
    out = pd.DataFrame(index=df.index)
    out["dt"] = pd.to_datetime(df["dt"])
    out["store_id"] = _as_code(df["store_id"])
    out["product_id"] = _as_code(df["product_id"])
    out["sale_amount"] = pd.to_numeric(df["sale_amount"], errors="coerce").fillna(0.0)
    discount = pd.to_numeric(df["discount"], errors="coerce")
    discount = discount.where(discount > 0)  # discount == 0 is invalid in FRN
    out["effective_price"] = discount * float(base_price_index)
    out["promo_flag"] = (
        (discount < 1.0) | (pd.to_numeric(df.get("activity_flag", 0), errors="coerce") == 1)
    ).fillna(False).astype(int)
    stockout = pd.to_numeric(df.get("stock_hour6_22_cnt", 0), errors="coerce").fillna(0.0)
    out["stockout_hours"] = stockout
    out["holiday_flag"] = pd.to_numeric(df.get("holiday_flag", 0), errors="coerce").fillna(0)
    out["activity_flag"] = pd.to_numeric(df.get("activity_flag", 0), errors="coerce").fillna(0)
    for col in ("precpt", "avg_temperature", "avg_humidity", "avg_wind_level"):
        out[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    if "unit_cost_synthetic" in df.columns:
        out["unit_cost_synthetic"] = pd.to_numeric(
            df["unit_cost_synthetic"], errors="coerce"
        )
    else:
        out["unit_cost_synthetic"] = np.nan
    out["censored"] = (stockout >= censoring_threshold_hours).astype(int)
    return out


def from_mapped_upload(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
    *,
    synthetic_cost_ratio: float = 0.675,
    censoring_threshold_hours: int = CENSORING_THRESHOLD_HOURS,
) -> pd.DataFrame:
    """Normalize an uploaded frame using explicit column mappings.

    Required canonical fields: date, product, store, units_sold, price.
    Price may be an absolute price; it is normalized to a price index by dividing by
    the per-(store, product) median price so that all downstream logic is unit-free.
    """
    validate_mapping(mapping, df.columns)
    out = pd.DataFrame(index=df.index)
    out["dt"] = pd.to_datetime(df[mapping["date"]], errors="coerce")
    out["store_id"] = _as_code(df[mapping["store"]])
    out["product_id"] = _as_code(df[mapping["product"]])
    out["sale_amount"] = pd.to_numeric(df[mapping["units_sold"]], errors="coerce").fillna(0.0)
    raw_price = pd.to_numeric(df[mapping["price"]], errors="coerce")
    medians = raw_price.groupby([out["store_id"], out["product_id"]]).transform("median")
    medians = medians.where(medians > 0)
    out["effective_price"] = (raw_price / medians).where(raw_price > 0)
    promo_col = mapping.get("promotion")
    if promo_col:
        promo = df[promo_col]
        if pd.api.types.is_numeric_dtype(promo):
            out["promo_flag"] = (pd.to_numeric(promo, errors="coerce") != 0).astype(int)
        else:
            out["promo_flag"] = promo.astype(str).str.strip().str.lower().isin(
                {"1", "true", "yes", "y", "promo", "promotion", "sale"}
            ).astype(int)
    else:
        out["promo_flag"] = (out["effective_price"] < 1.0).fillna(False).astype(int)
    stock_col = mapping.get("stock")
    if stock_col:
        stock = pd.to_numeric(df[stock_col], errors="coerce")
        # FRN-style hourly stockout counts (>0 means some hours out of stock).
        if stock.max() <= 16:
            out["stockout_hours"] = stock.fillna(0.0)
            out["censored"] = (out["stockout_hours"] >= censoring_threshold_hours).astype(int)
        else:
            out["censored"] = (stock <= 0).fillna(False).astype(int)
            out["stockout_hours"] = np.where(out["censored"] == 1, 16.0, 0.0)
    else:
        out["stockout_hours"] = 0.0
        out["censored"] = 0
    for canonical in ("holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"):
        out[canonical] = np.nan
    cost_col = mapping.get("unit_cost")
    if cost_col:
        unit_cost = pd.to_numeric(df[cost_col], errors="coerce")
        cost_median = unit_cost / raw_price.where(raw_price > 0)
        out["unit_cost_synthetic"] = cost_median.groupby(
            [out["store_id"], out["product_id"]]
        ).transform("median")
        out["unit_cost_synthetic"] = out["unit_cost_synthetic"].fillna(synthetic_cost_ratio)
    else:
        out["unit_cost_synthetic"] = float(synthetic_cost_ratio)
    return out


def from_transactions(df: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    """Aggregate transaction-level data (e.g. Online Retail II) to a daily panel."""
    required = ("date", "product", "units_sold", "price")
    if any(not mapping.get(field) for field in required):
        raise ValueError("Transaction adapter requires date, product, units_sold and price mappings")
    work = pd.DataFrame(
        {
            "dt": pd.to_datetime(df[mapping["date"]], errors="coerce").dt.normalize(),
            "store_id": _as_code(df[mapping["store"]]) if mapping.get("store") else "ALL",
            "product_id": _as_code(df[mapping["product"]]),
            "sale_amount": pd.to_numeric(df[mapping["units_sold"]], errors="coerce").fillna(0.0),
            "raw_price": pd.to_numeric(df[mapping["price"]], errors="coerce"),
        }
    )
    work = work[
        work["dt"].notna()
        & (work["sale_amount"] > 0)
        & (work["raw_price"] > 0)
    ]
    if work.empty:
        raise ValueError("No valid positive-quantity, positive-price rows after cleaning")
    agg = (
        work.groupby(["dt", "store_id", "product_id"], as_index=False)
        .agg(sale_amount=("sale_amount", "sum"), raw_price=("raw_price", "median"))
        .sort_values(["store_id", "product_id", "dt"])
        .reset_index(drop=True)
    )
    return from_mapped_upload(
        agg,
        {
            "date": "dt",
            "store": "store_id",
            "product": "product_id",
            "units_sold": "sale_amount",
            "price": "raw_price",
            "promotion": None,
            "stock": None,
            "unit_cost": None,
        },
    )


def load_and_normalize(
    df: pd.DataFrame,
    *,
    mapping: dict[str, str | None] | None = None,
    uploaded: bool = False,
    synthetic_cost_ratio: float = 0.675,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Detect FRN schema or apply a user mapping, then return canonical data + notes."""
    frn_columns = {"dt", "store_id", "product_id", "sale_amount", "discount"}
    if not uploaded and frn_columns.issubset(df.columns):
        panel = from_freshretailnet(df)
        notes = {"source_format": "FreshRetailNet-50K", "mapping": None}
    else:
        mapping = mapping or suggest_mapping(df.columns)
        validate_mapping(mapping, df.columns)
        # Transaction files have many non-unique (date, store, product) rows.
        keys = [mapping["date"], mapping["store"], mapping["product"]]
        if df.duplicated(keys).mean() > 0.05:
            panel = from_transactions(df, mapping)
            notes = {"source_format": "transaction_aggregated", "mapping": mapping}
        else:
            panel = from_mapped_upload(
                df, mapping, synthetic_cost_ratio=synthetic_cost_ratio
            )
            notes = {"source_format": "mapped_daily_panel", "mapping": mapping}
    panel = panel.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
    return panel, notes


def fill_synthetic_cost(
    panel: pd.DataFrame,
    *,
    ratio_min: float = 0.55,
    ratio_max: float = 0.80,
    seed: int = 42,
) -> pd.DataFrame:
    """Add clearly labeled synthetic unit costs where missing (seeded by product)."""
    out = panel.copy()
    if out["unit_cost_synthetic"].notna().all():
        return out
    rng = np.random.default_rng(seed)
    products = sorted(out["product_id"].unique().tolist())
    ratios = rng.uniform(ratio_min, ratio_max, size=len(products))
    base_prices = out.groupby("product_id")["effective_price"].median()
    cost_map = {
        product: float(base_prices.get(product, 1.0)) * ratio
        for product, ratio in zip(products, ratios, strict=True)
    }
    missing = out["unit_cost_synthetic"].isna()
    out.loc[missing, "unit_cost_synthetic"] = out.loc[missing, "product_id"].map(cost_map)
    return out
