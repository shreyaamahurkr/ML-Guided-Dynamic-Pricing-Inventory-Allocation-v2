"""Canonical schemas and data-quality checks."""

from __future__ import annotations

from typing import Any

import pandas as pd

SOURCE_COLUMNS = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
    "dt",
    "sale_amount",
    "hours_sale",
    "stock_hour6_22_cnt",
    "hours_stock_status",
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
]

LIST_COLUMNS = ("hours_sale", "hours_stock_status")

CANONICAL_ALIASES: dict[str, list[str]] = {
    "date": ["date", "dt", "day", "invoice_date", "order_date"],
    "product": ["product_id", "item_id", "stockcode", "sku", "product"],
    "store": ["store_id", "store", "location_id", "country"],
    "units_sold": ["units_sold", "sale_amount", "units", "quantity", "move", "qty"],
    "price": ["price", "unit_price", "sell_price", "retail_price"],
    "promotion": ["promotion", "promo", "activity_flag", "sale", "discount_flag"],
    "stock": ["stock", "stock_hour6_22_cnt", "inventory"],
    "unit_cost": ["unit_cost", "cost", "unit_cost_synthetic"],
}


def _normalize(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def suggest_mapping(columns: list[str] | pd.Index) -> dict[str, str | None]:
    """Suggest canonical mappings from source column names."""
    normalized = {_normalize(c): c for c in columns}
    mapping: dict[str, str | None] = {}
    for canonical, aliases in CANONICAL_ALIASES.items():
        mapping[canonical] = next(
            (normalized[_normalize(a)] for a in aliases if _normalize(a) in normalized), None
        )
    return mapping


def validate_mapping(mapping: dict[str, str | None], columns: list[str] | pd.Index) -> None:
    """Validate that required canonical fields are mapped to existing columns."""
    required = ("date", "product", "store", "units_sold", "price")
    missing = [field for field in required if not mapping.get(field)]
    if missing:
        raise ValueError(f"Missing required column mapping for: {', '.join(missing)}")
    available = set(map(str, columns))
    invalid = [
        f"{field} -> {col}"
        for field, col in mapping.items()
        if col is not None and col not in available
    ]
    if invalid:
        raise ValueError(f"Mapped columns not found in data: {', '.join(invalid)}")


def audit_frame(
    df: pd.DataFrame,
    *,
    date_col: str = "dt",
    product_col: str = "product_id",
    store_col: str = "store_id",
    units_col: str = "sale_amount",
    discount_col: str | None = "discount",
    stockout_col: str | None = "stock_hour6_22_cnt",
) -> dict[str, Any]:
    """Return a plain-language-friendly audit summary for a store-product-day panel."""
    keys = [store_col, product_col, date_col]
    dates = pd.to_datetime(df[date_col], errors="coerce")
    report: dict[str, Any] = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "null_cells": int(df.isna().sum().sum()),
        "bad_dates": int(dates.isna().sum()),
        "duplicate_keys": int(df.duplicated(keys).sum()),
        "date_min": str(dates.min().date()) if dates.notna().any() else None,
        "date_max": str(dates.max().date()) if dates.notna().any() else None,
        "unique_dates": int(dates.nunique()),
        "stores": int(df[store_col].nunique()),
        "products": int(df[product_col].nunique()),
        "series": int(df.groupby([store_col, product_col], dropna=False).ngroups),
        "units_min": float(df[units_col].min()),
        "units_max": float(df[units_col].max()),
        "units_mean": float(df[units_col].mean()),
        "units_zero_pct": float((df[units_col] == 0).mean()),
        "units_negative_rows": int((df[units_col] < 0).sum()),
    }
    series_lengths = df.groupby([store_col, product_col], dropna=False).size()
    report["series_length_distribution"] = {
        str(length): int(count) for length, count in series_lengths.value_counts().items()
    }
    if discount_col and discount_col in df.columns:
        disc = pd.to_numeric(df[discount_col], errors="coerce")
        report["discount_min"] = float(disc.min())
        report["discount_max"] = float(disc.max())
        report["discount_lt1_pct"] = float((disc < 1.0).mean())
        report["discount_invalid_rows"] = int((disc <= 0).sum())
    if stockout_col and stockout_col in df.columns:
        so = pd.to_numeric(df[stockout_col], errors="coerce")
        report["stockout_row_pct"] = float((so > 0).mean())
        report["full_day_stockout_pct"] = float((so >= 16).mean())
    return report
