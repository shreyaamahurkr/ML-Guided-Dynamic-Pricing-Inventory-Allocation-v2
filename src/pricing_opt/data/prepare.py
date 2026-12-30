"""Deterministic benchmark subset and GitHub-safe demo sample generation."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pricing_opt.config import ROOT, load_config
from pricing_opt.data.schema import LIST_COLUMNS, SOURCE_COLUMNS, audit_frame

SCALAR_COLUMNS = [c for c in SOURCE_COLUMNS if c not in LIST_COLUMNS]


def _iter_selected_batches(
    path: str | Path,
    selected_keys: set[tuple[int, int]],
    columns: list[str],
    *,
    batch_size: int = 100_000,
) -> Iterator[pd.DataFrame]:
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        chunk = batch.to_pandas()
        keys = pd.MultiIndex.from_arrays([chunk["store_id"], chunk["product_id"]])
        yield chunk.loc[keys.isin(selected_keys)].copy()


def _add_derived_columns(df: pd.DataFrame, base_price: float) -> pd.DataFrame:
    df = df.copy()
    df["base_price_index"] = base_price
    df["promo_flag"] = ((df["discount"] < 1.0) | (df["activity_flag"] == 1)).astype(int)
    df["discount_valid"] = (df["discount"] > 0).astype(int)
    return df


def _write_subset(
    input_path: Path,
    selected_keys: set[tuple[int, int]],
    output_path: Path,
    *,
    base_price: float,
) -> dict:
    """Write selected rows to parquet and a flat daily CSV in deterministic order."""
    parquet_path = output_path.with_suffix(".parquet")
    csv_path = output_path.with_suffix(".csv")
    chunks = [
        _add_derived_columns(chunk, base_price)
        for chunk in _iter_selected_batches(input_path, selected_keys, SOURCE_COLUMNS)
    ]
    df = pd.concat(chunks, ignore_index=True)
    df = df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
    df.to_parquet(parquet_path, index=False)
    flat_columns = [c for c in df.columns if c not in LIST_COLUMNS]
    df[flat_columns].to_csv(csv_path, index=False)
    return {
        "parquet": str(parquet_path),
        "csv": str(csv_path),
        "rows": int(len(df)),
        "bytes_csv": int(csv_path.stat().st_size),
        "bytes_parquet": int(parquet_path.stat().st_size),
    }


def build_benchmark(
    train_path: str | Path,
    eval_path: str | Path,
    processed_dir: str | Path | None = None,
    cfg: dict | None = None,
) -> dict:
    """Build the ~1M-row local training subset and matching eval subset."""
    cfg = cfg or load_config("synthetic")
    subset_cfg = cfg["benchmark_subset"]
    price_cfg = cfg["price_and_cost"]
    out_dir = Path(processed_dir) if processed_dir else ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = Path(train_path)
    eval_path = Path(eval_path)

    df = pd.read_parquet(train_path, columns=SCALAR_COLUMNS)
    group = df.groupby(["store_id", "product_id"])
    stats = group.agg(
        discount_std=("discount", "std"),
        discount_lt1=("discount", lambda x: (x < 1.0).mean()),
        stockout_rate=("stock_hour6_22_cnt", lambda x: (x > 0).mean()),
        sale_nonzero=("sale_amount", lambda x: (x > 0).mean()),
        city_id=("city_id", "first"),
    ).reset_index()
    product_breadth = (
        stats.groupby("product_id")["store_id"].nunique().rename("product_store_count")
    )
    stats = stats.merge(product_breadth, on="product_id")
    weights = subset_cfg["score_weights"]
    for column in weights:
        values = stats[column].fillna(0.0)
        span = values.max() - values.min()
        stats[f"{column}_norm"] = (values - values.min()) / span if span > 0 else 0.0
    stats["score"] = sum(stats[f"{column}_norm"] * weight for column, weight in weights.items())
    stats = stats.sort_values(
        ["score", "store_id", "product_id"], ascending=[False, True, True]
    ).reset_index(drop=True)
    n_series = int(subset_cfg["n_series"])
    selected = stats.head(n_series)
    selected_keys = set(zip(selected["store_id"], selected["product_id"], strict=True))

    train_meta = _write_subset(
        train_path,
        selected_keys,
        out_dir / "frn50k_train_1m",
        base_price=float(price_cfg["base_price_index"]),
    )
    eval_meta = _write_subset(
        eval_path,
        selected_keys,
        out_dir / "frn50k_eval_subset",
        base_price=float(price_cfg["base_price_index"]),
    )
    subset = pd.read_parquet(train_meta["parquet"], columns=SCALAR_COLUMNS + ["base_price_index", "promo_flag", "discount_valid"])
    audit = audit_frame(subset)
    result = {
        "n_series": n_series,
        "train": train_meta,
        "eval": eval_meta,
        "audit": audit,
    }
    (out_dir / "benchmark_audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def build_demo_sample(
    train_subset_path: str | Path,
    demo_dir: str | Path | None = None,
    cfg: dict | None = None,
) -> dict:
    """Build a small GitHub-safe derived CSV with synthetic product-level unit costs."""
    cfg = cfg or load_config("synthetic")
    demo_cfg = cfg["demo_sample"]
    price_cfg = cfg["price_and_cost"]
    out_dir = Path(demo_dir) if demo_dir else ROOT / "data" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(train_subset_path)
    products = (
        df.groupby("product_id")
        .agg(
            stores=("store_id", "nunique"),
            discount_std=("discount", "std"),
            stockout=("stock_hour6_22_cnt", lambda x: (x > 0).mean()),
        )
        .reset_index()
        .sort_values(["stores", "discount_std", "stockout"], ascending=False)
        .head(int(demo_cfg["products"]))
    )
    product_ids = set(products["product_id"])
    sub = df[df["product_id"].isin(product_ids)].copy()
    store_counts = sub.groupby("store_id")["product_id"].nunique().sort_values(ascending=False)
    store_ids = set(store_counts.head(int(demo_cfg["stores"])).index)
    sub = sub[sub["store_id"].isin(store_ids)].copy()

    lengths = sub.groupby(["store_id", "product_id"]).size()
    complete_keys = set(lengths[lengths == 90].index)
    sub = sub.set_index(["store_id", "product_id"])
    sub = sub.loc[sub.index.isin(complete_keys)].reset_index()

    series_stats = (
        sub.groupby(["store_id", "product_id"])
        .agg(discount_std=("discount", "std"))
        .reset_index()
        .sort_values("discount_std", ascending=False)
        .head(int(demo_cfg["max_series"]))
    )
    keep_keys = set(zip(series_stats["store_id"], series_stats["product_id"], strict=True))
    sub = sub.set_index(["store_id", "product_id"])
    sub = sub.loc[sub.index.isin(keep_keys)].reset_index()
    sub = sub.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)

    # Synthetic product-level unit cost: one cost per product, not per row.
    rng = np.random.default_rng(int(cfg["seed"]))
    unique_products = sorted(sub["product_id"].unique().tolist())
    costs = rng.uniform(
        float(price_cfg["synthetic_unit_cost_ratio_min"]),
        float(price_cfg["synthetic_unit_cost_ratio_max"]),
        size=len(unique_products),
    )
    cost_map = {
        product_id: round(float(price_cfg["base_price_index"]) * float(cost), 4)
        for product_id, cost in zip(unique_products, costs, strict=True)
    }
    sub["unit_cost_synthetic"] = sub["product_id"].map(cost_map)
    sub["synthetic_note"] = "unit_cost_synthetic_for_demo"

    columns = [
        "dt",
        "city_id",
        "store_id",
        "product_id",
        "management_group_id",
        "first_category_id",
        "second_category_id",
        "third_category_id",
        "sale_amount",
        "discount",
        "activity_flag",
        "holiday_flag",
        "stock_hour6_22_cnt",
        "precpt",
        "avg_temperature",
        "avg_humidity",
        "avg_wind_level",
        "base_price_index",
        "promo_flag",
        "discount_valid",
        "unit_cost_synthetic",
        "synthetic_note",
    ]
    out_path = out_dir / "frn50k_demo_sample.csv"
    sub[columns].to_csv(out_path, index=False)
    return {
        "csv": str(out_path),
        "rows": int(len(sub)),
        "series": int(sub.groupby(["store_id", "product_id"]).ngroups),
        "stores": int(sub["store_id"].nunique()),
        "products": int(sub["product_id"].nunique()),
        "bytes": int(out_path.stat().st_size),
        "synthetic_cost_map": cost_map,
    }
