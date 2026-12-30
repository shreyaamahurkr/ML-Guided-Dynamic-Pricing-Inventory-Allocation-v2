"""Leakage-free feature engineering for store-product daily demand forecasting.

All lag and rolling statistics are shifted by at least one day and computed within
each (store_id, product_id) series, so no same-day or future sale_amount ever enters
a feature row. Same-day planned price, promotion and weather are allowed because they
are decision/exogenous variables available before the day's sales are realized.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (1, 7, 14, 21)
ROLL_WINDOWS = (7, 14, 28)
WEATHER_COLUMNS = ("precpt", "avg_temperature", "avg_humidity", "avg_wind_level")


def calendar_features(dt: pd.Series) -> pd.DataFrame:
    """Calendar attributes derived only from the date index."""
    dates = pd.to_datetime(dt)
    return pd.DataFrame(
        {
            "dow": dates.dt.dayofweek.astype("int16"),
            "day_of_month": dates.dt.day.astype("int16"),
            "month": dates.dt.month.astype("int16"),
            "weekofyear": dates.dt.isocalendar().week.astype("int16"),
            "is_weekend": (dates.dt.dayofweek >= 5).astype("int8"),
        },
        index=dt.index,
    )


def _series_groupby(df: pd.DataFrame) -> pd.core.groupby.DataFrameGroupBy:
    return df.groupby(["store_id", "product_id"], sort=False)


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Build features from a canonical panel; lag statistics use only past targets.

    For forecasting future rows, append them to historical rows with ``sale_amount``
    set to NaN, call ``build_features`` on the combined frame, and slice the future
    rows: rolling windows then ignore the unknown future targets automatically.
    """
    df = panel.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
    feats = calendar_features(df["dt"])
    grp = _series_groupby(df)

    # Price and promotion features (same-day planned values are legitimate inputs).
    price = pd.to_numeric(df["effective_price"], errors="coerce")
    series_median_price = grp["effective_price"].transform("median")
    feats["effective_price"] = price.fillna(series_median_price).fillna(1.0).clip(0.1, 3.0)
    feats["promo_flag"] = df["promo_flag"].astype("int8")
    feats["activity_flag"] = pd.to_numeric(df["activity_flag"], errors="coerce").fillna(0)
    feats["holiday_flag"] = pd.to_numeric(df["holiday_flag"], errors="coerce").fillna(0)
    feats["stockout_hours"] = pd.to_numeric(df["stockout_hours"], errors="coerce").fillna(0.0)
    feats["censored"] = df["censored"].astype("int8")

    for col in WEATHER_COLUMNS:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            # Fill missing weather with the series median, then global median.
            med = values.median()
            values = values.fillna(grp[col].transform("median")).fillna(
                0.0 if pd.isna(med) else med
            )
            feats[col] = values

    # Past-only target statistics.
    for lag in LAGS:
        feats[f"sales_lag_{lag}"] = grp["sale_amount"].shift(lag)

    for window in ROLL_WINDOWS:
        shifted = grp["sale_amount"].shift(1)
        rolling = shifted.groupby(
            [df["store_id"], df["product_id"]], sort=False
        ).rolling(window, min_periods=1)
        feats[f"sales_roll_mean_{window}"] = rolling.mean().reset_index(level=[0, 1], drop=True)
        if window == 14:
            feats["sales_roll_std_14"] = rolling.std().reset_index(level=[0, 1], drop=True)
            feats["sales_roll_max_14"] = rolling.max().reset_index(level=[0, 1], drop=True)

    # Past-only price and promotion context.
    shifted_price = (
        feats["effective_price"].groupby([df["store_id"], df["product_id"]], sort=False).shift(1)
    )
    feats["price_ratio_to_prev"] = feats["effective_price"] / shifted_price.where(
        shifted_price > 0
    )
    promo_shifted = feats["promo_flag"].groupby(
        [df["store_id"], df["product_id"]], sort=False
    ).shift(1)
    feats["promo_roll_mean_7"] = (
        promo_shifted.groupby([df["store_id"], df["product_id"]], sort=False)
        .rolling(7, min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )

    # Encode IDs as stable categorical integers (training-only mapping applied by caller).
    feats["store_code"] = df["store_id"].astype("category").cat.codes.astype("int32")
    feats["product_code"] = df["product_id"].astype("category").cat.codes.astype("int32")
    feats = feats.replace([np.inf, -np.inf], np.nan)
    return feats


class FeatureEncoder:
    """Fit category codes and numeric medians on the training fold only."""

    def __init__(self) -> None:
        self.store_codes_: dict[str, int] = {}
        self.product_codes_: dict[str, int] = {}
        self.fill_values_: dict[str, float] = {}
        self.series_mean_sales_: dict[tuple[str, str], float] = {}
        self.global_mean_sales_: float = 0.0
        self.feature_names_: list[str] = []

    def fit(self, features: pd.DataFrame, panel: pd.DataFrame) -> FeatureEncoder:
        self.store_codes_ = {
            value: idx for idx, value in enumerate(sorted(panel["store_id"].unique()))
        }
        self.product_codes_ = {
            value: idx for idx, value in enumerate(sorted(panel["product_id"].unique()))
        }
        numeric = features.select_dtypes(include="number").columns
        self.fill_values_ = {col: float(features[col].median()) for col in numeric}
        self.fill_values_ = {
            col: (0.0 if np.isnan(value) else value)
            for col, value in self.fill_values_.items()
        }
        # Series-level target statistics are fit only on the training period.
        means = panel.groupby(["store_id", "product_id"])["sale_amount"].mean()
        self.series_mean_sales_ = {key: float(value) for key, value in means.items()}
        self.global_mean_sales_ = float(panel["sale_amount"].mean())
        self.feature_names_ = list(features.columns) + ["series_mean_sales"]
        return self

    def transform(self, features: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
        out = features.copy()
        out["store_code"] = panel["store_id"].map(self.store_codes_).fillna(-1).astype("int32")
        out["product_code"] = (
            panel["product_id"].map(self.product_codes_).fillna(-1).astype("int32")
        )
        keys = list(zip(panel["store_id"], panel["product_id"], strict=True))
        out["series_mean_sales"] = [
            self.series_mean_sales_.get(key, self.global_mean_sales_) for key in keys
        ]
        for col, value in self.fill_values_.items():
            if col in out.columns:
                out[col] = out[col].fillna(value)
        return out[self.feature_names_]
