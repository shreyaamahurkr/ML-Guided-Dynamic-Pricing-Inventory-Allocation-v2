"""Price-elasticity estimation with two-way fixed effects and censoring handling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _two_way_demean(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Demean by (store, product) and date to absorb level and seasonal shocks."""
    out = frame[columns].copy()
    entity = frame["entity"]
    time = frame["time"]
    for col in columns:
        values = pd.to_numeric(out[col], errors="coerce")
        grand = values.mean()
        entity_mean = values.groupby(entity, sort=False).transform("mean")
        time_mean = values.groupby(time, sort=False).transform("mean")
        out[col] = values - entity_mean - time_mean + grand
    return out


def estimate_price_elasticity(
    panel: pd.DataFrame,
    *,
    min_price_levels_per_entity: int = 2,
    clip_elasticity: tuple[float, float] = (-3.0, 0.5),
) -> dict[str, Any]:
    """Estimate log-log own-price elasticity controlling for promo/seasonality/weather.

    Censored (full-day stockout) rows and invalid prices are excluded from the
    regression because observed sales there understate latent demand. Entity
    (store-product) and date fixed effects absorb time-invariant store-product
    traits and common daily/seasonal shocks. Standard errors are clustered by
    store-product entity.
    """
    df = panel.copy()
    df["dt"] = pd.to_datetime(df["dt"])
    df["entity"] = df["store_id"].astype(str) + "::" + df["product_id"].astype(str)
    df["time"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["log_sales"] = np.log1p(pd.to_numeric(df["sale_amount"], errors="coerce").clip(lower=0))
    df["log_price"] = np.log(
        pd.to_numeric(df["effective_price"], errors="coerce").where(lambda x: x > 0)
    )

    n_total = len(df)
    n_censored = int((df["censored"] == 1).sum())
    n_invalid_price = int(df["log_price"].isna().sum())
    clean = df.dropna(subset=["log_sales", "log_price"]).loc[df["censored"] == 0].copy()

    price_variation = clean.groupby("entity")["log_price"].nunique()
    valid_entities = set(price_variation[price_variation >= min_price_levels_per_entity].index)
    clean = clean[clean["entity"].isin(valid_entities)].copy()

    if len(clean) < 100 or clean["log_price"].nunique() < 2:
        raise ValueError(
            "Not enough uncensored price variation to estimate elasticity. "
            "Provide at least 100 uncensored rows with varying prices."
        )

    covariates = ["log_price", "activity_flag", "holiday_flag", "stockout_hours"]
    weather = [c for c in ("precpt", "avg_temperature", "avg_humidity", "avg_wind_level") if c in clean.columns]
    covariates += weather
    for col in covariates[1:]:
        clean[col] = pd.to_numeric(clean.get(col, 0), errors="coerce").fillna(0.0)
    clean["dow"] = clean["dt"].dt.dayofweek
    for day in range(1, 7):
        clean[f"dow_{day}"] = (clean["dow"] == day).astype(float)
    all_covariates = covariates + [f"dow_{day}" for day in range(1, 7)]

    demeaned = _two_way_demean(clean, ["log_sales"] + all_covariates)
    # Drop covariates with no within-entity/within-date variation (e.g. constant weather).
    candidates = [
        col for col in all_covariates if pd.to_numeric(demeaned[col]).std() > 1e-10
    ]
    if "log_price" not in candidates:
        raise ValueError("No usable within-date price variation after fixed effects")
    # Greedily retain only linearly independent columns, always keeping log_price.
    active = ["log_price"]
    current_rank = int(np.linalg.matrix_rank(demeaned[active].to_numpy(dtype=float)))
    for col in [c for c in candidates if c != "log_price"]:
        trial = active + [col]
        trial_rank = int(np.linalg.matrix_rank(demeaned[trial].to_numpy(dtype=float)))
        if trial_rank > current_rank:
            active = trial
            current_rank = trial_rank
    X = sm.add_constant(demeaned[active], has_constant="add")
    y = demeaned["log_sales"]
    clusters = clean["entity"].astype("category").cat.codes
    model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    elasticity = float(model.params["log_price"])
    se = float(model.bse["log_price"])
    low, high = clip_elasticity
    if elasticity < low or elasticity > high:
        raise ValueError(
            f"Estimated price elasticity {elasticity:.3f} is outside the plausible "
            f"range [{low}, {high}]; check price data quality or supply more variation."
        )
    ci = model.conf_int().loc["log_price"].tolist()
    return {
        "elasticity": elasticity,
        "std_error": se,
        "ci95_low": float(ci[0]),
        "ci95_high": float(ci[1]),
        "r2_within": float(model.rsquared),
        "n_rows_used": len(clean),
        "n_entities_used": int(clean["entity"].nunique()),
        "n_dates_used": int(clean["time"].nunique()),
        "n_censored_excluded": n_censored,
        "n_invalid_price_excluded": n_invalid_price,
        "n_total": n_total,
        "method": "two-way fixed-effects log-log OLS, cluster-robust SE by store-product",
        "controls": [col for col in active if col != "log_price"],
        "note": "Elasticity is an association on uncensored sales, not a causal estimate; promotions/seasonality/weather are controlled for but unobserved price endogeneity may remain.",
    }


def demand_at_price(
    baseline_demand: pd.Series | np.ndarray,
    price: float | np.ndarray,
    reference_price: float = 1.0,
    elasticity: float = -1.2,
) -> np.ndarray:
    """Scale baseline demand to a candidate price using a constant-elasticity curve.

    Assumes demand(p) = demand(p_ref) * (p / p_ref) ** elasticity, with
    reference_price > 0 and elasticity <= 0.
    """
    if reference_price <= 0:
        raise ValueError("reference_price must be positive")
    if elasticity > 0:
        raise ValueError("elasticity must be <= 0 for a downward-sloping demand curve")
    base = np.asarray(baseline_demand, dtype=float)
    ratio = np.asarray(price, dtype=float) / float(reference_price)
    if np.any(ratio <= 0):
        raise ValueError("Candidate prices must be positive")
    return np.maximum(base * np.power(ratio, elasticity), 0.0)
