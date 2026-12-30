"""Phase 2 feature-leakage, elasticity and forecasting tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pricing_opt.data.loader import load_and_normalize
from pricing_opt.elasticity import demand_at_price, estimate_price_elasticity
from pricing_opt.features import build_features
from pricing_opt.models import (
    compute_metrics,
    forecast_horizon,
    rolling_origin_backtest,
    time_split,
    train_forecast_bundle,
)


def _tiny_panel(days: int = 45, n_series: int = 6, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days)
    rows = []
    for s in range(n_series):
        base = rng.uniform(2.0, 8.0)
        for i, day in enumerate(dates):
            # Price varies within each date across series so date fixed effects
            # do not absorb all price variation.
            price = 0.85 if (i + s * 3) % 5 == 0 else 1.0
            demand = base * (price ** -1.1) * (1 + 0.15 * np.sin(i / 2.0))
            rows.append(
                {
                    "dt": day,
                    "store_id": f"S{s // 2}",
                    "product_id": f"P{s % 2}",
                    "sale_amount": max(0.0, round(float(rng.poisson(demand)), 2)),
                    "effective_price": price,
                    "promo_flag": int(price < 1.0),
                    "stockout_hours": 0.0,
                    "holiday_flag": 0,
                    "activity_flag": int(price < 1.0),
                    "precpt": 0.0,
                    "avg_temperature": 20.0,
                    "avg_humidity": 60.0,
                    "avg_wind_level": 2.0,
                    "unit_cost_synthetic": 0.6,
                    "censored": 0,
                }
            )
    return pd.DataFrame(rows)


def test_features_never_use_future_or_current_target():
    panel = _tiny_panel()
    base = build_features(panel)
    shifted = panel.copy()
    # Change only the last target value of the first series.
    last_idx = shifted.index[-1]
    shifted.loc[last_idx, "sale_amount"] += 25.0
    changed = build_features(shifted)
    assert base.equals(changed), "Future/current target leaked into features"

    # Lag 1 of a row equals the previous day's sale in the same series.
    first_series = panel[
        (panel["store_id"] == "S0") & (panel["product_id"] == "P0")
    ].sort_values("dt")
    feats = build_features(first_series)
    assert np.allclose(
        feats["sales_lag_1"].iloc[1:].to_numpy(),
        first_series["sale_amount"].iloc[:-1].to_numpy(),
    )


def test_time_split_is_chronological():
    panel = _tiny_panel()
    train, val, test, train_end, val_end = time_split(panel)
    assert train["dt"].max() <= train_end
    assert val["dt"].min() > train_end
    assert val["dt"].max() <= val_end
    assert test["dt"].min() > val_end
    assert len(train) + len(val) + len(test) == len(panel)


def test_metrics_math():
    m = compute_metrics([10.0, 20.0], [8.0, 26.0])
    assert m["wape"] == pytest.approx(8.0 / 30.0)
    assert m["bias"] == pytest.approx(2.0)
    assert m["rmse"] == pytest.approx(np.sqrt((4 + 36) / 2))
    assert m["n"] == 2


def test_elasticity_sign_and_demand_curve():
    panel = _tiny_panel()
    est = estimate_price_elasticity(panel)
    assert est["elasticity"] < 0
    assert est["elasticity"] > -3.0
    assert est["n_censored_excluded"] == 0
    assert est["ci95_low"] < est["elasticity"] < est["ci95_high"]
    curve = demand_at_price(np.array([10.0]), 1.1, 1.0, -1.0)
    assert curve[0] == pytest.approx(10.0 / 1.1)
    with pytest.raises(ValueError, match="downward-sloping"):
        demand_at_price([10.0], 1.1, 1.0, 0.2)


def test_censored_rows_excluded_from_elasticity_and_training():
    panel = _tiny_panel()
    panel.loc[panel.index[:5], "censored"] = 1
    est = estimate_price_elasticity(panel)
    assert est["n_censored_excluded"] == 5
    assert est["n_rows_used"] == len(panel) - 5
    summary, backtest = rolling_origin_backtest(panel, folds=2)
    assert "lightgbm" in summary and "linear" in summary and "seasonal_naive" in summary
    assert set(backtest["model"]) == {"lightgbm", "linear", "seasonal_naive"}
    assert backtest.loc[backtest["model"] == "linear", "bias"].notna().all()


def test_train_bundle_and_quantile_forecast():
    panel = _tiny_panel()
    est = estimate_price_elasticity(panel)
    bundle = train_forecast_bundle(panel, est, backtest_folds=2)
    assert bundle.n_train_rows > 0
    assert "lightgbm_test_uncensored" in bundle.metrics
    forecast = forecast_horizon(bundle, panel, horizon=5, planned_price=0.9)
    assert len(forecast) == 6 * 5
    assert (forecast["p10"] <= forecast["p50"] + 1e-9).all()
    assert (forecast["p50"] <= forecast["p90"] + 1e-9).all()
    assert (forecast["p50"] >= 0).all()


def test_second_differently_formatted_dataset_adapter():
    # Online Retail II style: invoice-level transactions with dates, stock codes,
    # quantities, unit prices and country as store.
    rng = np.random.default_rng(3)
    rows = []
    for day in pd.date_range("2024-01-01", periods=30):
        for sku in ("SKU_A", "SKU_B"):
            for _ in range(4):
                rows.append(
                    {
                        "InvoiceDate": day,
                        "StockCode": sku,
                        "Country": "UK",
                        "Quantity": int(rng.integers(1, 6)),
                        "UnitPrice": float(rng.choice([1.5, 1.8, 2.0])),
                    }
                )
    tx = pd.DataFrame(rows)
    panel, notes = load_and_normalize(tx, uploaded=True)
    assert notes["source_format"] == "transaction_aggregated"
    assert len(panel) == 30 * 2
    assert set(panel["product_id"]) == {"SKU_A", "SKU_B"}
    assert (panel["effective_price"] > 0).all()
    assert panel["unit_cost_synthetic"].notna().all()
    # Short transaction sample has too few rows for elasticity; adapter itself is verified.
    with pytest.raises(ValueError, match="Not enough uncensored price variation"):
        estimate_price_elasticity(panel)
