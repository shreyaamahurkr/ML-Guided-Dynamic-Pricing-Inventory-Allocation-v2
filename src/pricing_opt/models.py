"""Forecasting models, time-based backtests, quantile forecasts and SHAP explanations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pricing_opt.features import FeatureEncoder, build_features

CATEGORICAL_CODES = ("store_code", "product_code")


@dataclass
class ForecastBundle:
    """Self-contained trained model bundle for one session."""

    encoder: FeatureEncoder
    point_model: Any
    quantile_models: dict[float, Any]
    elasticity: dict[str, Any]
    metrics: dict[str, dict[str, float]]
    backtest: pd.DataFrame
    train_end: str
    val_end: str
    test_end: str
    n_train_rows: int
    censored_excluded: int
    feature_names: list[str] = field(default_factory=list)


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """WAPE, RMSE, bias, MAE and row count in original demand units."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.maximum(np.asarray(predicted, dtype=float), 0.0)
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[mask], predicted[mask]
    if len(actual) == 0:
        return {"wape": np.nan, "rmse": np.nan, "bias": np.nan, "mae": np.nan, "n": 0}
    denominator = np.abs(actual).sum()
    return {
        "wape": float(np.abs(actual - predicted).sum() / denominator) if denominator > 0 else np.nan,
        "rmse": float(np.sqrt(np.mean((actual - predicted) ** 2))),
        "bias": float((predicted - actual).mean()),
        "mae": float(np.abs(actual - predicted).mean()),
        "n": len(actual),
    }


def time_split(panel: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15):
    """Return (train, val, test) frames split chronologically by unique dates."""
    dates = np.sort(pd.to_datetime(panel["dt"]).unique())
    if len(dates) < 10:
        raise ValueError("Need at least 10 distinct dates for a leakage-free time split")
    n_train = max(5, int(round(len(dates) * train_frac)))
    n_val = max(2, int(round(len(dates) * val_frac)))
    if n_train + n_val >= len(dates):
        raise ValueError("Train/validation fractions leave no test period")
    train_end = pd.Timestamp(dates[n_train - 1])
    val_end = pd.Timestamp(dates[n_train + n_val - 1])
    dt = pd.to_datetime(panel["dt"])
    train = panel.loc[dt <= train_end].copy()
    val = panel.loc[(dt > train_end) & (dt <= val_end)].copy()
    test = panel.loc[dt > val_end].copy()
    return train, val, test, train_end, val_end


def _model_factory(kind: str, *, seed: int = 42, quantile: float | None = None):
    if kind == "linear":
        if quantile is not None:
            raise ValueError("Linear baseline does not support quantile objectives")
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=10.0, solver="lsqr")),
            ]
        )
    if kind not in ("lightgbm", "seasonal_naive"):
        raise ValueError(f"Unknown model kind: {kind}")
    if quantile is None:
        return lgb.LGBMRegressor(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=2,
            verbosity=-1,
            random_state=seed,
        )
    return lgb.LGBMRegressor(
        objective="quantile",
        alpha=quantile,
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=23,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=2,
        verbosity=-1,
        random_state=seed,
    )


def _aligned_features(panel: pd.DataFrame, encoder: FeatureEncoder) -> pd.DataFrame:
    return encoder.transform(build_features(panel), panel)


def _prepare_lgb(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    for col in CATEGORICAL_CODES:
        if col in out.columns:
            out[col] = out[col].clip(lower=0).astype("int32")
    return out


def _fit_lgb(model: Any, X: pd.DataFrame, y: np.ndarray) -> Any:
    return model.fit(_prepare_lgb(X), y, categorical_feature=list(CATEGORICAL_CODES))


def _predict_lgb(model: Any, X: pd.DataFrame) -> np.ndarray:
    return model.predict(_prepare_lgb(X))


def _seasonal_naive_prediction(features: pd.DataFrame) -> np.ndarray:
    return np.maximum(features["sales_lag_7"].fillna(0.0).to_numpy(dtype=float), 0.0)


def rolling_origin_backtest(
    panel: pd.DataFrame,
    *,
    folds: int = 3,
    horizon_days: int = 7,
    seed: int = 42,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Compare seasonal naive, linear and LightGBM with expanding time-based folds."""
    dates = np.sort(pd.to_datetime(panel["dt"]).unique())
    if len(dates) < 25:
        raise ValueError("Need at least 25 distinct dates for a rolling-origin backtest")
    min_train_days = max(14, int(len(dates) * 0.45))
    usable_folds = min(folds, max(1, (len(dates) - min_train_days - 1) // horizon_days))
    if usable_folds < 1:
        raise ValueError("Not enough dates for even one rolling-origin fold")

    frames: list[pd.DataFrame] = []
    for fold in range(usable_folds):
        train_end_idx = min_train_days + fold * horizon_days
        valid_start_idx = train_end_idx
        valid_end_idx = min(valid_start_idx + horizon_days, len(dates))
        if valid_start_idx >= valid_end_idx:
            break
        train_end = pd.Timestamp(dates[train_end_idx - 1])
        valid_start = pd.Timestamp(dates[valid_start_idx])
        valid_end = pd.Timestamp(dates[valid_end_idx - 1])
        train = panel.loc[pd.to_datetime(panel["dt"]) <= train_end].copy()
        valid = panel.loc[
            (pd.to_datetime(panel["dt"]) >= valid_start)
            & (pd.to_datetime(panel["dt"]) <= valid_end)
        ].copy()
        train_uncensored = train.loc[train["censored"] == 0].copy()
        if len(train_uncensored) < 60:
            continue
        encoder = FeatureEncoder().fit(build_features(train_uncensored), train_uncensored)
        X_train = _aligned_features(train_uncensored, encoder)
        X_valid = _aligned_features(valid, encoder)
        y_train = train_uncensored["sale_amount"].to_numpy(dtype=float)

        preds: dict[str, np.ndarray] = {
            "seasonal_naive": _seasonal_naive_prediction(X_valid)
        }
        for kind in ("linear", "lightgbm"):
            model = _model_factory(kind, seed=seed)
            if kind == "lightgbm":
                _fit_lgb(model, X_train, y_train)
                preds[kind] = np.maximum(_predict_lgb(model, X_valid), 0.0)
            else:
                model.fit(X_train, y_train)
                preds[kind] = np.maximum(model.predict(X_valid), 0.0)

        for name, pred in preds.items():
            for subset_label, mask in (
                ("uncensored", valid["censored"].to_numpy() == 0),
                ("all_rows", np.ones(len(valid), dtype=bool)),
            ):
                m = compute_metrics(
                    valid["sale_amount"].to_numpy(dtype=float)[mask], pred[mask]
                )
                frames.append(
                    {
                        "fold": fold + 1,
                        "model": name,
                        "subset": subset_label,
                        "train_end": str(train_end.date()),
                        "valid_start": str(valid_start.date()),
                        "valid_end": str(valid_end.date()),
                        **m,
                    }
                )
    if not frames:
        raise ValueError("Backtest produced no folds; check panel length and censoring rate")
    backtest = pd.DataFrame(frames)
    summary = (
        backtest[backtest["subset"] == "uncensored"]
        .groupby("model")[["wape", "rmse", "bias", "mae"]]
        .mean()
        .round(5)
        .to_dict(orient="index")
    )
    return summary, backtest


def train_forecast_bundle(
    panel: pd.DataFrame,
    elasticity: dict[str, Any],
    *,
    seed: int = 42,
    run_backtest: bool = True,
    backtest_folds: int = 3,
) -> ForecastBundle:
    """Train reusable point + P10/P50/P90 models on a canonical panel.

    Rows with ``censored == 1`` are excluded from training targets because
    full-day stockouts hide true demand. Chronological split is used to report
    honest out-of-sample test metrics.
    """
    panel = panel.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
    train, val, test, train_end, val_end = time_split(panel)
    train_unc = train.loc[train["censored"] == 0].copy()
    val_unc = val.loc[val["censored"] == 0].copy()
    test_unc = test.loc[test["censored"] == 0].copy()
    fit_df = pd.concat([train_unc, val_unc], ignore_index=True)
    if len(fit_df) < 200:
        raise ValueError("Not enough uncensored rows to train a demand model")

    encoder = FeatureEncoder().fit(build_features(fit_df), fit_df)
    X_fit = _aligned_features(fit_df, encoder)
    X_test = _aligned_features(test_unc, encoder)
    y_fit = fit_df["sale_amount"].to_numpy(dtype=float)
    y_test = test_unc["sale_amount"].to_numpy(dtype=float)

    point_model = _fit_lgb(_model_factory("lightgbm", seed=seed), X_fit, y_fit)
    quantile_models = {
        q: _fit_lgb(_model_factory("lightgbm", seed=seed, quantile=q), X_fit, y_fit)
        for q in (0.10, 0.50, 0.90)
    }
    test_pred = np.maximum(_predict_lgb(point_model, X_test), 0.0)
    metrics = {
        "lightgbm_test_uncensored": compute_metrics(y_test, test_pred),
        "seasonal_naive_test_uncensored": compute_metrics(
            y_test, _seasonal_naive_prediction(X_test)
        ),
        "lightgbm_test_all_rows": compute_metrics(
            test["sale_amount"].to_numpy(dtype=float),
            np.maximum(_predict_lgb(point_model, _aligned_features(test, encoder)), 0.0),
        ),
    }
    summary, backtest = rolling_origin_backtest(
        panel, folds=backtest_folds, seed=seed
    )
    metrics["backtest_means"] = summary
    return ForecastBundle(
        encoder=encoder,
        point_model=point_model,
        quantile_models=quantile_models,
        elasticity=elasticity,
        metrics=metrics,
        backtest=backtest,
        train_end=str(train_end.date()),
        val_end=str(val_end.date()),
        test_end=str(pd.to_datetime(panel["dt"]).max().date()),
        n_train_rows=len(fit_df),
        censored_excluded=int((panel["censored"] == 1).sum()),
        feature_names=list(X_fit.columns),
    )


def forecast_horizon(
    bundle: ForecastBundle,
    history: pd.DataFrame,
    *,
    horizon: int = 7,
    planned_price: float | None = None,
    planned_promo: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Recursive multi-step forecast returning P10/P50/P90 per store-product-day.

    Weather and holiday/activity are carried forward from the last observed day per
    series because they are unknown in advance; planned price and promotion can be
    overridden by the user.
    """
    hist = history.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
    last_date = pd.to_datetime(hist["dt"]).max()
    series = (
        hist.groupby(["store_id", "product_id"], as_index=False)
        .agg(
            last_price=("effective_price", "last"),
            last_promo=("promo_flag", "last"),
            last_holiday=("holiday_flag", "last"),
            last_activity=("activity_flag", "last"),
            last_precpt=("precpt", "last"),
            last_avg_temperature=("avg_temperature", "last"),
            last_avg_humidity=("avg_humidity", "last"),
            last_avg_wind_level=("avg_wind_level", "last"),
            last_cost=("unit_cost_synthetic", "last"),
        )
    )
    series["key"] = series["store_id"] + "::" + series["product_id"]
    future_frames = []
    for step in range(1, horizon + 1):
        day = last_date + pd.Timedelta(days=step)
        frame = series.drop(columns=["key"]).copy()
        frame.insert(0, "dt", day)
        frame = frame.rename(
            columns={
                "last_price": "effective_price",
                "last_promo": "promo_flag",
                "last_holiday": "holiday_flag",
                "last_activity": "activity_flag",
                "last_precpt": "precpt",
                "last_avg_temperature": "avg_temperature",
                "last_avg_humidity": "avg_humidity",
                "last_avg_wind_level": "avg_wind_level",
                "last_cost": "unit_cost_synthetic",
            }
        )
        frame["sale_amount"] = np.nan
        frame["stockout_hours"] = 0.0
        frame["censored"] = 0
        if planned_price is not None:
            frame["effective_price"] = float(planned_price)
        if planned_promo is not None:
            frame["promo_flag"] = int(planned_promo)
            frame["activity_flag"] = int(planned_promo)
        frame["step_ahead"] = step
        future_frames.append(frame)

    combined = pd.concat([hist, *future_frames], ignore_index=True)
    all_features = build_features(combined)
    future_mask = combined["dt"] > last_date
    future_panel = combined.loc[future_mask].reset_index(drop=True)
    future_features = all_features.loc[future_mask].reset_index(drop=True)
    X_future = bundle.encoder.transform(future_features, future_panel)

    preds = {
        "p50": np.maximum(_predict_lgb(bundle.point_model, X_future), 0.0),
        "p10": np.maximum(_predict_lgb(bundle.quantile_models[0.10], X_future), 0.0),
        "q50": np.maximum(_predict_lgb(bundle.quantile_models[0.50], X_future), 0.0),
        "p90": np.maximum(_predict_lgb(bundle.quantile_models[0.90], X_future), 0.0),
    }
    result = future_panel[
        ["dt", "store_id", "product_id", "effective_price", "promo_flag", "unit_cost_synthetic"]
    ].copy()
    for name in ("p10", "p50", "p90"):
        result[name] = preds[name]
    # Enforce monotone quantile ordering for scenario generation.
    result["p10"] = np.minimum(result["p10"], result["p50"])
    result["p90"] = np.maximum(result["p90"], result["p50"])
    result = result.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
    return result


def shap_feature_importance(
    bundle: ForecastBundle,
    panel: pd.DataFrame,
    *,
    max_rows: int = 400,
    seed: int = 42,
) -> pd.DataFrame:
    """Mean absolute SHAP value per feature on a small uncensored sample."""
    import shap

    sample = panel.loc[panel["censored"] == 0].sample(
        n=min(max_rows, int((panel["censored"] == 0).sum())), random_state=seed
    )
    X = _prepare_lgb(bundle.encoder.transform(build_features(sample), sample))
    explainer = shap.TreeExplainer(bundle.point_model)
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[0]
    importance = pd.DataFrame(
        {"feature": X.columns, "mean_abs_shap": np.abs(np.asarray(values)).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    return importance.reset_index(drop=True)
