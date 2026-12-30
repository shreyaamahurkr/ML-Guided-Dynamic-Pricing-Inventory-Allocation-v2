"""Train and evaluate Phase 2 forecasting models on the GitHub-safe demo sample."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pricing_opt.data.loader import load_and_normalize  # noqa: E402
from pricing_opt.elasticity import estimate_price_elasticity  # noqa: E402
from pricing_opt.models import (  # noqa: E402
    _aligned_features,
    _predict_lgb,
    shap_feature_importance,
    time_split,
    train_forecast_bundle,
)


def main() -> None:
    demo = pd.read_csv(ROOT / "data" / "demo" / "frn50k_demo_sample.csv")
    panel, notes = load_and_normalize(demo)
    elasticity = estimate_price_elasticity(panel)
    bundle = train_forecast_bundle(panel, elasticity)
    shap_df = shap_feature_importance(bundle, panel)

    # Out-of-sample actual-vs-forecast series for the test period (uncensored).
    _, _, test, _, _ = time_split(panel)
    test_unc = test.loc[test["censored"] == 0].copy()
    X_test = _aligned_features(test_unc, bundle.encoder)
    test_unc["forecast"] = _predict_lgb(bundle.point_model, X_test).clip(min=0)
    daily = (
        test_unc.groupby("dt", as_index=False)[["sale_amount", "forecast"]]
        .mean()
        .sort_values("dt")
    )
    plot_path = ROOT / "artifacts" / "reports" / "phase2_actual_vs_forecast.png"
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(daily["dt"], daily["sale_amount"], label="Actual mean sales", linewidth=2)
    ax.plot(daily["dt"], daily["forecast"], label="LightGBM forecast", linestyle="--")
    ax.set_title("Demo holdout: actual vs forecast daily mean sales (uncensored rows)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized sales")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=110)
    plt.close(fig)

    # Compact summary + plot data for the app's Performance page.
    results = {
        "source": notes["source_format"],
        "rows": len(panel),
        "censored_excluded": bundle.censored_excluded,
        "elasticity": elasticity,
        "test_metrics": bundle.metrics,
        "shap_top10": shap_df.head(10).to_dict(orient="records"),
        "actual_vs_forecast": daily.assign(dt=daily["dt"].astype(str)).to_dict(
            orient="records"
        ),
    }
    report_path = ROOT / "artifacts" / "reports" / "phase2_metrics.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    artifacts = ROOT / "artifacts" / "models"
    artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifacts / "demo_bundle.joblib", compress=3)
    print(json.dumps({
        "elasticity": elasticity["elasticity"],
        "ci95": [elasticity["ci95_low"], elasticity["ci95_high"]],
        "test_metrics": bundle.metrics,
        "top_shap": shap_df.head(5).to_dict(orient="records"),
        "bundle_bytes": (artifacts / "demo_bundle.joblib").stat().st_size,
    }, indent=2))


if __name__ == "__main__":
    main()
