"""Run the Phase 3 MILP on Phase 2 demo forecasts and save verification results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pricing_opt.data.loader import load_and_normalize  # noqa: E402
from pricing_opt.models import forecast_horizon  # noqa: E402
from pricing_opt.optimizer import (  # noqa: E402
    optimize,
    prepare_inputs,
    sensitivity_analysis,
    verify_solution,
)


def main() -> None:
    panel, _ = load_and_normalize(pd.read_csv(ROOT / "data" / "demo" / "frn50k_demo_sample.csv"))
    bundle = joblib.load(ROOT / "artifacts" / "models" / "demo_bundle.joblib")
    forecast = forecast_horizon(bundle, panel, horizon=7)
    inputs = prepare_inputs(
        forecast,
        elasticity=bundle.elasticity["elasticity"],
        price_ladder=[0.85, 0.90, 0.95, 1.00, 1.05, 1.10],
    )
    info, recommendations, demand = optimize(inputs)
    checks = verify_solution(inputs, recommendations, demand)
    assert all(checks.values()), f"Constraint check failed: {checks}"
    sensitivity = sensitivity_analysis(inputs)

    out_dir = ROOT / "artifacts" / "reports"
    forecast.to_csv(out_dir / "demo_forecast.csv", index=False)
    recommendations.to_csv(out_dir / "demo_recommendations.csv", index=False)
    result = {
        "product_id": inputs.product_id,
        "stores": inputs.base_demand.shape[0],
        "horizon_days": 7,
        "elasticity": inputs.elasticity,
        "warehouse_stock": inputs.warehouse_stock,
        "info": info,
        "constraint_checks": checks,
        "sensitivity": sensitivity.to_dict(orient="records"),
    }
    (out_dir / "phase3_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
