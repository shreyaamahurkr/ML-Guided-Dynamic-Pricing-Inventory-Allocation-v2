"""Optional local benchmark run on the ~1M-row derived FreshRetailNet-50K subset.

Local only: writes results to gitignored artifacts/reports/benchmark_metrics.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pricing_opt.data.loader import load_and_normalize  # noqa: E402
from pricing_opt.elasticity import estimate_price_elasticity  # noqa: E402
from pricing_opt.models import train_forecast_bundle  # noqa: E402


def main() -> None:
    start = time.time()
    raw = pd.read_parquet(ROOT / "data" / "processed" / "frn50k_train_1m.parquet")
    panel, _ = load_and_normalize(raw)
    elasticity = estimate_price_elasticity(panel)
    bundle = train_forecast_bundle(panel, elasticity, backtest_folds=2)
    out = {
        "rows": len(panel),
        "stores": int(panel["store_id"].nunique()),
        "products": int(panel["product_id"].nunique()),
        "series": int(panel.groupby(["store_id", "product_id"]).ngroups),
        "censored_excluded": bundle.censored_excluded,
        "elasticity": elasticity,
        "test_metrics": bundle.metrics,
        "seconds": round(time.time() - start, 1),
    }
    path = ROOT / "artifacts" / "reports" / "benchmark_metrics.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
