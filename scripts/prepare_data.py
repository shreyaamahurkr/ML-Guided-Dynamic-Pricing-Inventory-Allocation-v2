"""Build the ~1M-row local benchmark and the small GitHub-safe demo sample.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --raw-dir path/to/raw --processed-dir path/to/processed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pricing_opt.data.prepare import build_benchmark, build_demo_sample  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--demo-dir", type=Path, default=ROOT / "data" / "demo")
    args = parser.parse_args()

    benchmark = build_benchmark(
        args.raw_dir / "train.parquet",
        args.raw_dir / "eval.parquet",
        args.processed_dir,
    )
    demo = build_demo_sample(
        Path(benchmark["train"]["parquet"]),
        args.demo_dir,
    )
    print(json.dumps({"benchmark": benchmark, "demo": demo}, indent=2))


if __name__ == "__main__":
    main()
