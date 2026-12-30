"""Download and verify official FreshRetailNet-50K parquet files.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --raw-dir C:/path/to/raw
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pricing_opt.data.download import download_freshretailnet  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = download_freshretailnet(args.raw_dir)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))


if __name__ == "__main__":
    main()
