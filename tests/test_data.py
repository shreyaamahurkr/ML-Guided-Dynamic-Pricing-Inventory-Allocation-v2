"""Phase 1 data acquisition, schema and subset tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from pricing_opt.config import ROOT, load_config
from pricing_opt.data.download import local_freshretailnet, sha256_file, verify_sha256
from pricing_opt.data.prepare import build_benchmark, build_demo_sample
from pricing_opt.data.schema import audit_frame, suggest_mapping, validate_mapping

RAW = ROOT / "data" / "raw"


def test_configs_load_and_are_consistent():
    data_cfg = load_config("data")
    syn_cfg = load_config("synthetic")
    assert data_cfg["source"]["license"] == "CC-BY-4.0"
    assert syn_cfg["benchmark_subset"]["target_train_rows"] == 999990
    assert syn_cfg["planning_defaults"]["scenario_weights"]["medium"] == 0.50


def test_sha256_verification(tmp_path: Path):
    sample = tmp_path / "sample.txt"
    sample.write_text("freshretailnet", encoding="utf-8")
    digest = sha256_file(sample)
    verify_sha256(sample, digest)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_sha256(sample, "0" * 64)


@pytest.mark.skipif(
    not (RAW / "train.parquet").exists() or not (RAW / "eval.parquet").exists(),
    reason="Raw official parquet files not downloaded locally",
)
def test_official_raw_files_match_pinned_checksums():
    paths = local_freshretailnet(RAW)
    assert paths["train"].stat().st_size == 106436287
    assert paths["eval"].stat().st_size == 8440124


def test_mapping_suggestion_and_validation():
    columns = ["Date", "SKU", "Store", "Qty", "UnitPrice"]
    mapping = suggest_mapping(columns)
    assert mapping["date"] == "Date"
    assert mapping["product"] == "SKU"
    assert mapping["store"] == "Store"
    assert mapping["units_sold"] == "Qty"
    assert mapping["price"] == "UnitPrice"
    validate_mapping(mapping, columns)
    with pytest.raises(ValueError, match="Missing required column mapping"):
        validate_mapping({"date": "Date"}, columns)


def test_demo_sample_audit_and_synthetic_labeling():
    demo_path = ROOT / "data" / "demo" / "frn50k_demo_sample.csv"
    assert demo_path.exists(), "Run scripts/prepare_data.py first"
    df = pd.read_csv(demo_path)
    assert len(df) == 8640
    assert "unit_cost_synthetic" in df.columns
    assert "synthetic_note" in df.columns
    assert df["synthetic_note"].nunique() == 1
    assert df["unit_cost_synthetic"].between(0.5, 0.85).all()
    audit = audit_frame(df, discount_col="discount", stockout_col="stock_hour6_22_cnt")
    assert audit["duplicate_keys"] == 0
    assert audit["null_cells"] == 0
    assert audit["series"] == 96
    assert audit["date_min"] == "2024-03-28"
    assert audit["date_max"] == "2024-06-25"


def test_benchmark_artifacts_if_present():
    audit_path = ROOT / "data" / "processed" / "benchmark_audit.json"
    if not audit_path.exists():
        pytest.skip("Local 1M benchmark not built; run scripts/prepare_data.py")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["n_series"] == 11111
    assert audit["train"]["rows"] == 999990
    assert audit["eval"]["rows"] == 77777
    assert audit["audit"]["duplicate_keys"] == 0
    assert audit["audit"]["null_cells"] == 0
    assert audit["audit"]["series"] == 11111
    assert audit["audit"]["unique_dates"] == 90


@pytest.mark.skipif(
    not (RAW / "train.parquet").exists() or not (RAW / "eval.parquet").exists(),
    reason="Raw official parquet files not downloaded locally",
)
def test_build_benchmark_and_demo_are_deterministic(tmp_path: Path):
    first = build_benchmark(RAW / "train.parquet", RAW / "eval.parquet", tmp_path / "p1")
    second = build_benchmark(RAW / "train.parquet", RAW / "eval.parquet", tmp_path / "p2")
    assert first["train"]["rows"] == second["train"]["rows"] == 999990
    assert first["audit"]["date_min"] == second["audit"]["date_min"]
    assert sha256_file(first["train"]["parquet"]) == sha256_file(second["train"]["parquet"])
    demo = build_demo_sample(first["train"]["parquet"], tmp_path / "demo")
    assert demo["rows"] == 8640
    assert demo["series"] == 96
    assert demo["bytes"] < 2_000_000
