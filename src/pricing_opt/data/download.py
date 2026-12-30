"""Official dataset downloads with checksum verification."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

from pricing_opt.config import ROOT, load_config


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | Path, expected: str) -> None:
    """Raise ValueError when the file checksum does not match."""
    actual = sha256_file(path)
    if actual.lower() != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def download_file(
    url: str,
    destination: str | Path,
    expected_sha256: str,
    expected_bytes: int | None = None,
) -> Path:
    """Download a file only if it is missing or fails checksum verification."""
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        try:
            if expected_bytes is None or dest.stat().st_size == expected_bytes:
                verify_sha256(dest, expected_sha256)
                return dest
        except ValueError:
            dest.unlink()
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        if expected_bytes is not None and tmp.stat().st_size != expected_bytes:
            raise ValueError(f"Unexpected size for {url}: {tmp.stat().st_size} != {expected_bytes}")
        verify_sha256(tmp, expected_sha256)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dest


def download_freshretailnet(raw_dir: str | Path | None = None) -> dict[str, Path]:
    """Download the official FreshRetailNet-50K parquet files to data/raw."""
    cfg = load_config("data")
    out_dir = Path(raw_dir) if raw_dir else ROOT / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    base = (
        "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/"
        f"resolve/{cfg['source']['revision']}"
    )
    paths: dict[str, Path] = {}
    for split, info in cfg["files"].items():
        url = f"{base}/{info['remote_path']}"
        paths[split] = download_file(
            url,
            out_dir / info["local_name"],
            info["sha256"],
            info["bytes"],
        )
    return paths


def local_freshretailnet(raw_dir: str | Path | None = None) -> dict[str, Path]:
    """Locate already-downloaded FreshRetailNet parquet files and verify checksums."""
    cfg = load_config("data")
    out_dir = Path(raw_dir) if raw_dir else ROOT / "data" / "raw"
    paths: dict[str, Path] = {}
    for split, info in cfg["files"].items():
        path = out_dir / info["local_name"]
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run download_freshretailnet() first")
        verify_sha256(path, info["sha256"])
        paths[split] = path
    return paths
