"""Readiness check: which course files are found and can be opened.

Usage: python -m scripts.check_data
"""

from __future__ import annotations

import sys

import pandas as pd
import pyarrow.parquet as pq

from src.data_loader import FILES, DataFileError, data_dir, locate


def describe(path) -> str:
    size = f"{path.stat().st_size / 1e6:,.2f} MB"
    if path.suffix == ".parquet":
        meta = pq.ParquetFile(path).metadata
        return f"{size}, {meta.num_rows:,} rows x {meta.num_columns} columns"
    if path.suffix == ".csv":
        frame = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
        return f"{size}, {len(frame):,} rows x {frame.shape[1]} columns"
    return size


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Data directory: {data_dir()}")
    missing_required = 0
    for spec in FILES:
        kind = "required" if spec.required else "optional"
        try:
            path = locate(spec.key)
            print(f"[OK]      {spec.key:16} {kind:8} {spec.filename}: {describe(path)}")
        except DataFileError as error:
            missing_required += spec.required
            print(f"[MISSING] {spec.key:16} {kind:8} {error}")
    return 1 if missing_required else 0


if __name__ == "__main__":
    raise SystemExit(main())
