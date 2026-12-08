"""Locate local course files. Source files are only ever read."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DataFile:
    key: str
    filename: str
    task: str
    required: bool


FILES = (
    DataFile("incidents", "iavd_incidents_raw_target.parquet", "1", True),
    DataFile("predictions", "MODEL_PREDICTIONS_target.parquet", "2", True),
    DataFile("cards_practice", "cards_practice.csv", "3", True),
    DataFile("shap_cards", "shap_cards.csv", "3", True),
    DataFile("ml_dataset", "iavd_ml_dataset.parquet", "3", False),
    DataFile("raw3", "iavd_incidents_raw3_target.parquet", "2/3", False),
    DataFile("sample", "iavd_1000_incidents_raw_target.parquet", "dev", False),
    DataFile("calendar", "calendar.parquet", "1", False),
    DataFile("cards_raw", "cards_raw.parquet", "3", False),
    DataFile("feature_mapping", "feature_mapping.csv", "3", False),
    DataFile("freq_maps", "freq_maps.json", "3", False),
    DataFile("model_card", "model_card.md", "3", False),
)
FILES_BY_KEY = {f.key: f for f in FILES}


class DataFileError(RuntimeError):
    """A course file is missing or ambiguous; the message is shown to the user."""


def data_dir() -> Path:
    env = os.environ.get("SOC_DATA_DIR")
    if env:
        return Path(env)
    pointer = PROJECT_ROOT / "data" / "data_dir.txt"
    if pointer.is_file():
        lines = pointer.read_text(encoding="utf-8-sig").strip().splitlines()
        if lines:
            return Path(lines[0].strip())
    return PROJECT_ROOT / "data"


def find_matches(filename: str, root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob(filename) if p.is_file())


def read_parquet(key: str, columns, optional=()) -> pd.DataFrame:
    """Read the needed columns; name the missing ones instead of failing obscurely."""
    path = locate(key)
    available = set(pq.ParquetFile(path).schema_arrow.names)
    absent = [c for c in columns if c not in available and c not in optional]
    if absent:
        raise DataFileError(f"В файле {path.name} нет колонок: {', '.join(absent)}.")
    return pd.read_parquet(path, columns=[c for c in columns if c in available])


def locate(key: str, root: Path | None = None) -> Path:
    spec = FILES_BY_KEY[key]
    override = os.environ.get(f"SOC_PATH_{key.upper()}")
    if override:
        path = Path(override)
        if not path.is_file():
            raise DataFileError(f"SOC_PATH_{key.upper()}: файл не найден: {path}")
        return path
    root = root or data_dir()
    matches = find_matches(spec.filename, root)
    if not matches:
        raise DataFileError(
            f"Не найден файл {spec.filename}. Положите его в {root} "
            f"или задайте SOC_DATA_DIR / SOC_PATH_{key.upper()}."
        )
    if len(matches) > 1:
        listed = "; ".join(str(m) for m in matches)
        raise DataFileError(
            f"Найдено несколько файлов {spec.filename}: {listed}. "
            f"Укажите нужный через SOC_PATH_{key.upper()}."
        )
    return matches[0]
