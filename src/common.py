"""Shared helpers: time zone, safe ratios and Russian number formatting."""

from __future__ import annotations

import math

import pandas as pd

LOCAL_TZ = "Europe/Moscow"  # source timestamps are tz-aware UTC (see reports/data_quality.md)
NO_DATA = "Нет данных"
NOT_SPECIFIED = "Не указано"

SEVERITY_ORDER = ["Критическая", "Высокая", "Средняя", "Низкая", "Отсутствует"]


def ratio(numerator: float, denominator: float) -> float:
    """numerator / denominator, NaN (not zero) when the denominator is empty."""
    return numerator / denominator if denominator else float("nan")


def wilson(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval for a share; (NaN, NaN) for an empty group."""
    if not total:
        return float("nan"), float("nan")
    share = successes / total
    scale = 1 + z * z / total
    centre = (share + z * z / (2 * total)) / scale
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / scale
    return max(0.0, centre - half), min(1.0, centre + half)


def is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def num(value, digits: int = 0) -> str:
    if is_missing(value):
        return NO_DATA
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def pct(value, digits: int = 1) -> str:
    if is_missing(value):
        return NO_DATA
    return f"{num(value * 100, digits)} %"


def signed(value, digits: int = 2) -> str:
    return NO_DATA if is_missing(value) else f"{value:+.{digits}f}".replace(".", ",")


def ordered_severities(values) -> list[str]:
    """Known severities in business order, unexpected values appended as they are."""
    present = set(values)
    return [s for s in SEVERITY_ORDER if s in present] + sorted(present - set(SEVERITY_ORDER))


def select(frame: pd.DataFrame, start=None, end=None, **filters) -> pd.DataFrame:
    """Inclusive local-date range plus `column=[allowed values]` (empty list = all)."""
    mask = pd.Series(True, index=frame.index)
    if start is not None:
        mask &= frame["date"] >= pd.Timestamp(start)
    if end is not None:
        mask &= frame["date"] <= pd.Timestamp(end)
    for column, allowed in filters.items():
        if allowed:
            mask &= frame[column].isin(allowed)
    return frame[mask]


def local_dates(utc: pd.Series) -> pd.Series:
    """Naive midnight of the Moscow calendar date for tz-aware timestamps."""
    return utc.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None).dt.normalize()
