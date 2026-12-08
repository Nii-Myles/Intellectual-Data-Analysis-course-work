"""Task 1: SOC card workload, noisy rules, response time and take-into-work SLA."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.common import LOCAL_TZ, NOT_SPECIFIED, local_dates, ordered_severities, ratio
from src.data_loader import read_parquet

COLUMNS = {
    "EntityId": "card_id",
    "Создан": "created",
    "Вердикт": "verdict",
    "Критичность": "severity",
    "Наименование": "rule",
    "Источник инцидента": "source",
    "Дата взятия в работу": "assigned",
    "SLA по взятию в работу Атаки": "sla_ms",
    "SLA просрочен (взятие в работу)": "sla_flag_source",
}

REAL, FALSE_ALARM, OTHER, UNKNOWN = "Реальный инцидент", "Ложная тревога", "Другое", NOT_SPECIFIED
VERDICT_GROUPS = [REAL, FALSE_ALARM, OTHER, UNKNOWN]

WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
HOUR_BINS = [f"{h:02d}–{h + 2:02d}" for h in range(0, 24, 3)]
SMALL_CELL = 20


def verdict_group(value) -> str:
    if value is None or pd.isna(value):
        return UNKNOWN
    text = str(value).strip()
    if text in ("", "Не указан"):
        return UNKNOWN
    if text in ("Решён", "Решен"):
        return REAL
    if text == "False Positive":
        return FALSE_ALARM
    return OTHER


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Add analytical columns; source values stay untouched."""
    frame = raw.rename(columns=COLUMNS).copy()
    frame["created"] = pd.to_datetime(frame["created"], utc=True, errors="coerce")
    frame["assigned"] = pd.to_datetime(frame["assigned"], utc=True, errors="coerce")
    local = frame["created"].dt.tz_convert(LOCAL_TZ)
    frame["date"] = local_dates(frame["created"])
    frame["weekday"] = local.dt.dayofweek
    frame["hour"] = local.dt.hour
    frame["hour_bin"] = local.dt.hour // 3
    frame["verdict_group"] = frame["verdict"].map(verdict_group)
    frame["severity"] = frame["severity"].fillna(NOT_SPECIFIED)
    frame["rule"] = frame["rule"].fillna(NOT_SPECIFIED).str.replace("~~||~~", " + ", regex=False)

    seconds = (frame["assigned"] - frame["created"]).dt.total_seconds()
    frame["interval_status"] = np.select(
        [frame["created"].isna(), seconds.isna(), seconds < 0],
        ["bad_created", "unassigned", "negative"], default="valid"
    )
    frame["response_seconds"] = seconds.where(seconds >= 0)
    sla = pd.to_numeric(frame["sla_ms"], errors="coerce")
    frame["sla_eligible"] = frame["response_seconds"].notna() & (sla > 0)
    # Equality is not a breach.
    frame["sla_breach"] = frame["sla_eligible"] & (frame["response_seconds"] * 1000 > sla)
    return frame


@lru_cache(maxsize=1)
def load() -> pd.DataFrame:
    return prepare(read_parquet("incidents", list(COLUMNS)))


def kpis(frame: pd.DataFrame) -> dict:
    total = len(frame)
    groups = frame["verdict_group"].value_counts()
    eligible = int(frame["sla_eligible"].sum())
    breaches = int(frame["sla_breach"].sum())
    status = frame["interval_status"].value_counts()
    return {
        "total": total,
        "real": int(groups.get(REAL, 0)),
        "false_alarm": int(groups.get(FALSE_ALARM, 0)),
        "other": int(groups.get(OTHER, 0)),
        "unknown": int(groups.get(UNKNOWN, 0)),
        "real_share": ratio(groups.get(REAL, 0), total),
        "false_alarm_share": ratio(groups.get(FALSE_ALARM, 0), total),
        "median_response_min": float(frame["response_seconds"].median() / 60),
        "valid_response": int(status.get("valid", 0)),
        "negative_interval": int(status.get("negative", 0)),
        "unassigned": int(status.get("unassigned", 0)),
        "bad_created": int(status.get("bad_created", 0)),
        "sla_eligible": eligible,
        "sla_breaches": breaches,
        "sla_breach_share": ratio(breaches, eligible),
    }


def weekly(frame: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Cards per Monday-start week and verdict group, including empty weeks."""
    if frame.empty and (start is None or end is None):
        return pd.DataFrame(columns=[*VERDICT_GROUPS, "total", "partial"])
    start = pd.Timestamp(start if start is not None else frame["date"].min())
    end = pd.Timestamp(end if end is not None else frame["date"].max())
    monday = lambda d: d - pd.Timedelta(days=d.dayofweek)
    weeks = pd.date_range(monday(start), monday(end), freq="7D")
    week = frame["date"] - pd.to_timedelta(frame["date"].dt.dayofweek, unit="D")
    table = (
        frame.groupby([week.rename("week"), "verdict_group"]).size().unstack(fill_value=0)
        .reindex(index=weeks, columns=VERDICT_GROUPS, fill_value=0)
    )
    table["total"] = table[VERDICT_GROUPS].sum(axis=1)
    table["partial"] = (table.index < start) | (table.index + pd.Timedelta(days=6) > end)
    table.index.name = "week"
    return table


def hourly(frame: pd.DataFrame, days) -> tuple[pd.DataFrame, dict]:
    """Cards per hour of a typical day (МСК), weekdays and weekends separately.

    `days` are the dates of the period on which the SOC received any card, so a
    filtered selection counts its quiet days as zeros but ignores gaps in the data.
    """
    days = pd.DatetimeIndex(pd.Series(days).dropna().unique()).sort_values()
    counts = (
        frame.groupby(["date", "hour"]).size().unstack(fill_value=0)
        .reindex(index=days, columns=range(24), fill_value=0)
    )
    table = pd.DataFrame(index=pd.RangeIndex(24, name="hour"))
    sizes = {}
    for name, mask in [("weekday", days.dayofweek < 5), ("weekend", days.dayofweek >= 5)]:
        part = counts[mask]
        sizes[name] = len(part)
        table[f"{name}_median"] = part.median() if len(part) else np.nan
        table[f"{name}_p90"] = part.quantile(0.9) if len(part) else np.nan
    return table, sizes


def top_rules(frame: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Rules ranked by number of false alarms (ties: total volume, then name)."""
    if frame.empty:
        return pd.DataFrame(columns=[*VERDICT_GROUPS, "total", "false_alarm_share"])
    table = (
        frame.groupby(["rule", "verdict_group"]).size().unstack(fill_value=0)
        .reindex(columns=VERDICT_GROUPS, fill_value=0)
    )
    table["total"] = table[VERDICT_GROUPS].sum(axis=1)
    table["false_alarm_share"] = table[FALSE_ALARM] / table["total"]
    ordered = table.reset_index().sort_values(
        [FALSE_ALARM, "total", "rule"], ascending=[False, False, True]
    )
    return ordered[ordered[FALSE_ALARM] > 0].head(n).set_index("rule")


def response_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """Minutes until a card is taken into work, per severity (valid intervals only)."""
    valid = frame.dropna(subset=["response_seconds"])
    rows = {}
    for severity in ordered_severities(valid["severity"]):
        minutes = valid.loc[valid["severity"] == severity, "response_seconds"] / 60
        quantiles = minutes.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).tolist()
        rows[severity] = dict(zip(["p10", "q1", "median", "q3", "p90"], quantiles), n=len(minutes))
    return pd.DataFrame.from_dict(rows, orient="index", columns=["p10", "q1", "median", "q3", "p90", "n"])


def sla_by_severity(frame: pd.DataFrame) -> pd.DataFrame:
    eligible = frame[frame["sla_eligible"]]
    table = eligible.groupby("severity").agg(
        eligible=("sla_breach", "size"), breaches=("sla_breach", "sum"),
        sla_median_min=("sla_ms", "median"),
    )
    table["sla_median_min"] = table["sla_median_min"] / 60000
    table["share"] = table["breaches"] / table["eligible"]
    return table.reindex(ordered_severities(table.index))


def sla_heatmap(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(breaches, eligible, rate) as weekday x 3-hour tables; rate is NaN for empty cells."""
    eligible = frame[frame["sla_eligible"]]

    def grid(values: pd.Series) -> pd.DataFrame:
        return values.unstack().reindex(index=range(7), columns=range(8)).fillna(0).astype(int)

    grouped = eligible.groupby(["weekday", "hour_bin"])["sla_breach"]
    if eligible.empty:
        empty = pd.DataFrame(0, index=range(7), columns=range(8))
        breaches, total = empty, empty.copy()
    else:
        breaches, total = grid(grouped.sum()), grid(grouped.size())
    rate = breaches / total.where(total > 0)
    return breaches, total, rate


def source_flag_agreement(frame: pd.DataFrame) -> dict:
    """Compare our breach rule with the SOAR flag where both exist (unit check)."""
    both = frame[frame["sla_eligible"] & frame["sla_flag_source"].isin(["True", "False"])]
    same = (both["sla_flag_source"] == "True") == both["sla_breach"]
    return {"compared": len(both), "agree": int(same.sum()), "share": ratio(same.sum(), len(both))}
