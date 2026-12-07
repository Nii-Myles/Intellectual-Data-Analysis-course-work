"""Taipy page definitions and the small helpers they share."""

from datetime import date, datetime

import pandas as pd

from src.common import LOCAL_TZ


def as_date(value) -> date:
    """Calendar date picked in the browser (Taipy may send a tz-aware datetime)."""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(LOCAL_TZ)
    return stamp.date()


def date_bounds(dates: pd.Series) -> list[datetime]:
    """Default [from, to] for a date_range control; noon avoids day shifts."""
    return [datetime.combine(d.date(), datetime.min.time().replace(hour=12))
            for d in (dates.min(), dates.max())]


def parse_range(value) -> tuple[date | None, date | None]:
    if not value or len(value) != 2:
        return None, None
    return tuple(None if v is None else as_date(v) for v in value)


def is_complete_range(value) -> bool:
    """False while a year is still being typed (the browser then sends e.g. 0202)."""
    return all(v is None or 2000 <= v.year <= 2100 for v in (value or []))


def error_page(title: str, message: str) -> str:
    safe = message.replace("|", "/").replace("{", "(").replace("}", ")")
    return f"\n## {title}\n\n**Данные не загружены.** {safe}\n\nСм. data/README.md.\n"


def explain(shows: str, why: str, finding_variable: str) -> str:
    """The three captions required under every chart."""
    return (
        f"\n**Что показывает.** {shows}\n\n**Почему этот график.** {why}\n\n"
        f"<|{{{finding_variable}}}|text|mode=md|class_name=finding|>\n"
    )
