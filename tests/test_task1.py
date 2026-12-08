"""Synthetic fixtures, used only in tests."""

import math

import pandas as pd
import pytest

from src import charts, task1
from src.common import select
from src.data_loader import DataFileError, read_parquet


def card(i, created, verdict="False Positive", severity="Средняя", rule="r1",
         response_s=None, sla_ms=60_000):
    created = pd.Timestamp(created, tz="UTC")
    return {
        "EntityId": i, "Создан": created, "Вердикт": verdict, "Критичность": severity,
        "Наименование": rule, "Источник инцидента": "s",
        "Дата взятия в работу": pd.NaT if response_s is None else created + pd.Timedelta(seconds=response_s),
        "SLA по взятию в работу Атаки": sla_ms, "SLA просрочен (взятие в работу)": None,
    }


def frame(*cards):
    return task1.prepare(pd.DataFrame(list(cards)))


@pytest.mark.parametrize("value, group", [
    ("Решён", task1.REAL), ("Решен", task1.REAL), ("False Positive", task1.FALSE_ALARM),
    ("Не указан", task1.UNKNOWN), (None, task1.UNKNOWN), ("", task1.UNKNOWN),
    ("Дубликат", task1.OTHER), ("Не решён", task1.OTHER), ("новое значение", task1.OTHER),
])
def test_verdict_mapping(value, group):
    assert task1.verdict_group(value) == group


def test_group_counts_reconcile_with_total():
    data = frame(card(1, "2025-01-06", "Решён"), card(2, "2025-01-06"),
                 card(3, "2025-01-06", "Дубликат"), card(4, "2025-01-06", None))
    k = task1.kpis(data)
    assert k["real"] + k["false_alarm"] + k["other"] + k["unknown"] == k["total"] == 4
    assert k["real_share"] == 0.25


def test_response_time_validity_and_sla_denominator():
    data = frame(
        card(1, "2025-01-06 10:00", response_s=60),          # exactly SLA: not a breach
        card(2, "2025-01-06 10:00", response_s=60.001),      # breach
        card(3, "2025-01-06 10:00", response_s=-5),          # negative
        card(4, "2025-01-06 10:00", response_s=None),        # not taken into work
        card(5, "2025-01-06 10:00", response_s=10, sla_ms=0),  # no SLA
    )
    assert data["interval_status"].tolist() == ["valid", "valid", "negative", "unassigned", "valid"]
    assert math.isnan(data["response_seconds"].iloc[2])
    assert data["sla_breach"].tolist() == [False, True, False, False, False]
    k = task1.kpis(data)
    assert (k["sla_eligible"], k["sla_breaches"], k["negative_interval"], k["unassigned"]) == (2, 1, 1, 1)
    assert k["sla_breach_share"] == 0.5
    assert k["median_response_min"] == pytest.approx(1.0)  # 10, 60, 60.001 seconds


def test_dates_are_moscow_calendar_dates_and_filter_is_inclusive():
    data = frame(card(1, "2025-01-05 22:30"), card(2, "2025-01-06 12:00"), card(3, "2025-01-07 21:30"))
    assert data["date"].dt.day.tolist() == [6, 6, 8]
    assert select(data, "2025-01-06", "2025-01-06")["card_id"].tolist() == [1, 2]
    assert select(data, "2025-01-06", "2025-01-08")["card_id"].tolist() == [1, 2, 3]
    assert len(select(data, severity=["Высокая"])) == 0
    assert len(select(data, severity=[])) == 3


def test_weekly_bins_start_monday_and_keep_empty_weeks():
    data = frame(card(1, "2025-01-08 12:00"), card(2, "2025-01-22 12:00", "Решён"))
    table = task1.weekly(data)
    assert [d.day for d in table.index] == [6, 13, 20]
    assert table["total"].tolist() == [1, 0, 1]
    assert table["partial"].tolist() == [True, False, True]


def test_top_rules_ranked_by_false_alarms_not_volume():
    data = frame(
        *[card(i, "2025-01-06", "Решён", rule="big") for i in range(5)],
        card(10, "2025-01-06", rule="big"),
        card(11, "2025-01-06", rule="noisy"), card(12, "2025-01-06", rule="noisy"),
        card(13, "2025-01-06", rule="a~~||~~b"),
    )
    table = task1.top_rules(data, 2)
    assert table.index.tolist() == ["noisy", "big"]
    assert table.loc["big", "total"] == 6
    assert "a + b" in set(data["rule"])  # combined rules are not exploded


def test_heatmap_counts_rates_and_empty_cells():
    data = frame(card(1, "2025-01-06 00:00", response_s=120),  # Monday 03:00 MSK
                 card(2, "2025-01-06 00:30", response_s=30))
    breaches, eligible, rate = task1.sla_heatmap(data)
    assert (breaches.loc[0, 1], eligible.loc[0, 1], rate.loc[0, 1]) == (1, 2, 0.5)
    assert math.isnan(rate.loc[3, 3])


def test_empty_selection_gives_no_data_not_zero_rates():
    data = frame(card(1, "2025-01-06"))
    empty = select(data, severity=["Критическая"])
    k = task1.kpis(empty)
    assert k["total"] == 0 and math.isnan(k["sla_breach_share"]) and math.isnan(k["real_share"])
    assert task1.top_rules(empty).empty and task1.response_stats(empty).empty
    for figure in (charts.weekly_load(task1.weekly(empty)), charts.noisy_rules(task1.top_rules(empty)),
                   charts.response_boxes(task1.response_stats(empty)),
                   charts.sla_heatmap(*task1.sla_heatmap(empty))):
        assert figure.layout.annotations[0].text == "Нет данных"


def test_hourly_profile_counts_quiet_days_as_zero():
    cards = pd.DataFrame({"date": pd.to_datetime(["2025-01-06"] * 3 + ["2025-01-11"]),
                          "hour": [9, 9, 10, 9]})
    days = pd.to_datetime(["2025-01-06", "2025-01-07", "2025-01-11"])  # Mon, Tue, Sat
    table, sizes = task1.hourly(cards, days)
    assert sizes == {"weekday": 2, "weekend": 1}
    assert table.loc[9, "weekday_median"] == 1.0  # (2 + 0) / 2
    assert table.loc[9, "weekend_median"] == 1.0
    assert table.loc[3, "weekday_median"] == 0.0


def test_invalid_creation_time_is_not_counted_as_unassigned():
    bad = card(2, "2025-01-06 10:00", response_s=30)
    bad["Создан"] = pd.NaT
    k = task1.kpis(frame(card(1, "2025-01-06 10:00"), bad))
    assert k["bad_created"] == 1 and k["unassigned"] == 1 and k["sla_eligible"] == 0


def test_missing_column_is_named_in_the_error(tmp_path, monkeypatch):
    path = tmp_path / "cards.parquet"
    pd.DataFrame({"EntityId": [1]}).to_parquet(path)
    monkeypatch.setenv("SOC_PATH_INCIDENTS", str(path))
    with pytest.raises(DataFileError, match="Критичность"):
        read_parquet("incidents", ["EntityId", "Критичность"])
    assert list(read_parquet("incidents", ["EntityId", "x"], optional=("x",))) == ["EntityId"]
