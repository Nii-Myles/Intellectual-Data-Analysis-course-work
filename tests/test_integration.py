"""Checks on the real local files against independent plain aggregations."""

import json

import pandas as pd
import pytest

from scripts.update_case_snapshot import SNAPSHOT, snapshot
from src import task1, task2
from src.data_loader import DataFileError, locate


def real_file(key):
    try:
        return locate(key)
    except DataFileError:
        pytest.skip("local course files are not available")


def test_task1_matches_independent_counts():
    raw = pd.read_parquet(real_file("incidents"), columns=list(task1.COLUMNS))
    k = task1.kpis(task1.load())
    assert k["total"] == len(raw)
    assert k["real"] == raw["Вердикт"].isin(["Решён", "Решен"]).sum()
    assert k["false_alarm"] == (raw["Вердикт"] == "False Positive").sum()
    seconds = (raw["Дата взятия в работу"] - raw["Создан"]).dt.total_seconds()
    eligible = (seconds >= 0) & (raw["SLA по взятию в работу Атаки"] > 0)
    assert k["sla_eligible"] == eligible.sum()
    assert k["sla_breaches"] == (eligible & (seconds * 1000 > raw["SLA по взятию в работу Атаки"])).sum()
    parts = ("valid_response", "negative_interval", "unassigned", "bad_created")
    assert sum(k[p] for p in parts) == k["total"]
    breaches, total, _ = task1.sla_heatmap(task1.load())
    assert total.to_numpy().sum() == k["sla_eligible"]
    assert breaches.to_numpy().sum() == k["sla_breaches"]
    assert task1.weekly(task1.load())["total"].sum() == k["total"]


def test_task2_matches_stored_confusion_labels():
    raw = pd.read_parquet(real_file("predictions"), columns=["confusion", "y"])
    data = task2.load()
    m = task2.metrics(data, task2.DEFAULT_THRESHOLD)
    stored = raw["confusion"].value_counts()
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == tuple(stored[k] for k in ("TP", "FN", "FP", "TN"))
    assert task2.stored_mismatches(data) == 0
    assert m["n"] == raw["y"].isin([0, 1]).sum()


def test_pages_build_with_real_data():
    for key in ("incidents", "predictions", "cards_practice", "shap_cards"):
        real_file(key)
    from pages import model_evaluation, overview, shap_explanation

    empty = overview.build_view(task1.load(), severities=["нет такой"])
    assert empty["t1_total"] == "0" and empty["t1_sla"] == "Нет данных"
    assert model_evaluation.build_view(task2.load(), threshold=0.5)["t2_threshold_label"] == "0,50"
    for label in shap_explanation.t3_card_lov:
        view = shap_explanation.card_view(int(label.split()[0]))
        assert view["t3_fig_waterfall"].data
    assert len(shap_explanation.t3_card_lov) == 8
    for label in shap_explanation.t3_card_lov:
        view = shap_explanation.card_view(int(label.split()[0]))
        assert len(view["t3_evidence"]) == 8 and view["t3_verdict"].startswith("**")


def test_reviewed_card_numbers_have_not_changed():
    """The card reviews are written by hand: if the numbers move, reread the text."""
    for key in ("cards_practice", "shap_cards", "cards_raw", "ml_dataset", "freq_maps"):
        real_file(key)
    stored = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    current = snapshot()
    assert sorted(current) == sorted(stored)
    for card_id, values in stored.items():
        assert current[card_id] == values, (
            f"Card {card_id} changed: check its text in src/cases.py, then run "
            "python -m scripts.update_case_snapshot")
