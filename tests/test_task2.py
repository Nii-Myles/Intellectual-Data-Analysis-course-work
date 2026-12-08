"""Synthetic fixtures, used only in tests."""

import math

import numpy as np
import pandas as pd
import pytest

from src import charts, task2
from src.common import select, wilson


def frame(scores, labels, categories=None, ids=None):
    n = len(scores)
    return task2.prepare(pd.DataFrame({
        "incident_id": ids or list(range(n)),
        "timestamp": pd.Timestamp("2025-09-10 12:00", tz="UTC"),
        "y": labels, "y_pred": [int(s >= 0.18) for s in scores], "true_incident_proba": scores,
        "Критичность": "Средняя", "Пиктограмма IRP": categories or ["c"] * n,
        "Вердикт": None, "version": task2.MODEL_VERSION,
    }))


BASIC = frame([0.9, 0.18, 0.1, 0.5, 0.05, 0.01], [1, 1, 1, 0, 0, 0])


def test_known_confusion_matrix_and_metrics():
    m = task2.metrics(BASIC, 0.18)
    assert (m["tp"], m["fn"], m["fp"], m["tn"], m["n"]) == (2, 1, 1, 2, 6)
    assert m["fnr"] == pytest.approx(1 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["precision"] == pytest.approx(2 / 3) and m["fpr"] == pytest.approx(1 / 3)
    assert m["agreement"] == pytest.approx(4 / 6) and m["prioritized_share"] == 0.5
    assert m["false_among_prioritized"] == pytest.approx(1 / 3)


def test_missing_and_non_binary_labels_and_bad_scores_are_excluded():
    data = frame([0.9, 0.9, 0.9, 0.9, 1.5, np.nan], [1, np.nan, -1, -2, 1, 1])
    assert int(data["evaluable"].sum()) == 1 and task2.metrics(data, 0.18)["n"] == 1


def test_duplicates_and_other_model_versions():
    with pytest.raises(ValueError):
        frame([0.1, 0.2], [0, 1], ids=[7, 7])
    raw = BASIC.drop(columns=["date", "score_valid", "evaluable"]).copy()
    raw.loc[0, "version"] = "other-model"
    assert len(task2.prepare(raw)) == 5


def test_threshold_is_inclusive_at_both_ends():
    data = frame([0.0, 1.0, 0.18], [1, 1, 1])
    assert task2.metrics(data, 0)["tp"] == 3
    assert task2.metrics(data, 1)["tp"] == 1
    assert task2.metrics(data, 0.18)["tp"] == 2
    assert task2.metrics(data, 0.1 + 0.08)["tp"] == 2  # float noise from the slider


def test_zero_denominators_are_undefined():
    data = frame([0.01, 0.02], [0, 0])
    m = task2.metrics(data, 0.5)
    assert math.isnan(m["fnr"]) and math.isnan(m["precision"])
    assert task2.gains(data).empty and math.isnan(task2.gain_at(task2.gains(data), 0.25))


def test_threshold_curve_is_monotone_and_matches_metrics():
    rng = np.random.default_rng(1)
    data = frame(np.round(rng.random(200), 2).tolist(), rng.integers(0, 2, 200).tolist())
    curve = task2.threshold_curve(data, current=0.37)
    assert (curve["fnr"].diff().dropna() >= 0).all()
    assert (curve["prioritized_share"].diff().dropna() <= 0).all()
    for t in (0.0, 0.18, 0.37, 1.0):
        point = curve[np.isclose(curve["threshold"], t)].iloc[0]
        m = task2.metrics(data, t)
        assert point["fnr"] == pytest.approx(m["fnr"])
        assert point["prioritized_share"] == pytest.approx(m["prioritized_share"])


def test_gain_curve_endpoints_monotone_and_ties():
    curve = task2.gains(BASIC)
    assert curve.iloc[0][["queue", "found"]].tolist() == [0, 0]
    assert curve.iloc[-1][["queue", "found"]].tolist() == [1, 1]
    assert curve["found"].is_monotonic_increasing and curve["queue"].is_monotonic_increasing
    tied = task2.gains(frame([0.5] * 4, [1, 0, 0, 0]))
    assert len(tied) == 2
    assert task2.gain_at(tied, 0.25) == pytest.approx(0.25)  # expectation over random tie order


def test_category_denominators_and_filters():
    data = frame([0.9] * 20 + [0.01] * 5 + [0.01, 0.01], [1] * 27,
                 categories=["big"] * 25 + ["small"] * 2)
    table = task2.category_errors(data, 0.18)
    assert (table.loc["big", "positives"], table.loc["big", "fn"], table.loc["big", "enough"]) == (25, 5, True)
    assert not table.loc["small", "enough"]
    assert table["positives"].sum() == task2.metrics(data, 0.18)["positives"]
    subset = select(data, category=["small"])
    assert task2.metrics(subset, 0.18)["n"] == 2
    assert len(select(data, start="2025-09-11")) == 0


def _scored(labels, scores, levels=None):
    frame = pd.DataFrame({"label": labels, "score": scores, "evaluable": True})
    if levels is not None:
        frame["risk_level"] = levels
    return frame


def test_wilson_interval_known_values():
    low, high = wilson(335, 1666)
    assert round(low, 3) == 0.183 and round(high, 3) == 0.221
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == pytest.approx(1.0)
    assert all(np.isnan(wilson(0, 0)))


def test_roc_auc_average_precision_and_f1():
    frame = _scored([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])
    assert task2.roc_auc(frame) == pytest.approx(0.75)
    assert task2.average_precision(frame) == pytest.approx((1 + 2 / 3) / 2)
    assert task2.metrics(frame, 0.75)["f1"] == pytest.approx(0.5)
    assert task2.roc_auc(_scored([1, 0], [0.5, 0.5])) == pytest.approx(0.5)


def test_error_cost_and_break_even():
    frame = _scored([1, 1, 0, 0, 0], [0.9, 0.2, 0.3, 0.3, 0.1])
    cheap = task2.cheapest(task2.cost_curve(frame, 1))
    dear = task2.cheapest(task2.cost_curve(frame, 10))
    assert cheap["cost"] == 1 and cheap["threshold"] == pytest.approx(0.31)
    assert dear["cost"] == 2 and dear["threshold"] == pytest.approx(0.11)
    low, high = task2.metrics(frame, 0.2), task2.metrics(frame, 0.5)
    assert task2.break_even(low, high) == pytest.approx(2.0)


def test_calibration_bins_and_risk_bands():
    frame = _scored([0, 1, 1], [0.05, 0.95, 1.0], levels=[1, 4, 4])
    bins = task2.calibration(frame)
    assert bins["n"].tolist() == [1, 2] and bins["share"].tolist() == [0.0, 1.0]
    bands = task2.risk_bands(frame)
    assert bands.loc[4, "incidents"] == 2 and bands.loc[1, "share_of_incidents"] == 0
    assert task2.risk_bands(_scored([1], [0.5])).empty


def test_threshold_chart_keeps_queue_share_without_incidents():
    curve = task2.threshold_curve(frame([0.9, 0.1], [0, 0]))
    figure = charts.threshold_tradeoff(curve, 0.18, 0.18)
    assert [trace.name for trace in figure.data] == ["Доля карточек в приоритетной очереди"]
