"""Synthetic fixtures, used only in tests."""

import math

import numpy as np
import pandas as pd
import pytest

from src import task3
from src.masking import identifiers, mask

BASE = -2.0


def tables(contributions, labels, teams=None):
    values = pd.DataFrame(contributions)
    ids = list(range(100, 100 + len(values)))
    proba = np.round(task3.sigmoid(BASE + values.sum(axis=1)), 6)
    outcome = [task3.outcome_of(y, p) for y, p in zip(labels, proba)]
    cards = pd.DataFrame({"team": teams or [9] * len(ids), "rank_in_team": range(1, len(ids) + 1),
                          "EntityId": ids, "y_true": labels, "proba": proba, "outcome": outcome})
    shap = pd.concat([pd.DataFrame({"EntityId": ids, "y_true": labels, "proba": proba,
                                    "outcome": outcome, "base": BASE}), values], axis=1)
    return cards, shap


def built(contributions, labels, teams=None):
    cards, shap = tables(contributions, labels, teams)
    features = task3.feature_names(shap)
    return task3.add_reconstruction(task3.join(cards, shap), features), features


FOUR = {"a": [4.0, -3.0, 1.0, -4.0], "b": [1.0, -1.0, -0.5, 1.0], "c": [0.5, 0.0, 0.2, -0.1]}


def test_metadata_is_not_a_feature():
    _, shap = tables(FOUR, [1, 0, 0, 1])
    shap["raw_score"] = 0.0
    assert task3.feature_names(shap) == ["a", "b", "c"]


def test_join_rejects_duplicates_mismatches_and_gaps():
    cards, shap = tables(FOUR, [1, 0, 0, 1])
    with pytest.raises(pd.errors.MergeError):
        task3.join(pd.concat([cards, cards.iloc[[0]]]), shap)
    wrong = shap.copy()
    wrong.loc[0, "y_true"] = 0
    with pytest.raises(ValueError):
        task3.join(cards, wrong)
    missing = shap.copy()
    missing.loc[0, "a"] = np.nan
    with pytest.raises(ValueError):
        task3.join(cards, missing)
    with pytest.raises(ValueError):
        task3.join(cards, shap.iloc[:-1])


def test_reconstruction_within_tolerance_and_raw_score_only_if_present():
    data, _ = built(FOUR, [1, 0, 0, 1])
    assert (data["residual"] <= task3.PROBA_TOLERANCE).all() and data["outcome_consistent"].all()
    assert "raw_residual" not in data
    cards, shap = tables(FOUR, [1, 0, 0, 1])
    shap["raw_score"] = BASE + shap[["a", "b", "c"]].sum(axis=1)
    checked = task3.add_reconstruction(task3.join(cards, shap), ["a", "b", "c"])
    assert checked["raw_residual"].max() <= 1e-6


def test_wrong_contribution_is_detected():
    data, features = built(FOUR, [1, 0, 0, 1])
    broken = data.drop(columns=["log_odds", "proba_reconstructed", "residual"])
    broken.loc[0, "a"] += 0.5
    assert 100 in task3.audit(task3.add_reconstruction(broken, features))["failing_ids"]


def test_sigmoid_is_stable():
    assert task3.sigmoid(1000) == 1.0 and 0 <= task3.sigmoid(-1000) < 1e-300
    assert task3.sigmoid(task3.logit(task3.THRESHOLD)) == pytest.approx(task3.THRESHOLD)


def test_team_selection_defaults_to_nine():
    data, _ = built(FOUR, [1, 0, 0, 1], teams=[9, 1, 9, 2])
    assert task3.team_cards(data)["EntityId"].tolist() == [100, 102]


def test_waterfall_top_plus_other_conserves_total():
    data, features = built(FOUR, [1, 0, 0, 1])
    row = data.iloc[0]
    steps = task3.waterfall(row, features, top=2)
    assert steps["feature"].tolist()[:2] == ["a", "b"]
    assert steps.iloc[-1]["value"] == pytest.approx(0.5)
    assert steps.iloc[0]["start"] == pytest.approx(BASE)
    assert steps.iloc[-1]["end"] == pytest.approx(row["log_odds"])


def test_importance_uses_absolute_and_groups_keep_sign():
    data, features = built(FOUR, [1, 0, 0, 1])
    assert task3.importance(data, features)["a"] == pytest.approx(3.0)  # signed mean would be -0.5
    means, counts = task3.signed_by_outcome(data, features)
    assert counts.sum() == 4 and means.loc["TN", "a"] == pytest.approx(-3.0)


def test_empty_outcome_group_stays_undefined():
    data, features = built(FOUR, [1, 0, 0, 1])
    means, counts = task3.signed_by_outcome(data[data["outcome"] == "TP"], features)
    assert counts["FN"] == 0 and math.isnan(means.loc["FN", "a"])


def test_history_assessment_rules():
    assert task3.assess(1.0, 5, 0.9, 0.1) == task3.NOT_CHECKABLE
    assert task3.assess(1.0, 50, 0.9, 0.1) == task3.SUPPORTS
    assert task3.assess(-1.0, 50, 0.9, 0.1) == task3.CONTRADICTS
    assert task3.assess(1.0, 50, 0.11, 0.1) == task3.NEUTRAL


def test_similar_cards_use_exact_match_for_frequent_values():
    column = pd.Series([0.0] * 60 + list(np.linspace(3, 6, 40)))
    selected, _ = task3.similar_mask(column, "cmd_entropy", 0.0)
    assert selected.sum() == 60
    missing, _ = task3.similar_mask(pd.Series(["x", None, None]), "Алерт", None)
    assert missing.tolist() == [False, True, True]


def test_masking_hides_hosts_accounts_and_addresses():
    card = {"Hostname Цели": r"\pc-ivanov.corp.lan\pc-ivanov", "suser": r"iaivd\ivanov-a",
            "Значение Инцидента (группировка)": '["8.8.4.4|src"]'}
    text = mask(r'Пользователь "ivanov-a" на узле pc-ivanov.corp.lan, 8.8.4.4 и 10.1.2.3, '
                r'C:\Users\petrov\x.exe', identifiers(card))
    for secret in ("ivanov", "petrov", "8.8.4.4", "10.1.2.3"):
        assert secret not in text
    assert "8.8.x.x (внешн.)" in text and "10.1.x.x (внутр.)" in text


# ---- version-specific checks on the real local files (skipped when absent) ----

def test_real_files_team_nine_manifest():
    try:
        data, features = task3.load()
    except task3.DataFileError:
        pytest.skip("local course files are not available")
    team = task3.team_cards(data)
    assert len(features) == 73
    assert team["EntityId"].tolist() == [522884, 520015, 526940, 521241, 523455, 524095, 528237, 519646]
    assert team["outcome"].value_counts().to_dict() == {"TP": 2, "TN": 2, "FP": 2, "FN": 2}
    assert data["residual"].max() <= task3.PROBA_TOLERANCE


def test_masking_hides_names_in_registry_value():
    from src.masking import mask

    assert mask("изменил в реестре параметр (ivanova), отвечающий") == \
        "изменил в реестре параметр (<имя>), отвечающий"
    assert "ivanova" not in mask('значение параметра реестра "(ivanova)" на хосте')
    assert "(Default)" in mask("параметр (Default)")


@pytest.mark.parametrize("column, value", [("base", np.nan), ("base", np.inf)])
def test_join_rejects_unusable_base(column, value):
    cards, shap = tables(FOUR, [1, 0, 0, 1])
    shap.loc[0, column] = value
    with pytest.raises(ValueError, match="base"):
        task3.join(cards, shap)


def test_join_rejects_labels_outside_zero_one():
    cards, shap = tables(FOUR, [1, 0, 0, 1])
    cards.loc[0, "y_true"] = shap.loc[0, "y_true"] = 2
    with pytest.raises(ValueError, match="y_true"):
        task3.join(cards, shap)


def test_audit_fails_on_nan_or_wrong_residual_and_raw_score():
    data, _ = built(FOUR, [1, 0, 0, 1])
    assert task3.audit(data)["passed"]
    for bad in (np.nan, 0.5):
        broken = data.copy()
        broken.loc[0, "residual"] = bad
        result = task3.audit(broken)
        assert not result["passed"] and result["failing_ids"] == [100]
    assert not task3.audit(data.assign(raw_residual=1.0))["passed"]


def test_team_with_other_cards_is_reported():
    data, _ = built(FOUR, [1, 0, 0, 1])
    with pytest.raises(ValueError, match="528237"):
        task3.check_team(data)
