"""Page 3: SHAP explanations for Team 9."""

import pandas as pd
from taipy.gui import Markdown

from pages import error_page
from src import cases, charts, task3
from src.common import num, pct, signed
from src.data_loader import DataFileError

TITLE = "SHAP · команда 9"
ALL = "Все исходы"
OUTCOME_TEXT = {"TP": "инцидент найден", "TN": "тревоги нет, верно",
                "FP": "ложная тревога", "FN": "инцидент пропущен"}
VALUE_WIDTH = 100  # one table row per feature; the full value is in the waterfall tooltip


def _score(value: float) -> str:
    return num(value, 6)


def _label(row) -> str:
    return f"{int(row['EntityId'])} · {row['outcome']} — {OUTCOME_TEXT[row['outcome']]}"


def audit_text(audit: dict) -> str:
    """Success is stated only when every check passed."""
    if not audit["passed"]:
        ids = ", ".join(str(int(i)) for i in audit["failing_ids"][:20]) or "нет"
        return (f"ВНИМАНИЕ: проверка вкладов НЕ пройдена. Карточек, где оценка не восстанавливается: "
                f"{len(audit['failing_ids'])} (EntityId: {ids}); несовпадений исхода с порогом: "
                f"{audit['outcome_mismatches']}. Объяснениям на этой странице доверять нельзя.")
    return f"✓ SHAP проверен: оценка восстанавливается для всех {audit['cards']} карточек."


def _value_map(card_id: int, features: list[str]) -> dict[str, str]:
    try:
        raw, values = task3.card_values()
    except DataFileError:
        return {f: task3.UNAVAILABLE for f in features}
    if card_id not in raw.index:
        return {f: task3.UNAVAILABLE for f in features}
    return {f: task3.display_value(raw.loc[card_id], values.loc[card_id], f) for f in features}


def _short_value(value: str) -> str:
    value = " ".join(str(value).split())
    return value if len(value) <= VALUE_WIDTH else value[: VALUE_WIDTH - 1] + "…"


def _evidence_view(card_id: int, row) -> dict:
    evidence = task3.evidence(card_id, row, _FEATURES)
    table = pd.DataFrame({
        "Признак (* сконструирован)": [
            f + (" *" if str(kind).startswith("сконструирован") else "")
            for f, kind in zip(evidence["feature"], evidence["kind"])],
        "Значение в карточке": evidence["card_value"].map(_short_value),
        "Вклад SHAP": evidence["shap"].map(lambda v: signed(v, 3)),
        "Инцидентов среди похожих": [
            f"{pct(s)} ({num(i)} из {num(n)})" if n else "—"
            for s, i, n in zip(evidence["share"], evidence["incidents"], evidence["similar"])],
        "Проверка": evidence["verdict"],
    })
    if (evidence["verdict"] == task3.UNAVAILABLE).all():
        # Without the card values no judgement about the explanation is shown.
        return {
            "t3_evidence": table,
            "t3_verdict": (f"{task3.UNAVAILABLE}: для проверки нужны cards_raw.parquet, "
                           "iavd_ml_dataset.parquet и freq_maps.json."),
        }
    review = cases.review(card_id, evidence)
    base = pct(evidence["base_share"].iloc[0])
    return {
        "t3_evidence": table,
        "t3_verdict": (f"**{review['judgement']}:** {review['short']}. "
                       f"Средняя доля инцидентов в истории: {base}."),
    }


def card_view(card_id: int) -> dict:
    """Everything that follows the card selector."""
    row = _TEAM[_TEAM["EntityId"] == card_id].iloc[0]
    steps = task3.waterfall(row, _FEATURES)
    return {
        "t3_fig_waterfall": charts.waterfall(steps, row, _value_map(card_id, steps["feature"])),
        "t3_score": _score(row["proba"]),
        "t3_decision": "инцидент" if row["proba"] >= task3.THRESHOLD else "не инцидент",
        "t3_actual": "инцидент" if row["y_true"] == 1 else "ложная тревога",
        "t3_outcome_name": f"{row['outcome']}: {OUTCOME_TEXT[row['outcome']]}",
        **_evidence_view(card_id, row),
    }


def importance_view(compare: bool) -> dict:
    team = task3.importance(_TEAM, _FEATURES)
    everyone = task3.importance(_DATA, _FEATURES) if compare else None
    return {"t3_fig_importance": charts.importance(team, everyone)}


def groups_view(outcome: str) -> dict:
    cards = _TEAM if outcome == ALL else _TEAM[_TEAM["outcome"] == outcome]
    features = list(task3.importance(_TEAM, _FEATURES).head(6).index)
    means, counts = task3.signed_by_outcome(cards, features)
    return {"t3_fig_groups": charts.signed_groups(means, counts, cards, features)}


def _set(state, view: dict):
    for name, value in view.items():
        setattr(state, name, value)


def t3_pick_card(state, *args):
    _set(state, card_view(int(state.t3_card.split()[0])))


def t3_toggle(state, *args):
    _set(state, importance_view(state.t3_compare))


def t3_pick_outcome(state, *args):
    _set(state, groups_view(state.t3_outcome))


def t3_reset(state, *args):
    state.t3_card = _DEFAULT_CARD
    state.t3_compare = False
    state.t3_outcome = ALL
    for view in (card_view(int(_DEFAULT_CARD.split()[0])), importance_view(False), groups_view(ALL)):
        _set(state, view)


def _kpi(label: str, variable: str) -> str:
    return f"<|part|class_name=kpi|\n{label}\n\n<|{{{variable}}}|text|class_name=kpi-value|>\n|>\n"


try:
    _DATA, _FEATURES = task3.load()
    _TEAM = task3.team_cards(_DATA)
    task3.check_team(_TEAM)
except (DataFileError, ValueError) as error:
    page = Markdown(error_page(TITLE, str(error)))
else:
    _LABELS = {int(r["EntityId"]): _label(r) for _, r in _TEAM.iterrows()}
    _DEFAULT_CARD = _LABELS[task3.CASE_IDS["FN"]]
    _AUDIT = task3.audit(_DATA)

    t3_card = _DEFAULT_CARD
    t3_compare = False
    t3_outcome = ALL
    # The three cards investigated in detail come first.
    t3_card_lov = [_LABELS[i] for i in [*task3.CASE_IDS.values(), *task3.OTHER_IDS]]
    t3_outcome_lov = [ALL, *task3.OUTCOMES]
    t3_threshold_text = num(task3.THRESHOLD, 4)
    t3_audit = audit_text(_AUDIT)
    for _view in (card_view(int(_DEFAULT_CARD.split()[0])), importance_view(False), groups_view(ALL)):
        globals().update(_view)

    _limit = ("SHAP объясняет решение модели, а не причину атаки. 8 карточек отобраны по 2 на исход: "
              "о точности в потоке по ним судить нельзя.")
    _passed = _limit + " " + t3_audit if _AUDIT["passed"] else _limit
    _warning = "" if _AUDIT["passed"] else "<|{t3_audit}|text|class_name=warning|>"
    chart = lambda name: f"<|chart|figure={{{name}}}|height={charts.PAGE3_HEIGHT}px|>"

    page = Markdown(
        f"""
<|layout|columns=1.4fr auto 1fr auto|class_name=filters|
<|{{t3_card}}|selector|lov={{t3_card_lov}}|dropdown|label=Карточка команды 9|on_change=t3_pick_card|>

<|{{t3_compare}}|toggle|label=Сравнить со всеми 320 карточками|on_change=t3_toggle|>

<|{{t3_outcome}}|selector|lov={{t3_outcome_lov}}|dropdown|label=Группа исхода (правый график)|on_change=t3_pick_outcome|>

<|Сбросить|button|on_action=t3_reset|>
|>

<|layout|columns=1 1 1 1 1|class_name=kpis|
{_kpi("Оценка модели lgbm_gate1__v001", "t3_score")}
{_kpi("Порог этой модели", "t3_threshold_text")}
{_kpi("Решение модели", "t3_decision")}
{_kpi("Вердикт аналитика", "t3_actual")}
{_kpi("Исход", "t3_outcome_name")}
|>

<|{{t3_verdict}}|text|mode=md|class_name=headline|>

<|part|class_name=limit|
{_passed}
|>

{_warning}

<|layout|columns=1 1 1|class_name=charts|
{chart("t3_fig_waterfall")}

{chart("t3_fig_importance")}

{chart("t3_fig_groups")}
|>

<|part|class_name=sheet-card table-card|
<|{{t3_evidence}}|table|show_all|size=small|class_name=compact-table|>
|>
"""
    )
