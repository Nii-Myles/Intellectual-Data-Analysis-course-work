"""Page 3: SHAP explanations for Team 9."""

import pandas as pd
from taipy.gui import Markdown

from pages import error_page, explain
from src import cases, charts, task3
from src.common import num, pct, signed
from src.data_loader import DataFileError

TITLE = "SHAP · команда 9"
ALL = "Все исходы"


def _score(value: float) -> str:
    return num(value, 6)


def _label(row) -> str:
    return f"{int(row['EntityId'])} · {row['outcome']}"


def audit_text(audit: dict) -> str:
    """Success is stated only when every check passed."""
    if not audit["passed"]:
        ids = ", ".join(str(int(i)) for i in audit["failing_ids"][:20]) or "нет"
        return (f"ВНИМАНИЕ: проверка вкладов НЕ пройдена. Карточек, где оценка не восстанавливается: "
                f"{len(audit['failing_ids'])} (EntityId: {ids}); несовпадений исхода с порогом: "
                f"{audit['outcome_mismatches']}. Объяснениям на этой странице доверять нельзя.")
    raw = ("Независимого raw_score в файле нет, поэтому это проверка восстановления вероятности."
           if audit["max_raw_residual"] is None else
           f"Сверка с raw_score тоже пройдена (максимум {audit['max_raw_residual']:.2e}).")
    return (f"Проверка вкладов: для всех {audit['cards']} карточек base + сумма вкладов восстанавливает "
            f"оценку; максимальное расхождение {audit['max_residual']:.2e} (команда 9: "
            f"{audit['team_max_residual']:.2e}, допуск 6e-07), несовпадений исхода с порогом 0. {raw}")


def _value_map(card_id: int, features: list[str]) -> dict[str, str]:
    try:
        raw, values = task3.card_values()
    except DataFileError:
        return {f: task3.UNAVAILABLE for f in features}
    if card_id not in raw.index:
        return {f: task3.UNAVAILABLE for f in features}
    return {f: task3.display_value(raw.loc[card_id], values.loc[card_id], f) for f in features}


def card_view(card_id: int) -> dict:
    row = _TEAM[_TEAM["EntityId"] == card_id].iloc[0]
    steps = task3.waterfall(row, _FEATURES)
    actual = "реальный инцидент" if row["y_true"] == 1 else "ложная тревога"
    predicted = "инцидент" if row["proba"] >= task3.THRESHOLD else "не инцидент"
    up = steps.iloc[:-1].query("value > 0").head(2)["feature"].tolist()
    down = steps.iloc[:-1].query("value < 0").head(2)["feature"].tolist()
    return {
        "t3_fig_waterfall": charts.waterfall(steps, row, _value_map(card_id, steps["feature"])),
        "t3_summary": (
            f"**Карточка {card_id}, {row['outcome']}.** Оценка модели {_score(row['proba'])} при пороге "
            f"{num(task3.THRESHOLD, 4)} → «{predicted}»; вердикт аналитика: {actual}. Восстановлено из "
            f"вкладов: {_score(row['proba_reconstructed'])} (расхождение "
            f"{row['residual']:.1e})."
        ),
        "t3_say_waterfall": (
            f"**Вывод.** Сильнее всего повышают оценку: {', '.join(up) or 'нет'}; понижают: "
            f"{', '.join(down) or 'нет'}. Вклады — в лог-шансах, это не проценты и не причины атаки."
        ),
    }


def importance_view(compare: bool) -> dict:
    team = task3.importance(_TEAM, _FEATURES)
    everyone = task3.importance(_DATA, _FEATURES) if compare else None
    top = list(team.head(3).index)
    text = f"**Вывод.** Для 8 карточек команды впереди: {', '.join(top)}."
    if compare:
        text += (f" По всем 320 впереди: {', '.join(everyone.head(3).index)} — важность зависит от "
                 "набора карточек.")
    return {"t3_fig_importance": charts.importance(team, everyone), "t3_say_importance": text}


def groups_view(outcome: str) -> dict:
    cards = _TEAM if outcome == ALL else _TEAM[_TEAM["outcome"] == outcome]
    features = list(task3.importance(_TEAM, _FEATURES).head(6).index)
    means, counts = task3.signed_by_outcome(cards, features)
    all_means, _ = task3.signed_by_outcome(_TEAM, features)
    gap = (all_means.loc["TP"] - all_means.loc["FN"]).abs().idxmax()
    return {
        "t3_fig_groups": charts.signed_groups(means, counts, cards, features),
        "t3_say_groups": (
            f"**Вывод.** Найденные и пропущенные инциденты сильнее всего расходятся по «{gap}»: "
            f"TP {signed(all_means.loc['TP', gap])}, FN {signed(all_means.loc['FN', gap])}. В каждой группе "
            "всего 2 карточки — это наблюдение, а не статистика. Вывод всегда описывает все 8 карточек "
            "команды, независимо от выбранной группы."
        ),
    }


def case_view(label: str) -> dict:
    card_id = int(label.split()[0])
    row = _TEAM[_TEAM["EntityId"] == card_id].iloc[0]
    evidence = task3.evidence(card_id, row, _FEATURES)
    table = pd.DataFrame({
        "Признак": evidence["feature"],
        "Тип": evidence["kind"],
        "Значение в карточке": evidence["card_value"],
        "Вклад SHAP": evidence["shap"].map(lambda v: signed(v, 3)),
        "Как искали похожие": evidence["rule"],
        "Инцидентов среди похожих": [
            f"{pct(s)} ({num(i)} из {num(n)})" if n else "—"
            for s, i, n in zip(evidence["share"], evidence["incidents"], evidence["similar"])],
        "Проверка": evidence["verdict"],
    })
    base = evidence["base_share"].iloc[0]
    if (evidence["verdict"] == task3.UNAVAILABLE).all():
        # Without the card values no judgement about the explanation is shown.
        return {
            "t3_evidence": table,
            "t3_review": (
                f"### {task3.UNAVAILABLE}\n\nДля проверки нужны cards_raw.parquet, "
                "iavd_ml_dataset.parquet и freq_maps.json."
            ),
            "t3_history_note": "История для сравнения не загружена.",
        }
    review = cases.review(card_id, evidence)
    return {
        "t3_evidence": table,
        "t3_review": (
            f"### {review['judgement']}\n\n"
            f"**Что видит модель.** {review['why']}\n\n"
            f"**Что установил аналитик** (пересказ полей «Комментарий», «Решение», «Принятые меры»; "
            f"модель их не получает). {review['analyst']}\n\n"
            f"**Ограничения и альтернативное объяснение.** {review['doubt']}\n\n"
            f"**Что проверить в SOC.** {review['check']}"
        ),
        "t3_history_note": (
            "История — размеченные карточки окна обучения (июнь–август 2025), средняя доля "
            f"инцидентов {pct(base)}. Совпадение с историей — это связь, а не доказательство: модель "
            "учитывает сочетания признаков. Значения восстановлены по учебному коду (до кодирования "
            "признаков); тексты разборов написаны вручную для этой версии данных. Источники: "
            "cards_raw.parquet, iavd_ml_dataset.parquet, freq_maps.json."
        ),
    }


def _set(state, view: dict):
    for name, value in view.items():
        setattr(state, name, value)


def t3_pick_card(state, *args):
    _set(state, card_view(int(state.t3_card.split()[0])))


def t3_pick_case(state, *args):
    _set(state, case_view(state.t3_case))
    # The investigated card is shown on the waterfall as well.
    state.t3_card = state.t3_case
    t3_pick_card(state)


def t3_toggle(state, *args):
    _set(state, importance_view(state.t3_compare))


def t3_pick_outcome(state, *args):
    _set(state, groups_view(state.t3_outcome))


def t3_reset(state, *args):
    state.t3_card = _DEFAULT_CARD
    state.t3_case = _DEFAULT_CARD
    state.t3_compare = False
    state.t3_outcome = ALL
    for view in (card_view(int(_DEFAULT_CARD.split()[0])), case_view(_DEFAULT_CARD),
                 importance_view(False), groups_view(ALL)):
        _set(state, view)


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
    t3_case = _DEFAULT_CARD
    t3_compare = False
    t3_outcome = ALL
    t3_card_lov = list(_LABELS.values())
    t3_case_lov = [_LABELS[i] for i in [*task3.CASE_IDS.values(), *task3.OTHER_IDS]]
    t3_outcome_lov = [ALL, *task3.OUTCOMES]
    t3_overview = pd.DataFrame({
        "Ранг": _TEAM["rank_in_team"],
        "EntityId": _TEAM["EntityId"].astype(str),
        "Оценка модели": _TEAM["proba"].map(_score),
        "Вердикт": _TEAM["y_true"].map({1: "инцидент", 0: "ложная тревога"}),
        "Решение модели": (_TEAM["proba"] >= task3.THRESHOLD).map(
            {True: "инцидент", False: "не инцидент"}),
        "Исход": _TEAM["outcome"],
    }).reset_index(drop=True)
    t3_audit = audit_text(_AUDIT)
    _AUDIT_CLASS = "scope" if _AUDIT["passed"] else "warning"
    t3_label_warning = cases.LABEL_WARNING
    for _view in (card_view(int(_DEFAULT_CARD.split()[0])), case_view(_DEFAULT_CARD),
                  importance_view(False), groups_view(ALL)):
        globals().update(_view)

    page = Markdown(
        f"""
## {TITLE}

Модель **lgbm_gate1__v001**, порог 0,0193. SHAP объясняет решение модели, а не причину атаки.
Восемь карточек отобраны поровну по исходам (2 TP, 2 TN, 2 FP, 2 FN), поэтому по ним **нельзя**
судить о точности модели в потоке. Это другая модель и другой порог, чем на странице «Инференс».

**TP** — инцидент найден; **TN** — тревоги нет, и это верно; **FP** — модель подняла ложную тревогу;
**FN** — модель пропустила настоящий инцидент.

<|{{t3_overview}}|table|show_all|>

<|{{t3_audit}}|text|class_name={_AUDIT_CLASS}|>

<|part|class_name=panel|
<|layout|columns=1 auto|class_name=filters|
<|{{t3_card}}|selector|lov={{t3_card_lov}}|dropdown|label=Карточка команды 9|on_change=t3_pick_card|>

<|Сбросить|button|on_action=t3_reset|>
|>

<|{{t3_summary}}|text|mode=md|>

<|chart|figure={{t3_fig_waterfall}}|height=530px|>
""" + explain(
            "Путь от базового значения к итогу: 8 крупнейших вкладов и сумма всех остальных.",
            "Водопад показывает направление и размер каждого вклада, а их сумма в точности даёт "
            "решение по карточке.",
            "t3_say_waterfall") + """
|>

<|part|class_name=panel|
<|{t3_compare}|toggle|label=Сравнить со всеми 320 карточками практики|on_change=t3_toggle|>

<|chart|figure={t3_fig_importance}|height=470px|>
""" + explain(
            "Десять признаков с наибольшей средней величиной вклада, независимо от знака.",
            "Среднее по модулю не даёт положительным и отрицательным вкладам взаимно уничтожиться; "
            "полосы легко ранжировать.",
            "t3_say_importance") + """
|>

<|part|class_name=panel|
<|{t3_outcome}|selector|lov={t3_outcome_lov}|dropdown|label=Группа исхода|on_change=t3_pick_outcome|>

<|chart|figure={t3_fig_groups}|height=530px|>
""" + explain(
            "Средний вклад со знаком по шести главным признакам для TP, TN, FP и FN команды 9; "
            "значения по каждой карточке — в подсказке.",
            "Расходящиеся полосы от нуля показывают, куда признак тянул решение в каждой группе.",
            "t3_say_groups") + """
|>

<|part|class_name=panel|
### Можно ли подтвердить объяснение исходными данными?

Таблица вместо графика: аналитику нужны точные значения полей, чтобы перепроверить каждое из них.
Узлы, учётные записи и адреса замаскированы. Первые три карточки — основной разбор (TP, FP, FN),
дальше остальные пять.

<|{t3_case}|toggle|lov={t3_case_lov}|on_change=t3_pick_case|>

<|{t3_review}|text|mode=md|>

<|{t3_evidence}|table|show_all|>

<|{t3_history_note}|text|class_name=scope|>

<|{t3_label_warning}|text|class_name=warning|>
|>
"""
    )
