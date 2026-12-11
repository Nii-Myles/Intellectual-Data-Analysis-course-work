"""Page 2: trust in the model predictions."""

import pandas as pd
from taipy.gui import Markdown

from pages import date_bounds, error_page, is_complete_range, parse_range
from src import charts, task2
from src.common import NO_DATA, num, ordered_severities, pct, select
from src.data_loader import DataFileError

TITLE = "Инференс модели"
DEFAULT = task2.DEFAULT_THRESHOLD


def _headline(m, curve) -> str:
    """The one result of the page; it follows the filters and the threshold."""
    if not m["positives"]:
        return f"{NO_DATA}: в выборке нет реальных инцидентов."
    return (f"Модель пропускает **{num(m['fn'])} из {num(m['positives'])}** инцидентов "
            f"(**{pct(m['fnr'])}**, 95 % интервал {pct(m['fnr_low'])} – {pct(m['fnr_high'])}); "
            f"первые 25 % очереди содержат {pct(task2.gain_at(curve, 0.25))}: помогает сортировать, "
            "закрывать алерты по ней нельзя.")


def _limitation(m, total: int) -> str:
    return (f"Оценка — не откалиброванная вероятность; пороги подбираются на прошлых данных. Без метки: "
            f"{num(total - m['n'])} из {num(total)} оценок. Категории с < "
            f"{task2.MIN_CATEGORY_POSITIVES} инцидентами не показаны.")


def _band_table(bands) -> pd.DataFrame:
    return pd.DataFrame({
        "Уровень": [str(int(level)) for level in bands.index],
        "Оценка": [f"{num(low, 2)} – {num(high, 2)}" for low, high in zip(bands["low"], bands["high"])],
        "Карточек": [num(v) for v in bands["n"]],
        "Инцидентов": [num(v) for v in bands["incidents"]],
        "Доля инц.": [pct(v) for v in bands["share_of_incidents"]],
    })


def _band_note(bands, threshold: float) -> str:
    if not len(bands) or not bands["incidents"].sum():
        return f"{NO_DATA}."
    inside = bands[(bands["low"] <= threshold) & (threshold <= bands["high"])]
    where = f"Порог {num(threshold, 2)} лежит внутри уровня {int(inside.index[0])}. " if len(inside) else ""
    return (f"{where}В нижнем уровне {pct(bands.iloc[0]['share_of_incidents'])} всех инцидентов: "
            "«низкий риск» не значит «инцидентов нет».")


def build_view(frame, start=None, end=None, severities=(), categories=(),
               threshold=DEFAULT, cost_ratio=task2.DEFAULT_COST_RATIO) -> dict:
    data = select(frame, start, end, severity=list(severities), category=list(categories))
    threshold = round(float(threshold), 2)
    m = task2.metrics(data, threshold)
    curve = task2.gains(data)
    costs = task2.cost_curve(data, cost_ratio)
    best = task2.cheapest(costs) if m["positives"] else None
    bands = task2.risk_bands(data)
    return {
        "t2_cost_label": num(cost_ratio),
        "t2_fnr": pct(m["fnr"]),
        "t2_fn": f"{num(m['fn'])} из {num(m['positives'])}",
        "t2_recall": pct(m["recall"]),
        "t2_precision": pct(m["precision"]),
        "t2_queue": pct(m["prioritized_share"]),
        "t2_agreement": pct(m["agreement"]),
        "t2_threshold_label": num(threshold, 2),
        "t2_headline": _headline(m, curve),
        "t2_limit": _limitation(m, len(data)),
        "t2_fig_confusion": charts.confusion(m, threshold),
        "t2_fig_gains": charts.gains(curve),
        "t2_fig_categories": charts.category_misses(task2.category_errors(data, threshold)),
        "t2_fig_threshold": charts.threshold_tradeoff(
            task2.threshold_curve(data, threshold), threshold, DEFAULT),
        "t2_fig_cost": charts.error_cost(costs, best, threshold, DEFAULT, cost_ratio),
        "t2_bands": _band_table(bands),
        "t2_band_note": _band_note(bands, threshold),
    }


def t2_apply(state, *args):
    if not is_complete_range(state.t2_dates):
        return
    start, end = parse_range(state.t2_dates)
    view = build_view(_FRAME, start, end, state.t2_severity, state.t2_category, state.t2_threshold,
                      state.t2_cost)
    for name, value in view.items():
        setattr(state, name, value)


def t2_reset(state, *args):
    state.t2_dates = date_bounds(_FRAME["date"])
    state.t2_severity = []
    state.t2_category = []
    state.t2_threshold = DEFAULT
    state.t2_cost = task2.DEFAULT_COST_RATIO
    t2_apply(state)


def _kpi(label: str, variable: str, extra: str = "") -> str:
    return (f"<|part|class_name=kpi {extra}|\n{label}\n\n"
            f"<|{{{variable}}}|text|class_name=kpi-value|>\n|>\n")


try:
    _FRAME = task2.load()
except (DataFileError, ValueError) as error:
    page = Markdown(error_page(TITLE, str(error)))
else:
    t2_dates = date_bounds(_FRAME["date"])
    t2_min, t2_max = date_bounds(_FRAME["date"])
    t2_severity: list = []
    t2_category: list = []
    t2_threshold = DEFAULT
    t2_cost = task2.DEFAULT_COST_RATIO
    t2_severity_lov = ordered_severities(_FRAME["severity"])
    t2_category_lov = sorted(_FRAME["category"].unique().tolist())
    globals().update(build_view(_FRAME))

    chart = lambda name, height="calc((100dvh - 280px) / 2)": f"<|chart|figure={{{name}}}|height={height}|>"
    page = Markdown(
        f"""
<|layout|columns=490px auto 1fr 1fr auto|class_name=filters|
<|{{t2_dates}}|date_range|label_start=Оценены с|label_end=по|format=dd.MM.yyyy|min={{t2_min}}|max={{t2_max}}|>

<|Применить период|button|on_action=t2_apply|>

<|{{t2_severity}}|selector|lov={{t2_severity_lov}}|multiple|dropdown|label=Критичность (пусто = все)|on_change=t2_apply|>

<|{{t2_category}}|selector|lov={{t2_category_lov}}|multiple|dropdown|label=Категория (пусто = все)|on_change=t2_apply|>

<|Сбросить|button|on_action=t2_reset|>
|>

<|layout|columns=330px 1fr|class_name=slider-row|
<|part|
Порог модели {task2.MODEL_VERSION}: **<|{{t2_threshold_label}}|text|raw|>**
|>

<|{{t2_threshold}}|slider|min=0|max=1|step=0.01|on_change=t2_apply|change_delay=250|>
|>

<|layout|columns=1 1 1 1 1 1|class_name=kpis|
{_kpi("Пропущено инцидентов (FNR)", "t2_fnr", "danger")}
{_kpi("Пропущено, штук", "t2_fn", "danger")}
{_kpi("Найдено (recall)", "t2_recall")}
{_kpi("Точность выделенных", "t2_precision")}
{_kpi("Приоритетная очередь", "t2_queue")}
{_kpi("Согласие с SOC", "t2_agreement")}
|>

<|{{t2_headline}}|text|mode=md|class_name=headline|>

<|{{t2_limit}}|text|class_name=limit|>

<|layout|columns=1 1 1|class_name=charts|
{chart("t2_fig_confusion")}

{chart("t2_fig_gains")}

{chart("t2_fig_categories")}
|>

<|layout|columns=1 1 1|class_name=charts|
{chart("t2_fig_threshold")}

<|part|class_name=sheet-card|
<|layout|columns=300px 1fr|class_name=slider-row|
<|part|
Пропуск = **<|{{t2_cost_label}}|text|raw|>** ложных тревог (допущение)
|>

<|{{t2_cost}}|slider|min=1|max=30|step=1|on_change=t2_apply|change_delay=250|>
|>

{chart("t2_fig_cost", "calc((100dvh - 280px) / 2 - 45px)")}
|>

<|part|class_name=sheet-card table-card|
**Уровень риска модели** и фактические инциденты

<|{{t2_bands}}|table|show_all|size=small|class_name=compact-table|>

<|{{t2_band_note}}|text|class_name=limit|>
|>
|>
"""
    )
