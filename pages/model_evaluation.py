"""Page 2: trust in the model predictions."""

import pandas as pd
from taipy.gui import Markdown

from pages import date_bounds, error_page, explain, is_complete_range, parse_range
from src import charts, task2
from src.common import NO_DATA, num, ordered_severities, pct, select
from src.data_loader import DataFileError

TITLE = "Инференс модели"
DEFAULT = task2.DEFAULT_THRESHOLD


def _finding_confusion(m) -> str:
    if not m["positives"]:
        return f"**Вывод.** {NO_DATA}: в выборке нет реальных инцидентов."
    return (f"**Вывод.** Из {num(m['positives'])} реальных инцидентов модель пропустила "
            f"**{num(m['fn'])} ({pct(m['fnr'])})**. Из {num(m['prioritized'])} выделенных ею карточек "
            f"ложных — {num(m['fp'])} ({pct(m['false_among_prioritized'])}). Автоматически закрывать "
            "невыделенные карточки нельзя.")


def _finding_gains(curve) -> str:
    if curve.empty:
        return f"**Вывод.** {NO_DATA}."
    found = task2.gain_at(curve, 0.25)
    return (f"**Вывод.** Среди размеченных карточек первые 25 % очереди по оценке модели содержат "
            f"{pct(found)} подтверждённых инцидентов против 25 % при случайном порядке. Кривая не зависит от порога: она использует только порядок "
            "оценок.")


def _finding_categories(table, label: str) -> str:
    shown = table[table["enough"]]
    if shown.empty:
        return f"**Вывод.** Нет групп с ≥ {task2.MIN_CATEGORY_POSITIVES} реальными инцидентами."
    first = shown.iloc[0]
    return (f"**Вывод.** Слабее всего — «{shown.index[0]}»: пропущено {num(first['fn'])} из "
            f"{num(first['positives'])} ({pct(first['fnr'])}). Ошибки распределены по {label} "
            f"неравномерно: от {pct(shown['fnr'].min())} до {pct(shown['fnr'].max())}.")


def _finding_threshold(current, default, threshold) -> str:
    if not current["n"]:
        return f"**Вывод.** {NO_DATA}."
    if not current["positives"]:
        return (f"**Вывод.** Реальных инцидентов в выборке нет, доля пропусков не определена. В очереди "
                f"при пороге {num(threshold, 2)} — {pct(current['prioritized_share'])} размеченных карточек.")
    text = (f"**Вывод.** Порог {num(threshold, 2)}: пропуск {pct(current['fnr'])}, в приоритетной "
            f"очереди {pct(current['prioritized_share'])} размеченных карточек.")
    if round(threshold, 2) != DEFAULT:
        text += (f" Относительно {num(DEFAULT, 2)}: пропущенных {current['fn'] - default['fn']:+d}, "
                 f"выделенных {current['prioritized'] - default['prioritized']:+d}.")
    return text + " Это ретроспективный расчёт, а не доказательство оптимального порога."


def _finding_cost(m_default, m_best, best, cost_ratio) -> str:
    if not m_default["positives"]:
        return f"**Вывод.** {NO_DATA}."
    t = float(best["threshold"])
    cost_default = cost_ratio * m_default["fn"] + m_default["fp"]
    if round(t, 2) == DEFAULT:
        return f"**Вывод.** При таком соотношении исходный порог {num(DEFAULT, 2)} самый дешёвый."
    text = (f"**Вывод.** Дешевле всего порог {num(t, 2)}: стоимость {num(best['cost'])} против "
            f"{num(cost_default)} при {num(DEFAULT, 2)}; пропущенных {m_best['fn'] - m_default['fn']:+d}, "
            f"ложных в очереди {m_best['fp'] - m_default['fp']:+d}.")
    even = task2.break_even(m_default, m_best)
    if even == even:  # not NaN
        text += f" Эти два порога стоят одинаково, когда пропуск = {num(even, 1)} ложных тревог."
    return text + " Соотношение стоимости — предположение, его должен задать SOC."


def _band_table(data):
    bands = task2.risk_bands(data)
    return pd.DataFrame({
        "Уровень риска модели": [str(int(level)) for level in bands.index],
        "Оценка от": [num(v, 2) for v in bands["low"]],
        "до": [num(v, 2) for v in bands["high"]],
        "Карточек": [num(v) for v in bands["n"]],
        "Реальных инцидентов": [num(v) for v in bands["incidents"]],
        "Доля всех инцидентов": [pct(v) for v in bands["share_of_incidents"]],
    })


def build_view(frame, start=None, end=None, severities=(), categories=(),
               threshold=DEFAULT, cost_ratio=task2.DEFAULT_COST_RATIO) -> dict:
    data = select(frame, start, end, severity=list(severities), category=list(categories))
    threshold = round(float(threshold), 2)
    m = task2.metrics(data, threshold)
    m_default = task2.metrics(data, DEFAULT)
    curve = task2.gains(data)
    by_category = task2.category_errors(data, threshold)
    small = by_category[~by_category["enough"]].reset_index()
    small = small.rename(columns={"category": "Категория", "positives": "Инцидентов",
                                  "fn": "Пропущено", "fnr": "FNR"})
    small["FNR"] = small["FNR"].map(pct)
    costs = task2.cost_curve(data, cost_ratio)
    best = task2.cheapest(costs) if m["positives"] else None
    m_best = task2.metrics(data, float(best["threshold"])) if best is not None else m_default
    return {
        "t2_cost_label": num(cost_ratio),
        "t2_fig_cost": (charts.error_cost(costs, best, threshold, DEFAULT, cost_ratio)
                        if best is not None else charts.empty("Стоимость ошибок")),
        "t2_say_cost": _finding_cost(m_default, m_best, best, cost_ratio),
        "t2_bands": _band_table(data),
        "t2_fnr": pct(m["fnr"]),
        "t2_fn": f"{num(m['fn'])} из {num(m['positives'])}",
        "t2_recall": pct(m["recall"]),
        "t2_precision": pct(m["precision"]),
        "t2_queue": pct(m["prioritized_share"]),
        "t2_agreement": pct(m["agreement"]),
        "t2_threshold_label": num(threshold, 2),
        "t2_scope": (
            f"Оценено {num(m['n'])} размеченных карточек ({num(m['positives'])} реальных инцидентов); "
            f"всего оценок в выборке {num(len(data))}, исключено без метки 0/1 "
            f"{num(len(data) - m['n'])}. Порог применяется к оценке инцидента, а не к вероятности "
            "ложной тревоги; это не откалиброванная вероятность (см. отчёт). 95 % интервал доли "
            f"пропусков: {pct(m['fnr_low'])} – {pct(m['fnr_high'])}. FPR (доля ложных тревог, выделенных "
            f"моделью): {pct(m['fpr'])}."
        ),
        "t2_fig_confusion": charts.confusion(m, threshold),
        "t2_fig_gains": charts.gains(curve),
        "t2_fig_categories": charts.category_misses(by_category),
        "t2_fig_threshold": charts.threshold_tradeoff(
            task2.threshold_curve(data, threshold), threshold, DEFAULT),
        "t2_small": small[["Категория", "Инцидентов", "Пропущено", "FNR"]],
        "t2_say_confusion": _finding_confusion(m),
        "t2_say_gains": _finding_gains(curve),
        "t2_say_categories": _finding_categories(by_category, "категориям"),
        "t2_say_threshold": _finding_threshold(m, m_default, threshold),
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

    page = Markdown(
        f"""
## {TITLE}

Можно ли доверять модели **{task2.MODEL_VERSION}** при разборе очереди? Главный риск — пропущенный
реальный инцидент. «Реальный инцидент» — вердикт аналитика «Решён», «ложная тревога» — False Positive.

<|layout|columns=2 auto 1 1 auto|class_name=filters|
<|{{t2_dates}}|date_range|label_start=Оценены с|label_end=по|format=dd.MM.yyyy|min={{t2_min}}|max={{t2_max}}|>

<|Применить период|button|on_action=t2_apply|>

<|{{t2_severity}}|selector|lov={{t2_severity_lov}}|multiple|dropdown|label=Критичность (пусто = все)|on_change=t2_apply|>

<|{{t2_category}}|selector|lov={{t2_category_lov}}|multiple|dropdown|label=Категория (пусто = все)|on_change=t2_apply|>

<|Сбросить|button|on_action=t2_reset|>
|>

Порог оценки инцидента: **<|{{t2_threshold_label}}|text|raw|>** (исходный 0,18)

<|{{t2_threshold}}|slider|min=0|max=1|step=0.01|on_change=t2_apply|change_delay=250|class_name=wide-slider|>

<|layout|columns=1 1 1 1 1 1|class_name=kpis|
{_kpi("Пропущено инцидентов (FNR)", "t2_fnr", "danger")}
{_kpi("Пропущено, штук", "t2_fn", "danger")}
{_kpi("Найдено (recall)", "t2_recall")}
{_kpi("Точность выделенных", "t2_precision")}
{_kpi("Приоритетная очередь", "t2_queue")}
{_kpi("Согласие с SOC", "t2_agreement")}
|>

<|{{t2_scope}}|text|class_name=scope|>

<|part|class_name=panel|
<|chart|figure={{t2_fig_confusion}}|height=430px|>
""" + explain(
            "Четыре исхода: строки — решение аналитика, столбцы — решение модели при выбранном пороге.",
            "Матрица 2×2 делает опасные пропуски видимыми; общая «точность» их скрыла бы, потому что "
            "инцидентов мало.",
            "t2_say_confusion") + """
|>

<|part|class_name=panel|
<|chart|figure={t2_fig_gains}|height=430px|>
""" + explain(
            "Какую часть инцидентов можно найти, разбирая карточки по убыванию оценки модели.",
            "Кривая накопленного охвата прямо отвечает на вопрос о приоритизации и сравнивает модель "
            "со случайным порядком.",
            "t2_say_gains") + """
|>

<|part|class_name=panel|
<|chart|figure={t2_fig_categories}|height=430px|>
""" + explain(
            "Долю пропущенных инцидентов в каждой категории IRP с числом пропусков и инцидентов.",
            "Отсортированные полосы выявляют слабые зоны; усы 95 % интервала (Уилсона) "
            "показывают, насколько можно верить доле при малой выборке.",
            "t2_say_categories") + """
Категории с менее чем 20 инцидентами (выводы по ним ненадёжны):

<|{t2_small}|table|show_all|>
|>

<|part|class_name=panel|
<|chart|figure={t2_fig_threshold}|height=430px|>
""" + explain(
            "Долю пропусков и размер приоритетной очереди при всех порогах для выбранных фильтров.",
            "Две линии на общей шкале 0–100 % показывают компромисс: меньше порог — меньше пропусков, "
            "но больше карточек на разбор. Остальная очередь не «сэкономлена»: её тоже нужно проверять.",
            "t2_say_threshold") + """
**Уровни риска самой модели** (таблица: нужны точные границы). Если порог лежит внутри нижнего уровня,
подпись «низкий риск» не означает, что инцидентов там нет.

<|{t2_bands}|table|show_all|>
|>

<|part|class_name=panel|
Сколько ложных тревог стоит один пропущенный инцидент: **<|{t2_cost_label}|text|raw|>**

<|{t2_cost}|slider|min=1|max=30|step=1|on_change=t2_apply|change_delay=250|class_name=wide-slider|>

<|chart|figure={t2_fig_cost}|height=430px|>
""" + explain(
            "Суммарную стоимость ошибок при каждом пороге: пропуски × выбранный вес + ложные карточки "
            "в очереди.",
            "Одна кривая с минимумом прямо показывает самый дешёвый порог и насколько от него отличается "
            "текущий.",
            "t2_say_cost") + """
|>
"""
    )
