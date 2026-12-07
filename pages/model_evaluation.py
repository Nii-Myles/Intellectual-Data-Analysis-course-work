"""Page 2: trust in the model predictions."""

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
    return (f"**Вывод.** Первые 25 % очереди содержат {pct(found)} реальных инцидентов против "
            "25 % при случайном порядке. Кривая не зависит от порога: она использует только порядок "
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
    if not current["positives"]:
        return f"**Вывод.** {NO_DATA}."
    text = (f"**Вывод.** Порог {num(threshold, 2)}: пропуск {pct(current['fnr'])}, в приоритетной "
            f"очереди {pct(current['prioritized_share'])} карточек.")
    if round(threshold, 2) != DEFAULT:
        text += (f" Относительно {num(DEFAULT, 2)}: пропущенных {current['fn'] - default['fn']:+d}, "
                 f"выделенных {current['prioritized'] - default['prioritized']:+d}.")
    return text + " Это ретроспективный расчёт, а не доказательство оптимального порога."


def build_view(frame, start=None, end=None, severities=(), categories=(),
               threshold=DEFAULT) -> dict:
    data = select(frame, start, end, severity=list(severities), category=list(categories))
    threshold = round(float(threshold), 2)
    m = task2.metrics(data, threshold)
    m_default = task2.metrics(data, DEFAULT)
    curve = task2.gains(data)
    by_category = task2.category_errors(data, threshold)
    small = by_category[~by_category["enough"]].reset_index()
    small.columns = ["Категория", "Инцидентов", "Пропущено", "FNR", "enough"]
    small["FNR"] = small["FNR"].map(pct)
    return {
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
            "ложной тревоги; калибровка оценки не проверялась. FPR (доля ложных тревог, выделенных "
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
    view = build_view(_FRAME, start, end, state.t2_severity, state.t2_category, state.t2_threshold)
    for name, value in view.items():
        setattr(state, name, value)


def t2_reset(state, *args):
    state.t2_dates = date_bounds(_FRAME["date"])
    state.t2_severity = []
    state.t2_category = []
    state.t2_threshold = DEFAULT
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

<|{{t2_threshold}}|slider|min=0|max=1|step=0.01|on_change=t2_apply|change_delay=250|>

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
            "Отсортированные полосы выявляют систематически слабые зоны и показывают размер выборки.",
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
|>
"""
    )
