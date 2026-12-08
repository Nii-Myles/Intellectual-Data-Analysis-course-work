"""Page 1: SOC cards."""

from taipy.gui import Markdown

from pages import date_bounds, error_page, explain, is_complete_range, parse_range
from src import charts, task1
from src.common import NO_DATA, num, ordered_severities, pct, select
from src.data_loader import DataFileError

TITLE = "Карточки SOC"


def _finding_weekly(table) -> str:
    full = table[~table["partial"] & (table["total"] > 0)]
    if not table["total"].sum():
        return f"**Вывод.** {NO_DATA}."
    peak = table["total"].idxmax()
    typical = f", медиана полной недели {num(full['total'].median())}" if len(full) else ""
    unknown = table[task1.UNKNOWN].sum() / table["total"].sum()
    return (f"**Вывод.** Пик — неделя с {peak:%d.%m.%Y}: {num(table.loc[peak, 'total'])} карточек"
            f"{typical}. Без вердикта {pct(unknown)} карточек выборки.")


def _finding_hourly(table, sizes) -> str:
    median = table["weekday_median"]
    if not sizes["weekday"] or not median.max():
        return f"**Вывод.** {NO_DATA}: в типичный будний день карточек по часам нет."
    peak, quiet = int(median.idxmax()), int(median.idxmin())
    text = (f"**Вывод.** В типичный будний день пик в {peak:02d}:00 — {num(median.max(), 1)} "
            f"карточек в час, минимум в {quiet:02d}:00 — {num(median.min(), 1)}. В загруженный день "
            f"в час пика приходит {num(table.loc[peak, 'weekday_p90'], 1)}.")
    if sizes["weekend"]:
        text += (f" Максимум выходного дня — {num(table['weekend_median'].max(), 1)} в час.")
    return text + " Смены стоит сверять с этим профилем."


def _finding_rules(table, false_alarms: int) -> str:
    if table.empty:
        return f"**Вывод.** {NO_DATA}: ложных тревог в выборке нет."
    first = table.iloc[0]
    covered = table[task1.FALSE_ALARM].sum() / false_alarms
    return (f"**Вывод.** Первое правило — {table.index[0]}: {num(first[task1.FALSE_ALARM])} ложных "
            f"тревог ({pct(first['false_alarm_share'])} его карточек). Топ-{len(table)} дают "
            f"{pct(covered)} всех ложных тревог. Это очередь на настройку, а не на отключение: "
            f"у того же правила {num(first[task1.REAL])} реальных инцидентов.")


def _finding_response(stats, sla) -> str:
    if stats.empty:
        return f"**Вывод.** {NO_DATA}."
    medians = ", ".join(f"{s.lower()} — {num(v, 1)} мин" for s, v in stats["median"].items())
    text = f"**Вывод.** Медианы: {medians}."
    if "Критическая" in stats.index and "Высокая" in stats.index:
        critical, high = stats.loc["Критическая", "median"], stats.loc["Высокая", "median"]
        if critical > high:
            text += " Критические берут в работу **медленнее** высоких."
        elif critical < high:
            text += " Критические берут в работу быстрее высоких."
        else:
            text += " Медианы критических и высоких карточек равны."
    if "Критическая" in sla.index:
        row = sla.loc["Критическая"]
        text += (f" SLA критических нарушен в {pct(row['share'])} случаев "
                 f"({num(row['breaches'])} из {num(row['eligible'])}; медианный норматив "
                 f"{num(row['sla_median_min'])} мин).")
    # Same rule as the chart: a log axis needs positive lower whiskers.
    if (stats["p10"] > 0).all():
        text += " Шкала графика логарифмическая: значения различаются в сотни раз."
    else:
        text += " Шкала графика обычная: в выборке есть нулевые значения."
    return text


def _finding_heatmap(breaches, eligible, rate) -> str:
    reliable = rate.where(eligible >= task1.SMALL_CELL).stack()
    if reliable.empty:
        return f"**Вывод.** Недостаточно данных: нет ячеек с n ≥ {task1.SMALL_CELL}."
    day, slot = reliable.idxmax()
    return (f"**Вывод.** Худшее окно (n ≥ {task1.SMALL_CELL}): {task1.WEEKDAYS[day]} "
            f"{task1.HOUR_BINS[slot]} ч — {pct(reliable.max())} "
            f"({num(breaches.loc[day, slot])} из {num(eligible.loc[day, slot])}). "
            "График показывает, когда нарушают, но не почему: причину (смены, всплески, "
            "автоназначение) нужно проверять отдельно.")


def build_view(frame, start=None, end=None, severities=(), verdicts=()) -> dict:
    """All KPI strings, figures and captions for one filter selection."""
    data = select(frame, start, end, severity=list(severities), verdict_group=list(verdicts))
    k = task1.kpis(data)
    weeks = task1.weekly(data, start, end)
    rules = task1.top_rules(data)
    stats = task1.response_stats(data)
    heat = task1.sla_heatmap(data)
    by_hour, day_counts = task1.hourly(data, select(frame, start, end)["date"])
    return {
        "t1_fig_hourly": charts.hourly_load(by_hour, day_counts),
        "t1_say_hourly": _finding_hourly(by_hour, day_counts),
        "t1_total": num(k["total"]),
        "t1_real": num(k["real"]),
        "t1_real_share": pct(k["real_share"]),
        "t1_fp_share": pct(k["false_alarm_share"]),
        "t1_median": f"{num(k['median_response_min'], 1)} мин" if k["valid_response"] else NO_DATA,
        "t1_sla": pct(k["sla_breach_share"]),
        "t1_scope": (
            f"Доли инцидентов и ложных тревог — от всех {num(k['total'])} карточек выборки "
            f"(без вердикта {num(k['unknown'])}, другое {num(k['other'])}). Время до взятия — по "
            f"{num(k['valid_response'])} корректным интервалам; не взято в работу "
            f"{num(k['unassigned'])}, отрицательный интервал {num(k['negative_interval'])}, некорректная дата создания "
            f"{num(k['bad_created'])} (исключены). "
            f"SLA: {num(k['sla_breaches'])} нарушений из {num(k['sla_eligible'])} карточек, "
            "где есть корректный интервал и норматив > 0."
        ),
        "t1_fig_weekly": charts.weekly_load(weeks),
        "t1_fig_rules": charts.noisy_rules(rules),
        "t1_fig_response": charts.response_boxes(stats),
        "t1_fig_heat": charts.sla_heatmap(*heat),
        "t1_say_weekly": _finding_weekly(weeks),
        "t1_say_rules": _finding_rules(rules, k["false_alarm"]),
        "t1_say_response": _finding_response(stats, task1.sla_by_severity(data)),
        "t1_say_heat": _finding_heatmap(*heat),
    }


def t1_apply(state, *args):
    if not is_complete_range(state.t1_dates):
        return
    start, end = parse_range(state.t1_dates)
    view = build_view(_FRAME, start, end, state.t1_severity, state.t1_verdict)
    for name, value in view.items():
        setattr(state, name, value)


def t1_reset(state, *args):
    state.t1_dates = date_bounds(_FRAME["date"])
    state.t1_severity = []
    state.t1_verdict = []
    t1_apply(state)


def _kpi(label: str, variable: str) -> str:
    return f"<|part|class_name=kpi|\n{label}\n\n<|{{{variable}}}|text|class_name=kpi-value|>\n|>\n"


try:
    _FRAME = task1.load()
except DataFileError as error:
    page = Markdown(error_page(TITLE, str(error)))
else:
    t1_dates = date_bounds(_FRAME["date"])
    t1_min, t1_max = date_bounds(_FRAME["date"])
    t1_severity: list = []
    t1_verdict: list = []
    t1_severity_lov = ordered_severities(_FRAME["severity"])
    t1_verdict_lov = task1.VERDICT_GROUPS
    globals().update(build_view(_FRAME))

    page = Markdown(
        f"""
## {TITLE}

Для руководителя SOC: нагрузка, источники шума, скорость реакции и соблюдение SLA. Время — МСК.

<|layout|columns=2 auto 1 1 auto|class_name=filters|
<|{{t1_dates}}|date_range|label_start=С даты|label_end=По дату|format=dd.MM.yyyy|min={{t1_min}}|max={{t1_max}}|>

<|Применить период|button|on_action=t1_apply|>

<|{{t1_severity}}|selector|lov={{t1_severity_lov}}|multiple|dropdown|label=Критичность (пусто = все)|on_change=t1_apply|>

<|{{t1_verdict}}|selector|lov={{t1_verdict_lov}}|multiple|dropdown|label=Вердикт (пусто = все)|on_change=t1_apply|>

<|Сбросить|button|on_action=t1_reset|>
|>

<|layout|columns=1 1 1 1 1 1|class_name=kpis|
{_kpi("Всего карточек", "t1_total")}
{_kpi("Реальных инцидентов", "t1_real")}
{_kpi("Доля инцидентов", "t1_real_share")}
{_kpi("Доля ложных тревог", "t1_fp_share")}
{_kpi("Медиана до взятия", "t1_median")}
{_kpi("Нарушения SLA взятия", "t1_sla")}
|>

<|{{t1_scope}}|text|class_name=scope|>

<|part|class_name=panel|
<|chart|figure={{t1_fig_weekly}}|height=430px|>
""" + explain(
            "Число карточек по неделям (с понедельника) с разбивкой по вердикту.",
            "Столбцы с накоплением показывают сразу и общий объём, и его состав во времени.",
            "t1_say_weekly") + """
|>

<|part|class_name=panel|
<|chart|figure={t1_fig_hourly}|height=430px|>
""" + explain(
            "Сколько карточек приходит в каждый час: в типичный будний и выходной день и в загруженный "
            "будний. Считаются дни периода, когда поступала хотя бы одна карточка.",
            "Линии по часам показывают суточный ритм и позволяют сравнить будни с выходными; медиана "
            "не искажается редкими всплесками, а пунктир показывает, к чему готовиться.",
            "t1_say_hourly") + """
|>

<|part|class_name=panel|
<|chart|figure={t1_fig_rules}|height=490px|>
""" + explain(
            "Десять правил с наибольшим числом ложных тревог и все прочие вердикты по ним.",
            "Горизонтальные полосы оставляют длинные названия читаемыми; ложные тревоги идут от нуля "
            "и легко сравниваются.",
            "t1_say_rules") + """
|>

<|part|class_name=panel|
<|chart|figure={t1_fig_response}|height=430px|>
""" + explain(
            "Время от создания до взятия в работу (не время решения): медиана, 25–75 %, 10–90 %.",
            "Диаграмма размаха показывает типичное значение и разброс; среднее исказили бы "
            "многодневные выбросы.",
            "t1_say_response") + """
|>

<|part|class_name=panel|
<|chart|figure={t1_fig_heat}|height=430px|>
""" + explain(
            "Долю нарушенных SLA по дню недели и трёхчасовому окну создания карточки.",
            "Тепловая карта находит повторяющиеся окна; доля, а не количество, не путает "
            "высокую нагрузку с высоким процентом нарушений.",
            "t1_say_heat") + """
|>
"""
    )
