"""Page 1: SOC cards."""

from taipy.gui import Markdown

from pages import date_bounds, error_page, is_complete_range, parse_range
from src import charts, task1
from src.common import NO_DATA, num, ordered_severities, pct, select
from src.data_loader import DataFileError

TITLE = "Карточки SOC"
TOP_RULES = 5


def _headline(k: dict, stats, sla) -> str:
    """The one result of the page; it follows the filters."""
    if not k["total"]:
        return f"{NO_DATA}: в выборке нет карточек."
    if {"Критическая", "Высокая"} <= set(stats.index) and "Критическая" in sla.index:
        critical, high = stats.loc["Критическая", "median"], stats.loc["Высокая", "median"]
        word = ("медленнее высоких" if critical > high
                else "быстрее высоких" if critical < high else "так же быстро, как высокие")
        return (f"Критические карточки берут в работу **{word}**: медиана {num(critical, 1)} мин против "
                f"{num(high, 1)}; SLA критических нарушен в **{pct(sla.loc['Критическая', 'share'])}**.")
    if k["sla_eligible"]:
        return (f"SLA взятия в работу нарушен в **{pct(k['sla_breach_share'])}** случаев "
                f"({num(k['sla_breaches'])} из {num(k['sla_eligible'])}).")
    return f"Ложных тревог **{pct(k['false_alarm_share'])}** из {num(k['total'])} карточек."


def _limitation(k: dict) -> str:
    unknown = k["unknown"] / k["total"] if k["total"] else float("nan")
    excluded = k["negative_interval"] + k["bad_created"]
    return (f"Время — до взятия в работу, не до решения. Не взято: {num(k['unassigned'])}, "
            f"исключено некорректных интервалов: {num(excluded)}. Без вердикта: {pct(unknown)}.")


def build_view(frame, start=None, end=None, severities=(), verdicts=()) -> dict:
    """All KPI strings, figures and captions for one filter selection."""
    data = select(frame, start, end, severity=list(severities), verdict_group=list(verdicts))
    k = task1.kpis(data)
    stats = task1.response_stats(data)
    by_hour, day_counts = task1.hourly(data, select(frame, start, end)["date"])
    return {
        "t1_total": num(k["total"]),
        "t1_real": num(k["real"]),
        "t1_real_share": pct(k["real_share"]),
        "t1_fp_share": pct(k["false_alarm_share"]),
        "t1_median": f"{num(k['median_response_min'], 1)} мин" if k["valid_response"] else NO_DATA,
        "t1_sla": pct(k["sla_breach_share"]),
        "t1_headline": _headline(k, stats, task1.sla_by_severity(data)),
        "t1_limit": _limitation(k),
        "t1_fig_weekly": charts.weekly_load(task1.weekly(data, start, end)),
        "t1_fig_hourly": charts.hourly_load(by_hour, day_counts),
        "t1_fig_rules": charts.noisy_rules(task1.top_rules(data, TOP_RULES)),
        "t1_fig_response": charts.response_boxes(stats),
        "t1_fig_heat": charts.sla_heatmap(*task1.sla_heatmap(data)),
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

    chart = lambda name: f"<|chart|figure={{{name}}}|height=calc((100dvh - 220px) / 2)|>"
    page = Markdown(
        f"""
<|layout|columns=490px auto 1fr 1fr auto|class_name=filters|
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

<|{{t1_headline}}|text|mode=md|class_name=headline|>

<|{{t1_limit}}|text|class_name=limit|>

<|layout|columns=1 1 1|class_name=charts|
{chart("t1_fig_weekly")}

{chart("t1_fig_hourly")}

{chart("t1_fig_heat")}
|>

<|layout|columns=1 1|class_name=charts|
{chart("t1_fig_rules")}

{chart("t1_fig_response")}
|>
"""
    )
