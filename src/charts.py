"""Plotly figures. Inputs are already aggregated; values are passed as plain lists."""

from __future__ import annotations

import textwrap

import pandas as pd
import plotly.graph_objects as go

from src import task1, task2, task3
from src.common import NO_DATA, num, pct

RED, BLUE, YELLOW, GRAY = "#ec4647", "#257de0", "#f2a600", "#c2c2c2"
AQUA, VIOLET, INK, MUTED, GRID = "#00b894", "#6a4ce2", "#191919", "#666666", "#e7e7e7"
VERDICT_COLORS = {task1.REAL: RED, task1.FALSE_ALARM: BLUE, task1.OTHER: YELLOW, task1.UNKNOWN: GRAY}
OUTCOME_COLORS = {"TP": BLUE, "TN": AQUA, "FP": YELLOW, "FN": RED}
OUTCOME_NAMES = {
    "TP": "TP: инцидент найден", "TN": "TN: тревоги нет, верно",
    "FP": "FP: ложная тревога", "FN": "FN: инцидент пропущен",
}


def _layout(figure: go.Figure, title: str, height: int = 420, **extra) -> go.Figure:
    settings = dict(
        title=dict(text=title, x=0, xref="paper", font=dict(size=16, color=INK)),
        height=height, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="Segoe UI, system-ui, sans-serif", size=13, color=INK),
        margin=dict(l=10, r=20, t=60, b=40), separators=", ",
        legend=dict(orientation="h", y=-0.18, x=0, traceorder="normal"),
        hoverlabel=dict(bgcolor="#ffffff", font=dict(color=INK)),
    )
    settings.update(extra)
    figure.update_layout(**settings)
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRAY, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRAY, automargin=True)
    return figure


def empty(title: str, height: int = 420) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(text=NO_DATA, x=0.5, y=0.5, xref="paper", yref="paper",
                          showarrow=False, font=dict(size=22, color=MUTED))
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return _layout(figure, title, height)


def _shorten(label: str, width: int = 48) -> str:
    return label if len(label) <= width else label[: width - 1] + "…"


# ------------------------------------------------------------------ task 1

def weekly_load(table: pd.DataFrame) -> go.Figure:
    title = "Как меняется нагрузка SOC? Карточек в неделю (МСК)"
    if table.empty or not table["total"].sum():
        return empty(title)
    weeks = [d.strftime("%Y-%m-%d") for d in table.index]
    labels = [
        f"Неделя с {d:%d.%m.%Y}" + (" (неполная)" if partial else "")
        for d, partial in zip(table.index, table["partial"])
    ]
    figure = go.Figure()
    for group in task1.VERDICT_GROUPS:
        figure.add_bar(
            x=weeks, y=table[group].tolist(), name=group,
            marker=dict(color=VERDICT_COLORS[group]),
            customdata=[[l, int(t)] for l, t in zip(labels, table["total"])],
            hovertemplate="%{customdata[0]}<br>" + group
            + ": %{y}<br>Всего за неделю: %{customdata[1]}<extra></extra>",
        )
    for week, partial, total in zip(weeks, table["partial"], table["total"]):
        if partial and total:
            figure.add_annotation(x=week, y=int(total), text="неполная", showarrow=True,
                                  ax=0, ay=-22, font=dict(size=11, color=MUTED))
    figure.update_yaxes(title="Карточек", rangemode="tozero")
    return _layout(figure, title, barmode="stack", bargap=0.15)


def hourly_load(table: pd.DataFrame, sizes: dict) -> go.Figure:
    title = "Когда поступают карточки? Карточек в час за один день (МСК)"
    if not table[["weekday_p90", "weekend_p90"]].fillna(0).to_numpy().sum():
        return empty(title)
    hours = [f"{h:02d}" for h in table.index]
    figure = go.Figure()
    for column, name, color, dash in [
        ("weekday_median", f"Будни: типичный день (n={sizes['weekday']})", BLUE, "solid"),
        ("weekday_p90", "Будни: загруженный день (90-й перцентиль)", BLUE, "dot"),
        ("weekend_median", f"Выходные: типичный день (n={sizes['weekend']})", YELLOW, "solid"),
    ]:
        figure.add_scatter(
            x=hours, y=[None if pd.isna(v) else float(v) for v in table[column]], name=name,
            mode="lines+markers", line=dict(color=color, width=2, dash=dash), marker=dict(size=6),
            hovertemplate=name.split(" (")[0] + ": %{y:.1f}<extra></extra>")
    figure.update_xaxes(title="Час создания карточки, МСК")
    figure.update_yaxes(title="Карточек в час", rangemode="tozero")
    return _layout(figure, title, hovermode="x unified")


def noisy_rules(table: pd.DataFrame) -> go.Figure:
    title = "Какие правила создают шум? Топ-10 по числу ложных тревог"
    if table.empty:
        return empty(title, 480)
    names = [_shorten(r) for r in table.index]
    figure = go.Figure()
    # False alarms first, so the ranked value starts at the common zero baseline.
    for group in [task1.FALSE_ALARM, task1.REAL, task1.OTHER, task1.UNKNOWN]:
        figure.add_bar(
            y=names, x=table[group].tolist(), orientation="h", name=group,
            marker=dict(color=VERDICT_COLORS[group], line=dict(color="#ffffff", width=1)),
            customdata=[[rule, int(total), pct(share)] for rule, total, share in
                        zip(table.index, table["total"], table["false_alarm_share"])],
            hovertemplate="%{customdata[0]}<br>" + group + ": %{x}<br>Всего по правилу: "
            "%{customdata[1]}<br>Доля ложных тревог: %{customdata[2]}<extra></extra>",
        )
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(title="Карточек")
    return _layout(figure, title, 480, barmode="stack")


def response_boxes(stats: pd.DataFrame) -> go.Figure:
    title = "Быстрее ли берут в работу критические карточки? Минуты до взятия"
    if stats.empty:
        return empty(title)
    labels = [f"{severity} (n={num(n)})" for severity, n in zip(stats.index, stats["n"])]
    figure = go.Figure(go.Box(
        y=labels, orientation="h", name="25–75 %, усы 10–90 %",
        q1=stats["q1"].tolist(), median=stats["median"].tolist(), q3=stats["q3"].tolist(),
        lowerfence=stats["p10"].tolist(), upperfence=stats["p90"].tolist(),
        line=dict(color=BLUE), fillcolor="#cce3fd", hoverinfo="skip",
    ))
    figure.add_scatter(
        y=labels, x=stats["median"].tolist(), mode="markers+text", name="Медиана",
        marker=dict(symbol="line-ns", size=24, line=dict(width=3, color=INK)),
        text=[num(v, 1) for v in stats["median"]], textposition="top center",
        customdata=[[num(a, 1), num(b, 1), num(c, 1), num(d, 1)] for a, b, c, d in
                    zip(stats["q1"], stats["median"], stats["q3"], stats["p90"])],
        hovertemplate="%{y}<br>25 %: %{customdata[0]} мин<br>Медиана: %{customdata[1]} мин<br>"
        "75 %: %{customdata[2]} мин<br>90 %: %{customdata[3]} мин<extra></extra>",
    )
    figure.add_scatter(
        y=labels, x=stats["p90"].tolist(), mode="markers", name="90-й перцентиль",
        marker=dict(symbol="diamond", size=10, color=INK),
        hovertemplate="%{y}<br>90 %: %{x:.1f} мин<extra></extra>",
    )
    log = bool((stats["p10"] > 0).all())
    figure.update_xaxes(title="Минуты" + (" (логарифмическая шкала)" if log else ""),
                        type="log" if log else "linear")
    if log:
        figure.update_xaxes(tickvals=[0.5, 1, 2, 5, 10, 30, 60, 120, 360],
                            ticktext=["0,5", "1", "2", "5", "10", "30", "60", "120", "360"])
    figure.update_yaxes(autorange="reversed")
    return _layout(figure, title)


def sla_heatmap(breaches: pd.DataFrame, eligible: pd.DataFrame, rate: pd.DataFrame) -> go.Figure:
    title = "Когда чаще нарушается SLA взятия в работу? Доля нарушений (МСК)"
    if not eligible.to_numpy().sum():
        return empty(title)
    z, text, custom = [], [], []
    for day in range(7):
        z.append([None if pd.isna(v) else round(float(v) * 100, 1) for v in rate.loc[day]])
        text.append([
            "" if n == 0 else f"{rate.loc[day, h] * 100:.0f}" + ("*" if n < task1.SMALL_CELL else "")
            for h, n in eligible.loc[day].items()
        ])
        custom.append([
            [int(breaches.loc[day, h]), int(eligible.loc[day, h]),
             "мало данных (n < 20)" if 0 < eligible.loc[day, h] < task1.SMALL_CELL else ""]
            for h in range(8)
        ])
    figure = go.Figure(go.Heatmap(
        z=z, x=task1.HOUR_BINS, y=task1.WEEKDAYS, text=text, texttemplate="%{text}",
        customdata=custom, xgap=2, ygap=2, zmin=0, zmax=100,  # same colour = same rate under any filter
        colorscale=[[0, "#eef5fe"], [0.5, "#6aabf1"], [1, "#0e3d7e"]],
        colorbar=dict(title="%"),
        hovertemplate="%{y}, %{x} ч<br>Нарушений: %{customdata[0]} из %{customdata[1]}"
        "<br>Доля: %{z} %<br>%{customdata[2]}<extra></extra>",
    ))
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(title="Час создания карточки, МСК (в ячейке: %, * при n < 20)")
    return _layout(figure, title)


# ------------------------------------------------------------------ task 2

def confusion(metrics: dict, threshold: float) -> go.Figure:
    title = f"Где модель расходится с аналитиками? Порог {num(threshold, 2)}"
    if not metrics["n"]:
        return empty(title)
    rows = [
        ("Был инцидент", [("fn", "Пропущен (FN)"), ("tp", "Найден (TP)")], metrics["positives"]),
        ("Ложная тревога", [("tn", "Не выделена (TN)"), ("fp", "Выделена зря (FP)")],
         metrics["fp"] + metrics["tn"]),
    ]
    columns = ["Модель: не инцидент", "Модель: инцидент"]
    figure = go.Figure()
    fills = {"fn": "#f9c9c9", "tp": "#cce3fd", "tn": "#cce3fd", "fp": "#fde8b8"}
    for row, (label, cells, total) in enumerate(rows):
        for column, (key, name) in enumerate(cells):
            share = metrics[key] / total if total else float("nan")
            figure.add_shape(
                type="rect", x0=column - 0.49, x1=column + 0.49, y0=row - 0.48, y1=row + 0.48,
                fillcolor=fills[key], line=dict(color=RED if key == "fn" else "#ffffff",
                                                width=3 if key == "fn" else 1))
            for text, offset, size in [(name, 34, 15), (f"<b>{num(metrics[key])}</b>", 0, 26),
                                       (f"{pct(share)} строки", -34, 14)]:
                figure.add_annotation(x=column, y=row, yshift=offset, text=text,
                                      showarrow=False, font=dict(size=size))
    figure.update_xaxes(range=[-0.5, 1.5], tickvals=[0, 1], ticktext=columns, side="top",
                        showgrid=False, zeroline=False)
    figure.update_yaxes(range=[1.5, -0.5], tickvals=[0, 1], showgrid=False, zeroline=False,
                        ticktext=[f"{r[0]}<br>(n={num(r[2])})" for r in rows])
    return _layout(figure, title, margin=dict(l=10, r=20, t=90, b=20))


def gains(curve: pd.DataFrame) -> go.Figure:
    title = "Помогает ли очередь по оценке модели найти инциденты раньше?"
    if curve.empty:
        return empty(title)
    figure = go.Figure()
    figure.add_scatter(x=[0, 100], y=[0, 100], mode="lines", name="Случайный порядок",
                       line=dict(color=MUTED, dash="dash", width=2), hoverinfo="skip")
    figure.add_scatter(
        x=(curve["queue"] * 100).tolist(), y=(curve["found"] * 100).tolist(), mode="lines",
        name="Порядок по оценке модели", line=dict(color=BLUE, width=2),
        hovertemplate="Просмотрено очереди: %{x:.1f} %<br>Найдено инцидентов: %{y:.1f} %<extra></extra>")
    marks = [10, 25, 50]
    found = [task2.gain_at(curve, m / 100) * 100 for m in marks]
    figure.add_scatter(
        x=marks, y=found, mode="markers+text", showlegend=False,
        marker=dict(size=10, color=BLUE, line=dict(color="#ffffff", width=2)),
        text=[f"{m} % → {v:.0f} %" for m, v in zip(marks, found)], textposition="bottom right",
        hovertemplate="%{text}<extra></extra>")
    figure.update_xaxes(title="Просмотренная часть размеченной очереди, %", range=[0, 101])
    figure.update_yaxes(title="Найдено реальных инцидентов, %", range=[0, 103])
    return _layout(figure, title)


def category_misses(table: pd.DataFrame, label: str = "категориям IRP") -> go.Figure:
    title = f"Где модель пропускает инциденты? FNR по {label} (n ≥ 20)"
    shown = table[table["enough"]]
    if shown.empty:
        return empty(title)
    labels = [f"{pct(r)}  ({num(f)} из {num(p)})" for r, f, p in
              zip(shown["fnr"], shown["fn"], shown["positives"])]
    figure = go.Figure(go.Bar(
        y=list(shown.index), x=(shown["fnr"] * 100).tolist(), orientation="h",
        marker=dict(color=RED),
        error_x=dict(type="data", symmetric=False, color=INK, thickness=1.5, width=5,
                     array=((shown["ci_high"] - shown["fnr"]) * 100).tolist(),
                     arrayminus=((shown["fnr"] - shown["ci_low"]) * 100).tolist()),
        customdata=[[label, pct(low), pct(high)] for label, low, high in
                    zip(labels, shown["ci_low"], shown["ci_high"])],
        hovertemplate="%{y}<br>Пропущено: %{customdata[0]}<br>95 % интервал: "
        "%{customdata[1]} – %{customdata[2]}<extra></extra>",
    ))
    # Labels start after the interval whisker so the two never overlap.
    for name, label, high in zip(shown.index, labels, shown["ci_high"]):
        figure.add_annotation(y=name, x=float(high) * 100, text=label, showarrow=False,
                              xanchor="left", xshift=8)
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(title="Доля пропущенных инцидентов, % (усы: 95 % интервал)",
                        range=[0, 140], tickvals=[0, 25, 50, 75, 100])
    return _layout(figure, title, showlegend=False)


def threshold_tradeoff(curve: pd.DataFrame, current: float, default: float) -> go.Figure:
    title = "Что меняет порог: риск пропуска против объёма очереди"
    if curve.empty or curve["prioritized_share"].isna().all():
        return empty(title)
    figure = go.Figure()
    for column, name, color in [("fnr", "Пропущено инцидентов (FNR)", RED),
                                ("prioritized_share", "Доля карточек в приоритетной очереди", BLUE)]:
        if curve[column].isna().all():  # no incidents: the miss rate is undefined
            continue
        figure.add_scatter(
            x=curve["threshold"].tolist(), y=(curve[column] * 100).tolist(), mode="lines",
            name=name, line=dict(color=color, width=2),
            hovertemplate=name + ": %{y:.1f} %<extra></extra>")
    figure.add_vline(x=default, line=dict(color=MUTED, dash="dot", width=2),
                     annotation_text=f"исходный {num(default, 2)}", annotation_position="top left")
    figure.add_vline(x=current, line=dict(color=INK, width=2),
                     annotation_text=f"выбранный {num(current, 2)}",
                     annotation_position="bottom right")
    figure.update_xaxes(title="Порог оценки инцидента", range=[0, 1])
    figure.update_yaxes(title="%", range=[0, 103])
    return _layout(figure, title, hovermode="x unified", showlegend=True)


def error_cost(curve: pd.DataFrame, best: pd.Series, current: float, default: float,
               cost_ratio: float) -> go.Figure:
    title = f"Какой порог дешевле, если пропуск = {num(cost_ratio)} ложных тревог?"
    if curve.empty or curve["fnr"].isna().all():
        return empty(title)
    figure = go.Figure()
    figure.add_scatter(
        x=curve["threshold"].tolist(), y=curve["cost"].tolist(), mode="lines", showlegend=False,
        line=dict(color=BLUE, width=2),
        customdata=[[int(f), int(p)] for f, p in zip(curve["fn"], curve["fp"])],
        hovertemplate="Порог %{x:.2f}<br>Стоимость: %{y:.0f}<br>Пропущено: %{customdata[0]}"
        "<br>Ложных в очереди: %{customdata[1]}<extra></extra>")
    figure.add_scatter(
        x=[float(best["threshold"])], y=[float(best["cost"])], mode="markers+text",
        showlegend=False, marker=dict(size=11, color=BLUE, line=dict(color="#ffffff", width=2)),
        text=[f"дешевле всего: {num(best['threshold'], 2)}"], textposition="bottom right",
        hovertemplate="%{text}<extra></extra>")
    figure.add_vline(x=default, line=dict(color=MUTED, dash="dot", width=2),
                     annotation_text=f"исходный {num(default, 2)}", annotation_position="top left")
    figure.add_vline(x=current, line=dict(color=INK, width=2),
                     annotation_text=f"выбранный {num(current, 2)}",
                     annotation_position="top right")
    figure.update_xaxes(title="Порог оценки инцидента", range=[0, 1])
    figure.update_yaxes(title="Стоимость ошибок, в «ложных тревогах»", rangemode="tozero")
    return _layout(figure, title)


# ------------------------------------------------------------------ task 3

def waterfall(steps: pd.DataFrame, row: pd.Series, values: dict[str, str]) -> go.Figure:
    title = f"Почему модель так решила? Карточка {int(row['EntityId'])}, вклады в лог-шансы"
    base_label, final_label = "Базовое значение модели", "Итог по карточке"
    labels = [_shorten(f, 40) for f in steps["feature"]]
    figure = go.Figure()
    figure.add_bar(
        y=labels, x=steps["value"].tolist(), base=steps["start"].tolist(), orientation="h",
        marker=dict(color=[VIOLET if v > 0 else AQUA for v in steps["value"]]),
        text=[f"{v:+.2f}".replace(".", ",") for v in steps["value"]],
        textposition="outside", cliponaxis=False, showlegend=False,
        customdata=[[f, f"{v:+.4f}", "<br>".join(textwrap.wrap(values.get(f, "—"), 60))]
                    for f, v in zip(steps["feature"], steps["value"])],
        hovertemplate="%{customdata[0]}<br>Вклад: %{customdata[1]}<br>Значение: "
        "%{customdata[2]}<extra></extra>")
    for label, value in [(base_label, row["base"]), (final_label, row["log_odds"])]:
        figure.add_scatter(
            y=[label], x=[float(value)], mode="markers+text", showlegend=False,
            marker=dict(symbol="diamond", size=12, color=INK),
            text=[f"{value:.2f}".replace(".", ",")], textposition="middle right",
            hovertemplate=f"{label}: {value:.6f}<extra></extra>")
    for name, color in [("Повышает оценку инцидента", VIOLET), ("Понижает оценку", AQUA)]:
        figure.add_bar(y=[None], x=[None], name=name, marker=dict(color=color), orientation="h")
    cut = task3.logit(task3.THRESHOLD)
    figure.add_vline(x=cut, line=dict(color=RED, dash="dash", width=2),
                     annotation_text=f"порог {num(task3.THRESHOLD, 4)}", annotation_position="top")
    figure.update_yaxes(categoryorder="array",
                        categoryarray=[final_label, *labels[::-1], base_label])
    low = min(steps["start"].min(), steps["end"].min(), row["base"], cut)
    high = max(steps["start"].max(), steps["end"].max(), cut)
    figure.update_xaxes(title="Лог-шансы инцидента (правее = ближе к инциденту)",
                        range=[low - 0.8, high + 1.2])
    return _layout(figure, title, 520, barmode="overlay",
                   margin=dict(l=10, r=20, t=80, b=40))


def importance(team: pd.Series, everyone: pd.Series | None, top: int = 10) -> go.Figure:
    title = "Какие признаки сильнее всего влияют на решения? Среднее |SHAP|"
    names = list(team.head(top).index)
    labels = [_shorten(n, 40) for n in names]
    figure = go.Figure()
    figure.add_bar(y=labels, x=team[names].tolist(), orientation="h", name="Команда 9 (8 карточек)",
                   marker=dict(color=BLUE),
                   hovertemplate="%{y}<br>Команда 9: %{x:.3f}<extra></extra>")
    if everyone is not None:
        figure.add_bar(y=labels, x=everyone[names].tolist(), orientation="h",
                       name="Вся практика (320 карточек)", marker=dict(color=YELLOW),
                       hovertemplate="%{y}<br>Все 320: %{x:.3f}<extra></extra>")
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(title="Средняя величина вклада, лог-шансы")
    return _layout(figure, title, 460, barmode="group", showlegend=True)


def signed_groups(means: pd.DataFrame, counts: pd.Series, cards: pd.DataFrame,
                  features: list[str]) -> go.Figure:
    title = "Чем отличаются верные и ошибочные решения? Средний SHAP со знаком"
    if not counts.sum():
        return empty(title, 480)
    labels = [_shorten(f, 40) for f in features]
    figure = go.Figure()
    for outcome in task3.OUTCOMES:
        if not counts[outcome]:
            continue
        group = cards[cards["outcome"] == outcome]
        per_card = [
            "<br>".join(f"{int(i)}: {v:+.2f}" for i, v in zip(group["EntityId"], group[f]))
            for f in features
        ]
        figure.add_bar(
            y=labels, x=means.loc[outcome, features].tolist(), orientation="h",
            name=f"{OUTCOME_NAMES[outcome]} (n={int(counts[outcome])})",
            marker=dict(color=OUTCOME_COLORS[outcome]), customdata=per_card,
            hovertemplate=f"%{{y}}<br>{outcome}, среднее: %{{x:+.2f}}<br>%{{customdata}}<extra></extra>")
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(title="← к легитимному | лог-шансы | к инциденту →", zeroline=True,
                        zerolinewidth=2, zerolinecolor=INK)
    return _layout(figure, title, 520, barmode="group", bargroupgap=0.05, showlegend=True)
