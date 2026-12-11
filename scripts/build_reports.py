"""Regenerate reports/*.md from the local data.

Usage: python -m scripts.build_reports
Numbers come from src/task*.py (the same functions as the dashboard). The written
interpretation refers to the default filters and thresholds.
"""

from __future__ import annotations

import hashlib
import sys

import pandas as pd
import pyarrow.parquet as pq

from src import cases, task1, task2, task3
from src.common import num, pct, signed
from src.data_loader import FILES, PROJECT_ROOT, DataFileError, locate

REPORTS = PROJECT_ROOT / "reports"
NOTE = ("> Файл создан командой `python -m scripts.build_reports`; цифры относятся ко всей выборке "
        "и порогам по умолчанию, а не к выбранным в дашборде фильтрам.\n")


def table(rows: list[list], header: list[str]) -> str:
    cell = lambda v: str(v).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(name: str, text: str) -> None:
    (REPORTS / name).write_text(text.strip() + "\n", encoding="utf-8")
    print("written", name)


def calibration_svg(bins: pd.DataFrame) -> str:
    """Reliability plot written by hand: no image-export dependency is needed."""
    left, top, size = 70, 20, 360
    x = lambda v: left + v * size
    y = lambda v: top + (1 - v) * size
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="460" height="440" '
             'font-family="Segoe UI, sans-serif" font-size="12" fill="#191919">',
             '<rect width="460" height="440" fill="#ffffff"/>']
    for tick in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<path d="M{x(0)} {y(tick)}H{x(1)}M{x(tick)} {y(0)}V{y(1)}" stroke="#e7e7e7"/>')
        parts.append(f'<text x="{left - 8}" y="{y(tick) + 4}" text-anchor="end">{tick:.0%}</text>')
        parts.append(f'<text x="{x(tick)}" y="{y(0) + 18}" text-anchor="middle">{tick:.0%}</text>')
    parts.append(f'<path d="M{x(0)} {y(0)}L{x(1)} {y(1)}" stroke="#666666" stroke-dasharray="6 4"/>')
    points = [(x(r["mean_score"]), y(r["share"])) for _, r in bins.iterrows()]
    path = " L".join(f"{a:.1f} {b:.1f}" for a, b in points)
    parts.append(f'<path d="M{path}" fill="none" stroke="#257de0" stroke-width="2"/>')
    parts += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="#257de0"/>' for a, b in points]
    parts.append(f'<text x="{x(0.5)}" y="{y(0) + 40}" text-anchor="middle">Средняя оценка модели</text>')
    parts.append(f'<text transform="translate(18 {y(0.5)}) rotate(-90)" text-anchor="middle">'
                 'Фактическая доля инцидентов</text>')
    parts.append(f'<text x="{x(0.40)}" y="{y(0.08)}" fill="#666666">пунктир — идеальное совпадение</text>')
    return "".join(parts) + "</svg>\n"


# ------------------------------------------------------------------ data quality

def inventory() -> str:
    rows = []
    for spec in FILES:
        try:
            path = locate(spec.key)
        except DataFileError as error:
            rows.append([spec.filename, "нет", "—", "—", str(error)])
            continue
        shape = "—"
        if path.suffix == ".parquet":
            meta = pq.ParquetFile(path).metadata
            shape = f"{num(meta.num_rows)} × {meta.num_columns}"
        elif path.suffix == ".csv":
            frame = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
            shape = f"{num(len(frame))} × {frame.shape[1]}"
        rows.append([spec.filename, "обязательный" if spec.required else "дополнительный",
                     f"{num(path.stat().st_size / 1e6, 2)} МБ", shape, sha256(path)[:16] + "…"])
    return table(rows, ["Файл", "Роль", "Размер", "Строк × колонок", "SHA-256 (начало)"])


def column_profile(path, columns) -> str:
    schema = pq.ParquetFile(path).schema_arrow
    frame = pd.read_parquet(path, columns=list(columns))
    rows = [[c, str(schema.field(c).type), num(frame[c].isna().sum()), num(frame[c].nunique())]
            for c in columns]
    return table(rows, ["Колонка", "Тип", "Пропусков", "Уникальных"])


def data_quality() -> None:
    cards = task1.load()
    k = task1.kpis(cards)
    agree = task1.source_flag_agreement(cards)
    negative = cards[cards["interval_status"] == "negative"]
    delay = -(negative["assigned"] - negative["created"]).dt.total_seconds()
    by_source = cards.groupby("source")["interval_status"].apply(lambda s: (s == "negative").mean())
    verdicts = cards.groupby([cards["verdict"].fillna("(пусто)"), "verdict_group"]).size()
    scores = task2.load()
    params = pd.read_parquet(locate("predictions"), columns=["model_params"])["model_params"]
    truncated = int((~params.str.endswith("}")).sum())
    data, features = task3.load()
    audit = task3.audit(data)
    past, labels = task3.history()
    labels_t2 = scores["label"].map(lambda v: "пусто" if pd.isna(v) else str(int(v))).value_counts()

    write("data_quality.md", f"""
# Качество данных

{NOTE}
## 1. Использованные файлы

Файлы лежат в `data/` (подпапки `task1`, `task2`, `task3`) и только читаются. Рабочая выборка на 1000
карточек в результатах не используется. `calendar.parquet` не понадобился.

{inventory()}

## 2. Задание 1 — карточки SOC

{column_profile(locate("incidents"), task1.COLUMNS)}

- Строк {num(k['total'])}, `EntityId` уникален: {'да' if cards['card_id'].is_unique else 'нет'}. Совпадает с ожидаемыми 240 295.
- `Создан` и `Дата взятия в работу` хранятся с часовым поясом UTC; календарные признаки переведены в `Europe/Moscow`. Диапазон дат создания (МСК): {cards['date'].min():%d.%m.%Y} — {cards['date'].max():%d.%m.%Y}. Некорректных дат создания: {num(cards['created'].isna().sum())}.

### Отображение вердиктов

{table([[v, g, num(n)] for (v, g), n in verdicts.items()], ["Исходное значение", "Группа", "Карточек"])}

### Интервалы до взятия в работу

{table([["Корректные (≥ 0)", num(k['valid_response'])], ["Отрицательные — исключены", num(k['negative_interval'])],
        ["Не взяты в работу — вне показателя", num(k['unassigned'])],
        ["Некорректная дата создания — исключены", num(k['bad_created'])], ["Всего", num(k['total'])]],
       ["Состояние", "Карточек"])}

**Отрицательные интервалы.** Дата взятия раньше даты создания: медиана расхождения {num(delay.median())} с,
90-й перцентиль {num(delay.quantile(0.9))} с. Доля по источникам: {", ".join(f"{s} — {pct(v)}" for s, v in by_source.items() if v > 0.01)}.
Это похоже на порядок записи событий или расхождение часов (гипотеза). Они не обнуляются и не входят в расчёт.

**Единица SLA.** `SLA по взятию в работу Атаки` — миллисекунды: наше правило «интервал × 1000 > SLA»
совпадает с флагом источника `SLA просрочен (взятие в работу)` в {pct(agree['share'])} случаев
({num(agree['agree'])} из {num(agree['compared'])}). SLA пригоден для {num(k['sla_eligible'])} карточек.

## 3. Задание 2 — предсказания модели

{column_profile(locate("predictions"), ["incident_id", "timestamp", "y", "y_pred", "true_incident_proba", "Критичность", "Пиктограмма IRP", "version"])}

- Одна модель: `{task2.MODEL_VERSION}`. Повторных оценок одной карточки нет, поэтому единица анализа — карточка.
- Оценка в диапазоне [{num(scores['score'].min(), 5)}; {num(scores['score'].max(), 5)}], вне [0, 1]: {num((~scores['score_valid']).sum())}.
- Значения `y`: {", ".join(f"{v}: {num(n)}" for v, n in labels_t2.items())}. В оценку качества входят только 0 и 1: **{num(scores['evaluable'].sum())}** из {num(len(scores))}.
- Расхождений между `y_pred` и правилом `score ≥ 0,18`: **{task2.stored_mismatches(scores)}**.
- В {truncated} строках поле `model_params` содержит обрезанный JSON (без закрывающей скобки); порог в нём тот же (0,82), на расчёты не влияет.
- Период оценок (МСК): {scores['date'].min():%d.%m.%Y} — {scores['date'].max():%d.%m.%Y}; он **не пересекается по времени** с основной частью набора задания 1, объединение не выполнялось.

## 4. Задание 3 — SHAP

- `cards_practice.csv` и `shap_cards.csv` (разделитель `;`, UTF-8): {audit['cards']} карточек, {audit['teams']} команд, {len(features)} признаков; соединение по `EntityId` один к одному без потерь; метки, оценки и исходы совпадают.
- Пропусков и нечисловых вкладов нет. `base` постоянен: {audit['base_values']}.
- Восстановление `σ(base + Σ SHAP) = proba`: максимум расхождения {audit['max_residual']:.3e} (команда 9: {audit['team_max_residual']:.3e}), допуск 6e-07, карточек вне допуска: {len(audit['failing_ids'])}.
- `raw_score` в файле отсутствует — независимая проверка аддитивности в лог-шансах невозможна.
- Несовпадений `outcome` с порогом 0,0193: {audit['outcome_mismatches']}. Колонка `flag` — предсказанный класс (`инцидент` / `FP`), а не истина.
- Команда 9: {audit['team_outcomes']}; совпадает с контрольным списком из спецификации.
- Значения признаков взяты из `cards_raw.parquet` (все 8 карточек есть и в `iavd_ml_dataset.parquet`). Сконструированные признаки восстановлены преобразованиями из учебного кода `course_ml/data.py` и `freq_maps.json` (значения до кодирования; для `freq_*` совпадение со входом модели не подтверждено).
- Окно сравнения (июнь–август 2025, вердикты «Решён» и False Positive): {num(len(past))} карточек, инцидентов {num(labels.sum())} ({pct(labels.mean())}) — согласуется с описанием обучающей выборки в паспорте модели.

## 5. Приложенный Excel

`3.7_Пр_cards_practice.xlsx` содержит те же 320 пар «EntityId — команда», что и `cards_practice.csv` (проверено только это соответствие); расчёты используют CSV.
""")


# ------------------------------------------------------------------ task 1

def task1_numbers() -> dict:
    cards = task1.load()
    k = task1.kpis(cards)
    weeks = task1.weekly(cards)
    full = weeks[~weeks["partial"] & (weeks["total"] > 0)]
    months = cards.groupby(cards["date"].dt.strftime("%Y-%m")).size()
    early = cards["date"] < pd.Timestamp("2024-09-01")
    rules = task1.top_rules(cards)
    stats = task1.response_stats(cards)
    sla = task1.sla_by_severity(cards)
    breaches, eligible, rate = task1.sla_heatmap(cards)
    cells = rate.where(eligible >= task1.SMALL_CELL).stack().sort_values(ascending=False)
    e = cards[cards["sla_eligible"]]
    weekend = e["weekday"] >= 5
    negative_with_sla = ((cards["interval_status"] == "negative") & (cards["sla_ms"] > 0)).sum()
    by_hour, day_counts = task1.hourly(cards, cards["date"])
    return {
        "by_hour": by_hour, "day_counts": day_counts,
        "k": k, "weeks": weeks, "full": full, "months": months, "rules": rules, "stats": stats,
        "sla": sla, "breaches": breaches, "eligible": eligible, "cells": cells,
        "peak": weeks["total"].idxmax(),
        "unknown_early": (cards[early]["verdict_group"] == task1.UNKNOWN).mean(),
        "unknown_late": (cards[~early]["verdict_group"] == task1.UNKNOWN).mean(),
        "weekday_rate": e[~weekend]["sla_breach"].mean(), "weekend_rate": e[weekend]["sla_breach"].mean(),
        "if_negative_on_time": k["sla_breaches"] / (k["sla_eligible"] + negative_with_sla),
        "top_share": rules[task1.FALSE_ALARM].sum() / k["false_alarm"],
    }


def task1_report(n: dict) -> None:
    k, rules, stats, sla = n["k"], n["rules"], n["stats"], n["sla"]
    cells = [[task1.WEEKDAYS[d], task1.HOUR_BINS[h], pct(v), f"{num(n['breaches'].loc[d, h])} из {num(n['eligible'].loc[d, h])}"]
             for (d, h), v in n["cells"].head(5).items()]
    months = n["months"]
    write("task1.md", f"""
# Задание 1. Карточки SOC

{NOTE}
**Цель.** Показать руководителю SOC, как меняется нагрузка, в какие часы приходят карточки, какие правила
шумят, быстрее ли реагируют на критичные карточки и когда нарушается SLA взятия в работу.

![Страница «Карточки SOC»](screenshots/task1_soc_cards.png)

## Методика

- Расчёты — в `src/task1.py` (pandas), графики — Plotly, интерфейс — Taipy; отчёт и дашборд вызывают одни
  и те же функции.
- Вердикты сведены в четыре группы; исходные значения не меняются (см. [качество данных](data_quality.md)).
- Типичное значение — медиана, разброс — перцентили: распределения времени сильно скошены.
- Доли всегда сопровождаются числителем и знаменателем; ячейки с n < 20 помечаются.

**Данные.** `iavd_incidents_raw_target.parquet`, все {num(k['total'])} карточек, время МСК. Вердикты:
реальных инцидентов {num(k['real'])}, ложных тревог {num(k['false_alarm'])}, другое {num(k['other'])}, без вердикта {num(k['unknown'])}.

{table([["Всего карточек", num(k['total'])], ["Реальные инциденты", f"{num(k['real'])} ({pct(k['real_share'])} всех)"],
        ["Ложные тревоги", f"{pct(k['false_alarm_share'])} всех"], ["Медиана до взятия в работу", f"{num(k['median_response_min'], 1)} мин (n = {num(k['valid_response'])})"],
        ["Нарушения SLA взятия", f"{pct(k['sla_breach_share'])} ({num(k['sla_breaches'])} из {num(k['sla_eligible'])})"]],
       ["Показатель", "Значение"])}

## 1. Как меняется нагрузка SOC?

**График:** столбцы по неделям с накоплением по вердиктам — видны и объём, и состав.

**Ответ.**
- Пиковая неделя — с {n['peak']:%d.%m.%Y}: {num(n['weeks'].loc[n['peak'], 'total'])} карточек при медиане полной непустой недели {num(n['full']['total'].median())}.
- Сентябрь 2024: {num(months.get('2024-09', 0))} карточек; сентябрь 2025 неполный (по {task1.load()['date'].max():%d.%m}). Август 2025: {num(months.get('2025-08', 0))}.
- До 01.09.2024 без вердикта {pct(n['unknown_early'])} карточек, после — {pct(n['unknown_late'])}.

**Ограничение.** Апрель 2024 содержит единичную карточку. В первые месяцы много незаполненных вердиктов,
поэтому по низкой доле инцидентов тогда нельзя судить, что атак было мало.

**Что делать.** Сравнивать доли инцидентов только с сентября 2024; планировать смены с запасом на всплески,
в несколько раз превышающие типичную неделю.

## 2. Когда поступают карточки?

**График:** линии по часам суток (МСК) — типичный (медиана) будний и выходной день и загруженный будний
(90-й перцентиль). Дней: {n['day_counts']['weekday']} будних и {n['day_counts']['weekend']} выходных, когда поступала хотя бы одна карточка.

{table([[f"{h:02d}:00", num(r['weekday_median'], 1), num(r['weekday_p90'], 1), num(r['weekend_median'], 1)]
        for h, r in n['by_hour'].iterrows() if h in (3, 7, 8, 10, 13, 15, 18, 22)],
       ["Час (МСК)", "Будни, типичный", "Будни, загруженный", "Выходные, типичный"])}

**Ответ.** Пик буднего дня — {int(n['by_hour']['weekday_median'].idxmax()):02d}:00, {num(n['by_hour']['weekday_median'].max())} карточек в час против
{num(n['by_hour']['weekday_median'].min())} в самый тихий час. В выходные суточного пика почти нет.

**Ограничение.** Праздники не отделены от будней; объём карточек не равен трудоёмкости; уровень потока сильно
менялся по месяцам, и медиана описывает весь период.

**Что делать.** Сверить расписание смен с утренним подъёмом и держать запас на загруженные дни.

## 3. Какие правила создают больше всего шума?

**График:** горизонтальные полосы, 10 правил по **числу ложных тревог**; названия читаются, ложные тревоги
идут от нуля.

{table([[r, num(row[task1.FALSE_ALARM]), num(row['total']), pct(row['false_alarm_share']), num(row[task1.REAL]), num(row[task1.UNKNOWN])]
        for r, row in rules.iterrows()], ["Правило", "Ложных тревог", "Всего", "Доля ложных", "Реальных", "Без вердикта"])}

**Ответ.** Эти 10 правил дают {pct(n['top_share'])} всех ложных тревог.

**Ограничение.** Большой объём ложных тревог не означает, что правило можно отключить: у каждого из них есть
подтверждённые инциденты или неразмеченные карточки.

**Что делать.** Начать настройку с `Nad_Attack_Active_Directory` (ложных {pct(rules.loc['Nad_Attack_Active_Directory', 'false_alarm_share']) if 'Nad_Attack_Active_Directory' in rules.index else '—'}):
добавить исключения для проверенной легитимной активности и после этого сверить число найденных инцидентов.

## 4. Быстрее ли берут в работу критические карточки?

**График:** диаграммы размаха (медиана, 25–75 %, 10–90 %) на логарифмической шкале — значения различаются в
сотни раз, и среднее определялось бы выбросами. Это время **до взятия в работу**, а не до решения.

{table([[s, num(row['n']), num(row['median'], 1), num(row['p90'], 1),
         num(sla.loc[s, 'sla_median_min']) if s in sla.index else '—',
         f"{pct(sla.loc[s, 'share'])} ({num(sla.loc[s, 'breaches'])} из {num(sla.loc[s, 'eligible'])})" if s in sla.index else '—']
        for s, row in stats.iterrows()],
       ["Критичность", "n", "Медиана, мин", "90 %, мин", "Медианный норматив, мин", "Нарушения SLA"])}

**Ответ. Нет.** Критические карточки берут в работу медленнее всех: медиана {num(stats.loc['Критическая', 'median'], 1)} мин
против {num(stats.loc['Высокая', 'median'], 1)} мин у высоких; SLA нарушен в {pct(sla.loc['Критическая', 'share'])} случаев.

**Ограничение.** Причина по этим данным не видна: нормативы для критических самые жёсткие, а порядок
назначения (ручной или автоматический) не анализировался.

**Что делать.** Проверить маршрутизацию и оповещение для критических карточек и выполнимость норматива.

## 5. Когда чаще нарушается SLA взятия в работу?

**График:** тепловая карта «день недели × 3 часа» с **долей** нарушений; пустые ячейки не закрашиваются,
ячейки с n < 20 помечаются.

**Ответ.** Пять худших окон (n ≥ 20):

{table(cells, ["День", "Часы (МСК)", "Доля нарушений", "Нарушений из пригодных"])}

В будни нарушается {pct(n['weekday_rate'])}, в выходные — {pct(n['weekend_rate'])}.

**Ограничения.**
- Не взятые в работу карточки ({num(k['unassigned'])}) не входят в показатель; нельзя считать, что они уложились в SLA.
- {num(k['negative_interval'])} карточек с отрицательным интервалом исключены. Если бы все они были в срок (так их
  помечает источник), доля нарушений была бы около {pct(n['if_negative_on_time'])} вместо {pct(k['sla_breach_share'])}.
- Карта показывает *когда*, но не *почему*: это не доказательство нехватки персонала.

**Что делать.** Разобрать выборку карточек из худших окон: график смен, всплески потока, время назначения.
""")


# ------------------------------------------------------------------ task 2

def task2_numbers() -> dict:
    scores = task2.load()
    default = task2.metrics(scores, task2.DEFAULT_THRESHOLD)
    curve = task2.gains(scores)
    return {
        "scores": scores, "m": default,
        "gain": {q: task2.gain_at(curve, q) for q in (0.1, 0.25, 0.5)},
        "categories": task2.category_errors(scores, task2.DEFAULT_THRESHOLD),
        "thresholds": {t: task2.metrics(scores, t) for t in (0.02, 0.05, 0.10, 0.18, 0.30)},
        "monthly": task2.monthly(scores),
        "auc": task2.roc_auc(scores), "ap": task2.average_precision(scores),
        "costs": {k: task2.cheapest(task2.cost_curve(scores, k)) for k in (1, 5, 10, 20)},
        "bands": task2.risk_bands(scores), "calibration": task2.calibration(scores),
        "mean_score": task2.labelled(scores)["score"].mean(),
    }


def task2_report(n: dict) -> None:
    m, cats, scores = n["m"], n["categories"], n["scores"]
    thresholds = [[num(t, 2), num(v["fn"]), pct(v["fnr"]), num(v["prioritized"]), pct(v["prioritized_share"]), pct(v["precision"])]
                  for t, v in n["thresholds"].items()]
    low, mid = n["thresholds"][0.05], n["thresholds"][0.10]
    bands, bins = n["bands"], n["calibration"]
    shown = cats[cats["enough"]]
    apart = shown.iloc[0]["ci_low"] > shown.iloc[-1]["ci_high"]
    spread = (f"95 % интервалы самой слабой и самой сильной категории {'не пересекаются' if apart else 'пересекаются'}, "
              f"{'так что различие вряд ли случайно' if apart else 'так что различие может быть случайным'}")
    even = task2.break_even(m, task2.metrics(scores, float(n["costs"][10]["threshold"])))
    worst_bin = (bins["mean_score"] - bins["share"]).idxmax()
    (REPORTS / "figures").mkdir(exist_ok=True)
    write("figures/calibration.svg", calibration_svg(bins))
    write("task2.md", f"""
# Задание 2. Можно ли доверять модели?

{NOTE}
**Цель.** Оценить модель `{task2.MODEL_VERSION}` как помощника по расстановке приоритетов и отделить это
от автоматического закрытия алертов.

**Термины.** *Пропуск (FN)* — реальный инцидент, который модель не выделила. *FNR* — доля таких пропусков
среди всех реальных инцидентов. *Оценка* — число от 0 до 1; карточка выделяется, если оценка ≥ порога 0,18.
Это не проверенная вероятность.

**Данные.** {num(len(scores))} оценок за {scores['date'].min():%d.%m.%Y}–{scores['date'].max():%d.%m.%Y}; с вердиктом
инцидент / False Positive — {num(m['n'])} (инцидентов {num(m['positives'])}). Остальные {num(len(scores) - m['n'])} (нет разметки,
спам, дубликаты) в качество не входят. Сохранённые решения модели совпадают с порогом 0,18 во всех строках.

![Страница «Инференс модели»](screenshots/task2_model.png)

## Методика

- Расчёты — в `src/task2.py`; пороги и фильтры дашборда используют те же функции.
- Решение модели: «инцидент», если оценка ≥ порога. Истина — вердикт аналитика.
- 95 % интервалы долей — по Уилсону; они предполагают независимость карточек, поэтому настоящая
  неопределённость может быть больше.
- Все подборы порога ретроспективные: на тех же данных, на которых считается результат.

## Главный вывод

**Модель пропускает {num(m['fn'])} из {num(m['positives'])} реальных инцидентов ({pct(m['fnr'])}) — примерно каждый пятый.**
Использовать её для сортировки очереди полезно; закрывать по ней алерты без проверки нельзя.
95 % интервал доли пропусков: {pct(m['fnr_low'])} – {pct(m['fnr_high'])}.

{table([["Recall (найдено инцидентов)", pct(m['recall'])], ["Precision (реальных среди выделенных)", pct(m['precision'])],
        ["F1 (баланс precision и recall)", pct(m['f1'])], ["ROC AUC", num(n['auc'], 3)],
        ["Average precision (площадь под кривой precision–recall)", num(n['ap'], 3)]],
       ["Метрика (порог 0,18)", "Значение"])}

*ROC AUC* — вероятность, что случайный инцидент получит оценку выше случайной ложной тревоги (0,5 — наугад,
1 — идеально). *Average precision* сравнивают с долей инцидентов ({num(m['positives'] / m['n'], 3)}) — это уровень случайного
порядка. Обе метрики не зависят от порога.

## 1. Насколько модель согласуется с аналитиками?

**График:** матрица 2×2 — опасные пропуски видны отдельной клеткой, а не растворяются в общей точности.

{table([["Был инцидент", f"{num(m['fn'])} пропущено", f"{num(m['tp'])} найдено"],
        ["Ложная тревога", f"{num(m['tn'])} не выделено", f"{num(m['fp'])} выделено зря"]],
       ["", "Модель: не инцидент", "Модель: инцидент"])}

Согласие {pct(m['agreement'])}, но это обманчивая цифра: если всегда отвечать «не инцидент», согласие было бы
{pct((m['n'] - m['positives']) / m['n'])} при пропуске всех инцидентов. Из выделенных карточек реальных лишь {pct(m['precision'])};
доля ложных тревог, ошибочно выделенных моделью (FPR), — {pct(m['fpr'])}.

## 2. Помогает ли модель расставлять приоритеты?

**График:** накопленный охват — сколько инцидентов найдено после просмотра части очереди, против случайного порядка.

{table([[f"{int(q * 100)} %", pct(v), f"{int(q * 100)} %"] for q, v in n["gain"].items()],
       ["Просмотрено очереди", "Найдено инцидентов (модель)", "При случайном порядке"])}

**Да:** среди размеченных карточек первые 25 % очереди по оценке модели содержат {pct(n['gain'][0.25])}
подтверждённых инцидентов. Карточки без разметки в расчёт не входят, и их оценки могут распределяться иначе;
при равных оценках берётся ожидание по случайному порядку.

## 3. Где модель пропускает чаще?

**График:** отсортированные полосы FNR по категориям IRP с числом инцидентов.

{table([[c, num(r['positives']), num(r['fn']), pct(r['fnr']), f"{pct(r['ci_low'])} – {pct(r['ci_high'])}",
         "да" if r['enough'] else "мало данных"]
        for c, r in cats.iterrows()], ["Категория", "Инцидентов", "Пропущено", "FNR", "95 % интервал", "n ≥ 20"])}

**Доли пропусков сильно различаются по категориям**: «Управление УЗ» и «Подозрительная активность» пропускаются
намного чаще остальных; {spread}. Причину различий эти данные не показывают.

## 4. Как порог меняет риск и объём очереди?

**График:** две кривые (пропуски и размер приоритетной очереди) на общей шкале — компромисс виден сразу.

{table(thresholds, ["Порог", "Пропущено", "FNR", "Карточек в очереди", "Доля очереди", "Точность"])}

Объёмы очереди ниже посчитаны только по размеченным карточкам.

- Порог 0,05: пропусков на {num(m['fn'] - low['fn'])} меньше, чем при 0,18, но на разбор выделяется на {num(low['prioritized'] - m['prioritized'])} карточек больше.
- Порог 0,10: пропусков на {num(m['fn'] - mid['fn'])} меньше при {num(mid['prioritized'] - m['prioritized'])} дополнительных карточках.

Это ретроспективный подбор на тех же данных, а не доказательство оптимального порога. Если SOC считает
допустимым пропуск около 10 % инцидентов (это **предположение** о допустимом риске), кандидат — 0,05; его нужно
проверить на более позднем периоде до применения.

**Уровни риска самой модели** не совпадают с порогом:

{table([[int(level), f"{num(r['low'], 2)} – {num(r['high'], 2)}", num(r['n']), num(r['incidents']), pct(r['share_of_incidents'])]
        for level, r in bands.iterrows()], ["Уровень", "Оценка", "Карточек", "Инцидентов", "Доля всех инцидентов"])}

Нижний уровень доходит до {num(bands.iloc[0]['high'], 2)}, то есть порог 0,18 лежит внутри него, и в нём
{pct(bands.iloc[0]['share_of_incidents'])} всех реальных инцидентов. Подпись «низкий риск» нельзя читать как «инцидентов нет».

## 5. Какой порог дешевле, если пропуск дороже ложной тревоги?

**График:** кривая стоимости ошибок `k × FN + FP` по порогам; `k` — сколько ложных тревог стоит один пропуск.

{table([[k, num(b['threshold'], 2), num(b['cost']), num(b['fn']), num(b['fp']), num(k * m['fn'] + m['fp'])]
        for k, b in n['costs'].items()],
       ["k", "Самый дешёвый порог", "Стоимость", "Пропущено", "Ложных в очереди", "Стоимость при 0,18"])}

**Ответ.** Зависит от k. При k = 5 и 10 дешевле порог {num(n['costs'][10]['threshold'], 2)}, но он пропускает больше инцидентов;
начиная примерно с k = {num(even, 1)} исходный 0,18 не дороже него. При k = 1 «самый дешёвый» порог пропускает
{pct(n['costs'][1]['fn'] / m['positives'])} инцидентов — для SOC такое соотношение не подходит.

**Ограничение.** k задаётся предположением, а не данными. Модель стоимости не учитывает разную тяжесть
инцидентов и то, что невыделенные карточки всё равно проверяют (тогда пропуск — это задержка).

**Что делать.** Согласовать k с руководителем SOC и только потом менять порог, проверив его на новом периоде.

## Калибровка: можно ли читать оценку как вероятность?

![Калибровка оценки модели](figures/calibration.svg)

{table([[b, num(r['n']), pct(r['mean_score']), pct(r['share'])] for b, r in bins.iterrows()],
       ["Диапазон оценки", "Карточек", "Средняя оценка", "Доля инцидентов"])}

**Нет.** В среднем модель даёт {pct(n['mean_score'])} при фактической доле инцидентов {pct(m['positives'] / m['n'])}. Сильнее всего
завышение в диапазоне {worst_bin}: оценка {pct(bins.loc[worst_bin, 'mean_score'])}, инцидентов {pct(bins.loc[worst_bin, 'share'])}. Оценку
можно использовать для порядка разбора, но не называть вероятностью.

## Стабильность по месяцам (порог 0,18)

{table([[month, num(r['n']), num(r['positives']), pct(r['fnr']), pct(r['precision'])] for month, r in n['monthly'].iterrows()],
       ["Месяц", "Карточек", "Инцидентов", "FNR", "Точность"])}

Качество заметно меняется от месяца к месяцу — его нужно контролировать постоянно.

## Ограничения

- Истиной считается вердикт аналитика; ошибки разметки не проверялись.
- Карточки без вердикта не оценены — для них качество неизвестно.
- Оценка не откалибрована (раздел «Калибровка»).
- Невыделенная часть очереди не является «сэкономленной работой».

## Что делать

1. Использовать оценку для порядка разбора, не закрывая карточки автоматически.
2. Для «Управление УЗ» и «Подозрительная активность» не полагаться на модель: разбирать независимо от оценки.
3. Отслеживать FNR ежемесячно; изменение порога — только после проверки на новых данных.
""")


# ------------------------------------------------------------------ task 3

def task3_numbers() -> dict:
    data, features = task3.load()
    team = task3.team_cards(data)
    raw, values = task3.card_values()
    past, labels = task3.history()
    column = "len_Значение Инцидента (группировка)"
    reviews = {}
    for outcome, card_id in task3.CASE_IDS.items():
        row = team[team["EntityId"] == card_id].iloc[0]
        evidence = task3.evidence(card_id, row, features)
        reviews[outcome] = (card_id, row, evidence, cases.review(card_id, evidence))
    others = {}
    for card_id in task3.OTHER_IDS:
        row = team[team["EntityId"] == card_id].iloc[0]
        others[card_id] = (row, cases.review(card_id, task3.evidence(card_id, row, features)))
    return {
        "others": others,
        "data": data, "features": features, "team": team, "audit": task3.audit(data),
        "importance": task3.importance(team, features), "everyone": task3.importance(data, features),
        "reviews": reviews, "empty_practice": (values.loc[data["EntityId"], column] == 0).mean(),
        "empty_team": int((values.loc[team["EntityId"], column] == 0).sum()),
        "empty_train": (past[column] == 0).mean(),
    }


def task3_report(n: dict) -> None:
    team, imp, everyone, audit = n["team"], n["importance"], n["everyone"], n["audit"]
    if not audit["passed"]:
        raise SystemExit(f"SHAP audit failed, report not written. Cards: {audit['failing_ids']}, "
                         f"outcome mismatches: {audit['outcome_mismatches']}")
    top6 = list(imp.head(6).index)
    means, counts = task3.signed_by_outcome(team, top6)
    cards = table(
        [[r["rank_in_team"], r["EntityId"], num(r["proba"], 6), "инцидент" if r["y_true"] else "ложная тревога",
          "инцидент" if r["proba"] >= task3.THRESHOLD else "не инцидент", r["outcome"]] for _, r in team.iterrows()],
        ["Ранг", "EntityId", "Оценка", "Вердикт", "Решение модели", "Исход"])

    sections = []
    for outcome, (card_id, row, evidence, review) in n["reviews"].items():
        evidence_table = table(
            [[e["feature"], e["kind"], e["card_value"], signed(e["shap"], 3),
              f"{pct(e['share'])} ({num(e['incidents'])} из {num(e['similar'])})" if e["similar"] else "—", e["verdict"]]
             for _, e in evidence.iterrows()],
            ["Признак", "Тип", "Значение", "SHAP", "Инцидентов среди похожих", "Проверка"])
        sections.append(f"""
### {outcome} · карточка {card_id} — {review['judgement'].lower()}

Оценка {num(row['proba'], 6)} при пороге 0,0193.

{evidence_table}

- **Что видит модель.** {review['why']}
- **Что установил аналитик.** {review['analyst']}
- **Ограничения и альтернативное объяснение.** {review['doubt']}
- **Что проверить в SOC.** {review['check']}
""")

    others = "".join(f"""
### {row['outcome']} · карточка {card_id} — {review['judgement'].lower()}

Оценка {num(row['proba'], 6)} при пороге 0,0193.

- **Что видит модель.** {review['why']}
- **Что установил аналитик.** {review['analyst']}
- **Ограничения и альтернативное объяснение.** {review['doubt']}
- **Что проверить в SOC.** {review['check']}
""" for card_id, (row, review) in n["others"].items())

    tp_fn_gap = (means.loc["TP"] - means.loc["FN"]).abs().idxmax()
    write("task3.md", f"""
# Задание 3. SHAP — объяснения для команды 9

{NOTE}
**Цель.** Сделать решения модели `lgbm_gate1__v001` (порог 0,0193) понятными и проверяемыми для аналитика SOC.

**Что такое SHAP.** Каждому признаку приписывается вклад в решение по карточке. Вклады складываются с базовым
значением и дают оценку в «лог-шансах»: плюс толкает к «инциденту», минус — к «легитимному». Это **не**
проценты вероятности и **не** причины атаки — только описание поведения модели.

**Данные.** 8 карточек команды 9, отобранных поровну по исходам. Это не выборка потока: по ним нельзя судить
о точности модели.

{cards}

![Страница «SHAP · команда 9»](screenshots/task3_shap.png)

## Методика

- Вклады TreeSHAP взяты из `shap_cards.csv`; модель не запускалась и SHAP не пересчитывался.
- Важность — среднее |SHAP|; сравнение групп — средний вклад со знаком.
- Проверка объяснения: для каждого из 8 крупнейших вкладов ищутся карточки окна обучения с тем же или близким
  значением и сравнивается доля инцидентов среди них со средней. Меньше 20 похожих — «не проверяется».
- Тексты разборов написаны вручную для этой версии данных; автотест сообщает, если стоящие за ними числа
  изменятся. Выводы аналитика пересказаны из полей «Комментарий», «Решение» и «Принятые меры»; модель их не получает.
- Значения признаков — восстановленные до кодирования: преобразования повторяют функцию `prepare` учебного
  `course_ml/data.py`. Исключение — `freq_Наименование` и `freq_Вендор`: учебная функция считает доли по своему
  окну, а здесь взяты готовые `freq_maps.json` (для неизвестного значения 0). Код обучения недоступен, поэтому
  полное совпадение этих двух признаков со входом модели не подтверждено.

## Проверка восстановления

`σ(base + сумма 73 вкладов)` совпадает с `proba` для всех {audit['cards']} карточек: максимум расхождения
{audit['max_residual']:.3e}, для команды 9 — {audit['team_max_residual']:.3e} (допуск 6e-07, значения `proba` записаны
с 6 знаками). Исходы согласуются с порогом (несовпадений: {audit['outcome_mismatches']}). Независимого `raw_score` в файле
нет, поэтому это проверка восстановления вероятности, а не отдельная проверка аддитивности.

## 1. Почему модель приняла решение по карточке?

**График:** водопад (база → 8 крупнейших вкладов → сумма остальных → итог) для любой из 8 карточек: видны
направление и размер вкладов, и они в точности складываются в решение. Порог показан как logit(0,0193).

## 2. Какие признаки влияют сильнее всего?

**График:** полосы среднего |SHAP| — знаки не гасят друг друга.

{table([[f, num(imp[f], 3), num(everyone[f], 3)] for f in imp.head(10).index],
       ["Признак", "Команда 9 (8 карточек)", "Все 320 карточек"])}

По всем 320 карточкам впереди {", ".join(f"`{f}`" for f in everyone.head(3).index)} — порядок важности зависит от набора.

## 3. Чем отличаются верные и ошибочные решения?

**График:** расходящиеся полосы среднего SHAP со знаком; в каждой группе n = {int(counts.min())}.

{table([[f] + [signed(means.loc[o, f]) for o in task3.OUTCOMES] for f in top6], ["Признак", *task3.OUTCOMES])}

Между найденными (TP) и пропущенными (FN) инцидентами сильнее всего различается `{tp_fn_gap}`. По двум
карточкам в группе это наблюдение, а не закономерность.

## 4. Можно ли подтвердить объяснение исходными данными?

**Представление:** таблица с точными значениями — аналитику нужно перепроверить каждое. Для каждого вклада
найдены похожие карточки окна обучения (июнь–август 2025) и доля инцидентов среди них. Совпадение направления
— это связь, а не доказательство: модель учитывает сочетания признаков, а редкие тексты и адреса проверить
таким способом нельзя. Комментарии аналитика написаны после разбора и **не являются** входами модели.
Узлы, учётные записи и адреса замаскированы.
{"".join(sections)}
## Остальные пять карточек

Краткий разбор; таблицы значений доступны на странице дашборда.
{others}
## Замечание о разметке

{cases.LABEL_WARNING}

## Замечание о данных

Поле «Значение Инцидента (группировка)» пусто у {n['empty_team']} из 8 карточек команды и у {pct(n['empty_practice'])} всех
карточек практики (сентябрь 2025) против {pct(n['empty_train'])} в окне обучения. Паспорт модели предупреждает о
деградации обогащения с сентября. Пустое поле при этом **повышает** оценку, то есть качество входных данных
влияет на решения.

## Вывод для SOC

1. **Что видит модель.** По карточке 520015 оценка около 0,0001 при пороге 0,0193 — «не инцидент», хотя это
   подтверждённая эксплуатация уязвимости. По карточке 521241 — «инцидент», хотя это тестовый стенд.
2. **Почему так.** Адреса, тексты команд, частота правила, время создания и пустые поля; сумма вкладов
   восстанавливает оценку.
3. **Что делать.** Из трёх вариантов (данные, порог, признак) выбираем **признак**: добавить отметки
   «упоминается CVE / эксплойт» и «разрешённый сканер или тестовый стенд». Порог не спасает карточку 520015:
   его пришлось бы опустить более чем в 150 раз. Восстановление пустых полей — следующий шаг. Любое изменение
   требует переобучения и проверки, которые в эту работу не входят.
""")


# ------------------------------------------------------------------ speaker notes

def note(title: str, shows: str, why: str, conclusion: str) -> str:
    return (f"### {title}\n\n- **Что показывает.** {shows}\n- **Почему этот график.** {why}\n"
            f"- **Вывод.** {conclusion}\n\n")


def notes_page1(a: dict) -> str:
    k, sla, stats, by_hour = a["k"], a["sla"], a["stats"], a["by_hour"]
    top = a["rules"].head(5)
    day, slot = a["cells"].index[0]
    median = by_hour["weekday_median"]
    return (
        "## Страница 1. Карточки SOC\n\n"
        f"**Что считается.** Все {num(k['total'])} карточек, время МСК. Доли инцидентов и ложных тревог — от всех "
        f"карточек (без вердикта {num(k['unknown'])}, другое {num(k['other'])}). Время до взятия — по "
        f"{num(k['valid_response'])} корректным интервалам; не взято в работу {num(k['unassigned'])}, отрицательный "
        f"интервал {num(k['negative_interval'])}. SLA: {num(k['sla_breaches'])} нарушений из {num(k['sla_eligible'])} карточек "
        "с корректным интервалом и нормативом > 0. Фильтры меняют все показатели; «Сбросить» возвращает всё.\n\n"
        + note("Как меняется нагрузка?",
               "Число карточек по неделям (с понедельника) с разбивкой по вердикту.",
               "Столбцы с накоплением показывают и общий объём, и его состав во времени.",
               f"Пиковая неделя — с {a['peak']:%d.%m.%Y}: {num(a['weeks'].loc[a['peak'], 'total'])} карточек при медиане "
               f"полной недели {num(a['full']['total'].median())}. До сентября 2024 без вердикта {pct(a['unknown_early'])}.")
        + note("Когда приходят карточки?",
               "Карточек в час в типичный будний и выходной день и в загруженный будний (90-й перцентиль). Считаются дни периода, когда поступала хотя бы одна карточка.",
               "Линии по часам показывают суточный ритм; медиана не искажается редкими всплесками.",
               f"Пик буднего дня в {int(median.idxmax()):02d}:00 — {num(median.max())} в час, в тихий час {num(median.min())}. "
               "В выходные пика почти нет. Смены стоит сверять с этим профилем.")
        + note("Когда нарушают SLA взятия?",
               "Долю нарушенных SLA по дню недели и трёхчасовому окну создания карточки.",
               "Тепловая карта находит повторяющиеся окна; доля не путает высокую нагрузку с высоким процентом нарушений.",
               f"Худшее окно (n ≥ 20): {task1.WEEKDAYS[day]} {task1.HOUR_BINS[slot]} ч — {pct(a['cells'].iloc[0])}. "
               "Почему именно тогда, карта не показывает.")
        + note("Какие правила шумят?",
               "Пять правил с наибольшим числом ложных тревог и прочие вердикты по ним.",
               "Горизонтальные полосы оставляют длинные названия читаемыми; ложные тревоги идут от нуля.",
               f"Эти 5 правил дают {pct(top[task1.FALSE_ALARM].sum() / k['false_alarm'])} всех ложных тревог (топ-10 в отчёте — "
               f"{pct(a['top_share'])}). Это очередь на настройку, а не на отключение.")
        + note("Берут ли критические быстрее?",
               "Время от создания до взятия в работу (не до решения): медиана, 25–75 %, 10–90 %.",
               "Диаграмма размаха показывает типичное значение и разброс; среднее исказили бы выбросы. Шкала "
               "логарифмическая: значения различаются в сотни раз.",
               f"Нет: медиана критических {num(stats.loc['Критическая', 'median'], 1)} мин против "
               f"{num(stats.loc['Высокая', 'median'], 1)} у высоких; SLA критических нарушен в {pct(sla.loc['Критическая', 'share'])}.")
    )


def notes_page2(b: dict) -> str:
    m, cats, bands = b["m"], b["categories"], b["bands"]
    shown, small = cats[cats["enough"]], cats[~cats["enough"]]
    best = b["costs"][10]
    low = b["thresholds"][0.05]
    return (
        "## Страница 2. Инференс модели\n\n"
        f"**Что считается.** Модель {task2.MODEL_VERSION}; {num(len(b['scores']))} оценок, из них с меткой 0/1 "
        f"{num(m['n'])} (инцидентов {num(m['positives'])}). Порог применяется к оценке инцидента, а не к вероятности "
        f"ложной тревоги. FPR (доля ложных тревог, выделенных моделью) при 0,18: {pct(m['fpr'])}.\n\n"
        + note("Где модель ошибается?",
               "Четыре исхода: строки — решение аналитика, столбцы — решение модели при выбранном пороге.",
               "Матрица 2×2 делает пропуски видимыми; общая «точность» их скрыла бы, потому что инцидентов мало.",
               f"Пропущено {num(m['fn'])} из {num(m['positives'])} ({pct(m['fnr'])}). Из выделенных карточек реальных "
               f"только {pct(m['precision'])}. Автоматически закрывать невыделенные карточки нельзя.")
        + note("Помогает ли очередь по оценке модели?",
               "Какую часть инцидентов можно найти, разбирая карточки по убыванию оценки.",
               "Кривая накопленного охвата сравнивает порядок модели со случайным.",
               f"Среди размеченных карточек первые 25 % очереди содержат {pct(b['gain'][0.25])} инцидентов. Кривая "
               "не зависит от порога: используется только порядок оценок.")
        + note("Где пропуски?",
               "Долю пропущенных инцидентов по категориям IRP, где инцидентов не меньше 20.",
               "Отсортированные полосы показывают слабые зоны; усы 95 % интервала Уилсона — насколько можно "
               "верить доле.",
               f"Слабее всего «{shown.index[0]}»: {num(shown.iloc[0]['fn'])} из {num(shown.iloc[0]['positives'])}. "
               "Малые категории не показаны на экране, выводы по ним ненадёжны: "
               + ("; ".join(f"{name} — пропущено {num(r['fn'])} из {num(r['positives'])}" for name, r in small.iterrows())
                  or "таких нет") + ".")
        + note("Что меняет порог?",
               "Долю пропусков и долю карточек в приоритетной очереди при всех порогах.",
               "Две линии на общей шкале 0–100 % показывают компромисс.",
               f"При 0,05 пропусков {num(low['fn'])} вместо {num(m['fn'])}, но в очереди {pct(low['prioritized_share'])} карточек "
               f"вместо {pct(m['prioritized_share'])}. Остальная очередь не «сэкономлена»: её тоже проверяют.")
        + note("Какой порог дешевле?",
               "Стоимость ошибок при каждом пороге: пропуски × вес + ложные карточки в очереди.",
               "Одна кривая с минимумом показывает самый дешёвый порог.",
               f"При весе 10 дешевле всего {num(best['threshold'], 2)}: стоимость {num(best['cost'])} против "
               f"{num(10 * m['fn'] + m['fp'])} при 0,18. Вес — допущение, его должен задать SOC.")
        + note("Уровень риска модели (таблица)",
               "Собственные уровни риска модели, число карточек и инцидентов в каждом.",
               "Таблица, потому что важны точные границы.",
               f"Нижний уровень доходит до {num(bands.iloc[0]['high'], 2)} и содержит {pct(bands.iloc[0]['share_of_incidents'])} "
               "инцидентов: «низкий риск» не значит «инцидентов нет».")
    )


def notes_page3(c: dict) -> str:
    team, imp, everyone, audit = c["team"], c["importance"], c["everyone"], c["audit"]
    means, _ = task3.signed_by_outcome(team, list(imp.head(6).index))
    gap = (means.loc["TP"] - means.loc["FN"]).abs().idxmax()
    reviews = {card_id: (row["outcome"], review) for card_id, row, _, review in c["reviews"].values()}
    reviews.update({card_id: (row["outcome"], review) for card_id, (row, review) in c["others"].items()})
    cards = "".join(
        f"### Карточка {card_id} ({outcome}): {review['judgement'].lower()}\n\n"
        f"- **Что видит модель.** {review['why']}\n- **Что установил аналитик.** {review['analyst']}\n"
        f"- **Ограничения.** {review['doubt']}\n- **Что проверить в SOC.** {review['check']}\n\n"
        for card_id, (outcome, review) in reviews.items())
    return (
        "## Страница 3. SHAP · команда 9\n\n"
        "**Что считается.** Модель lgbm_gate1__v001, порог 0,0193 — другая модель, чем на странице 2. TP — инцидент "
        "найден, TN — тревоги нет и это верно, FP — ложная тревога, FN — инцидент пропущен. Восемь карточек отобраны "
        f"по две на исход. Проверка вкладов: {audit['cards']} карточек, максимальное расхождение {audit['max_residual']:.2e} "
        "при допуске 6e-07; независимого raw_score нет, это проверка восстановления вероятности. Узлы, учётные записи "
        "и адреса замаскированы; длинные значения в таблице обрезаны (полные — в подсказке водопада). Звёздочка — "
        "сконструированный признак, восстановленный по учебному коду. «Похожие» — карточки окна обучения (июнь–август "
        "2025); совпадение с историей — связь, а не доказательство.\n\n"
        + note("Почему такое решение? (водопад)",
               "Путь от базового значения к итогу по выбранной карточке: 8 крупнейших вкладов и сумма остальных.",
               "Водопад показывает направление и размер вкладов, и они складываются в решение.",
               "Вклады — в лог-шансах: это не проценты и не причины атаки. Порог показан пунктиром.")
        + note("Что влияет сильнее?",
               "Пять признаков с наибольшей средней величиной вклада; переключатель добавляет все 320 карточек.",
               "Среднее по модулю не даёт вкладам разного знака уничтожить друг друга.",
               f"У команды впереди {', '.join(imp.head(3).index)}; по всем 320 — {', '.join(everyone.head(3).index)}. "
               "Порядок зависит от набора карточек.")
        + note("Чем отличаются ошибки?",
               "Средний вклад со знаком по шести главным признакам для TP, TN, FP, FN.",
               "Расходящиеся от нуля полосы показывают, куда признак тянул решение.",
               f"Найденные и пропущенные инциденты сильнее всего расходятся по «{gap}»: TP {signed(means.loc['TP', gap])}, "
               f"FN {signed(means.loc['FN', gap])}. В группе 2 карточки: это наблюдение, а не статистика.")
        + f"**Замечание о разметке.** {cases.LABEL_WARNING}\n\n"
        + cards
    )


# ------------------------------------------------------------------ defense

def presentation(a: dict, b: dict, c: dict) -> None:
    k, m = a["k"], b["m"]
    fn_evidence = c["reviews"]["FN"][2]
    dst = fn_evidence[fn_evidence["feature"] == "dst"].iloc[0]
    sla, stats = a["sla"], a["stats"]
    low = b["thresholds"][0.05]
    worst = b["categories"][b["categories"]["enough"]].iloc[0]
    worst_name = b["categories"][b["categories"]["enough"]].index[0]
    day, slot = a["cells"].index[0]
    write("presentation.md", f"""
# Сценарий защиты (3–5 минут) — команда 9

Перед защитой: `python app.py` (запуск занимает около 20 секунд), открыть http://127.0.0.1:5011.

## 0:00–0:30. Задача и данные

«Три страницы для руководителя SOC: поток карточек, доверие к модели и объяснения решений. Данные:
{num(k['total'])} карточек, {num(len(b['scores']))} оценок модели и 8 карточек SHAP нашей команды».

## 0:30–1:30. Карточки SOC

- KPI: «{pct(k['false_alarm_share'])} карточек — ложные тревоги, реальных инцидентов {pct(k['real_share'])}».
- Суточный профиль: «в будни пик в {int(a['by_hour']['weekday_median'].idxmax()):02d}:00 — {num(a['by_hour']['weekday_median'].max())} карточек в час против
  {num(a['by_hour']['weekday_median'].min())} ночью».
- График правил: «5 правил дают {pct(a['rules'].head(5)[task1.FALSE_ALARM].sum() / k['false_alarm'])} ложных тревог; это очередь на настройку, не на отключение».
- Диаграмма размаха — **главная находка**: «критические берут в работу медленнее всех: медиана
  {num(stats.loc['Критическая', 'median'], 1)} мин против {num(stats.loc['Высокая', 'median'], 1)} у высоких, SLA нарушен в {pct(sla.loc['Критическая', 'share'])}».
- Тепловая карта: «худшее окно — {task1.WEEKDAYS[day]} {task1.HOUR_BINS[slot]} ч, {pct(a['cells'].iloc[0])}».
- Действие: выбрать в фильтре «Критичность» значение «Критическая», затем «Сбросить».

## 1:30–2:30. Инференс модели

- «Главное число: модель пропускает {num(m['fn'])} из {num(m['positives'])} инцидентов — {pct(m['fnr'])}».
- Кривая охвата: «зато среди размеченных карточек первые 25 % очереди содержат {pct(b['gain'][0.25])}
  подтверждённых инцидентов».
- Категории: «в „{worst_name}“ пропущено {num(worst['fn'])} из {num(worst['positives'])}».
- Действие: сдвинуть ползунок на 0,05: «пропусков {num(low['fn'])} вместо {num(m['fn'])}, но в очереди {pct(low['prioritized_share'])} размеченных карточек вместо {pct(m['prioritized_share'])}». Нажать «Сбросить».
- Стоимость ошибок: «если пропуск стоит 10 ложных тревог, дешевле порог {num(b['costs'][10]['threshold'], 2)}; соотношение
  должен задать SOC».
- «Вывод: помощник для сортировки — да, автоматическое закрытие — нет».

## 2:30–4:00. SHAP

- «8 карточек, по две каждого исхода; сумма вкладов восстанавливает оценку, расхождение {c['audit']['team_max_residual']:.1e}».
- Действие: в списке «Карточка команды 9» выбрать **528237 · TP**: «частично подтверждается: внешний источник, в истории такие карточки в
  большинстве случаев инциденты; аналитик подтвердил и заблокировал адрес. Крупнейший вклад проверить нельзя».
- Действие: выбрать **520015 · FN**: «сомнительно: в тексте прямо названа атака EternalBlue, а этот текст *понизил*
  оценку; по внутреннему адресу в окне обучения
  {num(dst['incidents'])} инцидентов среди {num(dst['similar'])} похожих карточек».
- Если есть время, **521241 · FP**: «это тестовый стенд, модель о нём не знает и реагирует на час и пустые поля».

## 4:00–4:20. Ограничения и рекомендации

«Вердикты аналитиков не всегда заполнены и не всегда однозначны; пороги выбраны на прошлом периоде; SHAP не
доказывает причину. Рекомендуем: разобраться с реакцией на критические карточки, использовать модель только
для приоритета и добавить признаки CVE и тестовых стендов».

## Вероятные вопросы

**Почему именно эти графики?** Столбцы с накоплением — объём и состав во времени; горизонтальные полосы —
длинные названия; диаграмма размаха — разброс вместо среднего; тепловая карта — два измерения времени;
матрица 2×2 — пропуски отдельно; кривая охвата — польза сортировки; водопад — вклады складываются в итог.

**Почему FNR, а не accuracy?** Инцидентов мало: ответ «всегда не инцидент» дал бы согласие
{pct((m['n'] - m['positives']) / m['n'])} и пропустил бы всё.

**Какой знаменатель у SLA?** Только карточки с корректным (неотрицательным) временем взятия и нормативом > 0:
{num(k['sla_eligible'])}. Не взятые в работу ({num(k['unassigned'])}) не считаются выполненными.

**Оценка модели — это вероятность?** Нет: калибровка проверена, в средних диапазонах оценка завышена. ROC AUC
{num(b['auc'], 3)}, average precision {num(b['ap'], 3)}, F1 {pct(m['f1'])}.

**Насколько точна доля пропусков?** {pct(m['fnr'])}, 95 % интервал {pct(m['fnr_low'])} – {pct(m['fnr_high'])}.

**Почему пороги разные (0,18 и 0,0193)?** Это разные модели с разными шкалами оценок: `{task2.MODEL_VERSION}` на
странице 2 и `lgbm_gate1__v001` на странице 3.

**Почему 8 карточек не представительны?** Они отобраны по две на каждый исход, а в потоке ошибки редки.

**Что SHAP доказывает?** Только то, как модель распределила своё решение по признакам. Не причину атаки и не
эффект изменения поля.

**Как воспроизвести?** `pip install -r requirements.txt`, данные в `data/`, `python -m pytest -q`,
`python -m scripts.build_reports`, `python app.py`.

---

# Заметки докладчика по графикам

{notes_page1(a)}{notes_page2(b)}{notes_page3(c)}""")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    REPORTS.mkdir(exist_ok=True)
    data_quality()
    a, b, c = task1_numbers(), task2_numbers(), task3_numbers()
    task1_report(a)
    task2_report(b)
    task3_report(c)
    presentation(a, b, c)


if __name__ == "__main__":
    main()
