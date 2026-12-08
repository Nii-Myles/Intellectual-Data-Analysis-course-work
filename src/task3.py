"""Task 3: precomputed TreeSHAP values of lgbm_gate1__v001 (log-odds scale)."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import course_features as cf
from src.common import NOT_SPECIFIED, is_missing, num, ratio
from src.data_loader import DataFileError, locate
from src.masking import identifiers, mask

TEAM = 9
THRESHOLD = 0.0193
PROBA_TOLERANCE = 6e-7  # proba is stored with six decimals
RAW_TOLERANCE = 1e-6  # for the log-odds check, when raw_score is supplied
OUTCOMES = ["TP", "TN", "FP", "FN"]
METADATA = {"EntityId", "y_true", "proba", "outcome", "base", "raw_score"}
CASE_IDS = {"TP": 528237, "FP": 521241, "FN": 520015}
OTHER_IDS = [519646, 526940, 522884, 523455, 524095]  # the remaining team cards
HISTORY_WINDOW = ("2025-06-01", "2025-09-01")
MIN_SIMILAR = 20
NEUTRAL_BAND = 0.02

SUPPORTS, CONTRADICTS = "Согласуется с историей", "Противоречит истории"
NEUTRAL, NOT_CHECKABLE = "Близко к среднему", "Не проверяется: мало похожих"
UNAVAILABLE = "Не подтверждено / недоступно"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))


def logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def feature_names(shap: pd.DataFrame) -> list[str]:
    return [c for c in shap.columns if c not in METADATA]


def outcome_of(y_true: int, proba: float, threshold: float = THRESHOLD) -> str:
    predicted = proba >= threshold
    if y_true == 1:
        return "TP" if predicted else "FN"
    return "FP" if predicted else "TN"


def join(cards: pd.DataFrame, shap: pd.DataFrame) -> pd.DataFrame:
    """Validated one-to-one join of assignments and contributions."""
    for name, table, needed in [
        ("cards_practice", cards, ["team", "rank_in_team", "EntityId", "y_true", "proba", "outcome"]),
        ("shap_cards", shap, ["EntityId", "y_true", "proba", "outcome", "base"]),
    ]:
        absent = [c for c in needed if c not in table.columns]
        if absent:
            raise ValueError(f"В {name} нет колонок: {', '.join(absent)}.")
    if not np.isfinite(pd.to_numeric(shap["base"], errors="coerce")).all():
        raise ValueError("В shap_cards есть пропуски или нечисловые значения base.")
    if not (cards["y_true"].isin([0, 1]).all() and shap["y_true"].isin([0, 1]).all()):
        raise ValueError("Метка y_true должна быть 0 или 1.")
    features = feature_names(shap)
    values = shap[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("В shap_cards есть пропуски или нечисловые вклады.")
    merged = cards.merge(shap, on="EntityId", how="inner", validate="one_to_one",
                         suffixes=("", "_shap"))
    if len(merged) != len(cards) or len(merged) != len(shap):
        raise ValueError("Не все EntityId совпали между cards_practice и shap_cards.")
    if not ((merged["y_true"] == merged["y_true_shap"]).all()
            and np.allclose(merged["proba"], merged["proba_shap"], rtol=0, atol=PROBA_TOLERANCE)
            and (merged["outcome"] == merged["outcome_shap"]).all()):
        raise ValueError("Метки, оценки или исходы расходятся между двумя файлами.")
    return merged.drop(columns=["y_true_shap", "proba_shap", "outcome_shap"])


def add_reconstruction(merged: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    result = merged.copy()
    result["log_odds"] = result["base"] + result[features].sum(axis=1)
    result["proba_reconstructed"] = sigmoid(result["log_odds"])
    result["residual"] = (result["proba_reconstructed"] - result["proba"]).abs()
    if "raw_score" in result:  # independent additivity check, only when supplied
        result["raw_residual"] = (result["log_odds"] - result["raw_score"]).abs()
    expected = [outcome_of(y, p) for y, p in zip(result["y_true"], result["proba"])]
    result["outcome_consistent"] = result["outcome"] == expected
    return result


@lru_cache(maxsize=1)
def load() -> tuple[pd.DataFrame, list[str]]:
    read = lambda key: pd.read_csv(locate(key), sep=";", encoding="utf-8-sig")
    shap = read("shap_cards")
    features = feature_names(shap)
    return add_reconstruction(join(read("cards_practice"), shap), features), features


def team_cards(data: pd.DataFrame, team: int = TEAM) -> pd.DataFrame:
    return data[data["team"] == team].sort_values("rank_in_team")


def check_team(team: pd.DataFrame) -> None:
    """The page and the written reviews need exactly the eight assigned cards."""
    expected = {*CASE_IDS.values(), *OTHER_IDS}
    found = set(team["EntityId"].astype(int))
    if found != expected or len(team) != len(expected):
        raise ValueError(
            f"Набор команды {TEAM} не совпадает с разобранным: нет карточек "
            f"{sorted(expected - found)}, лишние {sorted(found - expected)}.")


def audit(data: pd.DataFrame) -> dict:
    team = team_cards(data)
    # "not <=" so that a NaN residual counts as a failure.
    failed = ~(data["residual"] <= PROBA_TOLERANCE)
    if "raw_residual" in data:
        failed |= ~(data["raw_residual"] <= RAW_TOLERANCE)
    mismatches = int((~data["outcome_consistent"]).sum())
    return {
        "passed": bool(not failed.any() and not mismatches),
        "max_raw_residual": float(data["raw_residual"].max()) if "raw_residual" in data else None,
        "cards": len(data), "teams": int(data["team"].nunique()),
        "max_residual": float(data["residual"].max()),
        "team_max_residual": float(team["residual"].max()),
        "failing_ids": data.loc[failed, "EntityId"].tolist(),
        "outcome_mismatches": mismatches,
        "has_raw_score": "raw_score" in data,
        "base_values": sorted(data["base"].unique().tolist()),
        "team_outcomes": team["outcome"].value_counts().to_dict(),
    }


def waterfall(row: pd.Series, features: list[str], top: int = 8) -> pd.DataFrame:
    """Top contributions by magnitude plus the signed sum of all the others."""
    values = row[features].astype(float)
    order = values.abs().sort_values(ascending=False, kind="stable").index
    head, rest = order[:top], order[top:]
    steps = [(name, values[name]) for name in head]
    if len(rest):
        steps.append((f"Остальные признаки ({len(rest)})", values[rest].sum()))
    table = pd.DataFrame(steps, columns=["feature", "value"])
    table["end"] = row["base"] + table["value"].cumsum()
    table["start"] = table["end"] - table["value"]
    return table


def importance(data: pd.DataFrame, features: list[str]) -> pd.Series:
    return data[features].abs().mean().sort_values(ascending=False, kind="stable")


def signed_by_outcome(data: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Mean signed SHAP per outcome group; empty groups stay NaN."""
    means = data.groupby("outcome")[features].mean().reindex(OUTCOMES)
    counts = data["outcome"].value_counts().reindex(OUTCOMES, fill_value=0)
    return means, counts


# ---------------------------------------------------------------- evidence

@lru_cache(maxsize=1)
def card_values() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(raw cards, model input values) indexed by EntityId, for the practice set."""
    raw = pd.read_parquet(locate("cards_raw"))
    raw["EntityId"] = raw["EntityId"].astype("int64")
    raw = raw.set_index("EntityId", drop=False)
    with open(locate("freq_maps"), encoding="utf-8") as handle:
        freq_maps = json.load(handle)
    return raw, cf.engineer(raw, freq_maps)


@lru_cache(maxsize=1)
def history() -> tuple[pd.DataFrame, pd.Series]:
    """Labelled cards of the model's training window (June-August 2025)."""
    path = locate("ml_dataset")
    available = pq.ParquetFile(path).schema_arrow.names
    cards = pd.read_parquet(path, columns=[c for c in cf.SOURCE_COLUMNS if c in available])
    created = pd.to_datetime(cards["Создан"], format="ISO8601", utc=True)
    start, stop = (pd.Timestamp(d, tz="UTC") for d in HISTORY_WINDOW)
    keep = (
        (created >= start) & (created < stop)
        & cards["Вердикт"].isin(["Решён", "False Positive"])
        & cards["Правило корреляции SIEM"].notna()
        & ~cards["Вендор из сием"].eq("Ручной ввод")
    )
    cards = cards[keep].reset_index(drop=True)
    with open(locate("freq_maps"), encoding="utf-8") as handle:
        freq_maps = json.load(handle)
    return cf.engineer(cards, freq_maps), cards["Вердикт"].eq("Решён").astype(int)


def similar_mask(column: pd.Series, feature: str, value) -> tuple[np.ndarray, str]:
    """Which historical cards are 'similar' on one feature, and how that was decided."""
    if feature == "Создан":
        return (column.dt.hour == value.hour).to_numpy(), f"тот же час создания ({value.hour:02d} UTC)"
    if is_missing(value):
        return column.isna().to_numpy(), "поле тоже пустое"
    if isinstance(value, str):
        return (column == value).to_numpy(), "то же значение поля"
    numbers = column.astype(float).to_numpy()
    exact = np.isclose(numbers, float(value), rtol=1e-9, atol=1e-12)
    discrete = feature.startswith(("len_", "freq_", "has_", "is_", "cmd_has", "ip_count", "n_"))
    if discrete or exact.mean() >= 0.05:
        return exact, "то же числовое значение"
    ranks = column.rank(pct=True, method="average").to_numpy()
    position = np.nanmean(numbers <= float(value))
    return (np.abs(ranks - position) <= 0.05), "близкое значение (±5 перцентилей)"


def assess(shap_value: float, similar: int, share: float, base_share: float) -> str:
    if similar < MIN_SIMILAR:
        return NOT_CHECKABLE
    if abs(share - base_share) < NEUTRAL_BAND:
        return NEUTRAL
    return SUPPORTS if (share > base_share) == (shap_value > 0) else CONTRADICTS


def kind_of(feature: str, raw_columns) -> str:
    if feature == "Создан":
        return "поле карточки (час, день недели)"
    return "поле карточки" if feature in raw_columns else "сконструированный признак"


def display_value(card: pd.Series, values: pd.Series, feature: str, limit: int = 110) -> str:
    value = values.get(feature)
    if feature == "Создан":
        return f"{value:%d.%m.%Y %H:%M} UTC"
    if is_missing(value):
        return "пусто"
    if isinstance(value, str):
        text = mask(value, identifiers(card)) if feature not in ("Наименование",) else value
        return text if len(text) <= limit else text[: limit - 1] + "…"
    number = float(value)
    return num(number) if number.is_integer() else num(number, 4)


def evidence(card_id: int, row: pd.Series, features: list[str], top: int = 8) -> pd.DataFrame:
    """Actual model inputs and historical support for the largest contributions."""
    steps = waterfall(row, features, top).iloc[:top]
    try:
        raw, values = card_values()
        past, labels = history()
    except DataFileError:
        raw = None
    if raw is None or card_id not in raw.index:
        return steps[["feature", "value"]].rename(columns={"value": "shap"}).assign(
            kind=NOT_SPECIFIED, card_value=UNAVAILABLE, rule="", similar=0,
            incidents=0, share=np.nan, base_share=np.nan, verdict=UNAVAILABLE)
    card, inputs = raw.loc[card_id], values.loc[card_id]
    base_share = float(labels.mean())
    rows = []
    for feature, shap_value in zip(steps["feature"], steps["value"]):
        selected, rule = similar_mask(past[feature], feature, inputs[feature])
        similar, incidents = int(selected.sum()), int(labels[selected].sum())
        share = ratio(incidents, similar)
        rows.append({
            "feature": feature, "shap": shap_value,
            "kind": kind_of(feature, raw.columns),
            "card_value": display_value(card, inputs, feature),
            "rule": rule, "similar": similar, "incidents": incidents,
            "share": share, "base_share": base_share,
            "verdict": assess(shap_value, similar, share, base_share),
        })
    return pd.DataFrame(rows)
