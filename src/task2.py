"""Task 2: trust in the precomputed predictions of model wlarf-dec-jun-v3."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.common import NOT_SPECIFIED, local_dates, ratio
from src.data_loader import locate

MODEL_VERSION = "wlarf-dec-jun-v3"
DEFAULT_THRESHOLD = 0.18  # incident score; complement of the stored FP threshold 0.82
MIN_CATEGORY_POSITIVES = 20

COLUMNS = {
    "incident_id": "card_id",
    "timestamp": "assessed",
    "y": "label",
    "y_pred": "stored_prediction",
    "true_incident_proba": "score",
    "Критичность": "severity",
    "Пиктограмма IRP": "category",
    "Вердикт": "verdict",
    "version": "version",
}


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.rename(columns=COLUMNS).copy()
    if "version" in frame:
        frame = frame[frame["version"] == MODEL_VERSION]
    if frame["card_id"].duplicated().any():
        raise ValueError("Повторные оценки одной карточки: требуется явное правило выбора.")
    frame["assessed"] = pd.to_datetime(frame["assessed"], utc=True, errors="coerce")
    frame["date"] = local_dates(frame["assessed"])
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce")
    frame["severity"] = frame["severity"].fillna(NOT_SPECIFIED)
    frame["category"] = frame["category"].fillna(NOT_SPECIFIED)
    frame["score_valid"] = np.isfinite(frame["score"]) & frame["score"].between(0, 1)
    # Only 0 (false positive) and 1 (incident) are supervised labels.
    frame["evaluable"] = frame["score_valid"] & frame["label"].isin([0, 1])
    return frame


@lru_cache(maxsize=1)
def load() -> pd.DataFrame:
    return prepare(pd.read_parquet(locate("predictions"), columns=list(COLUMNS)))


def labelled(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["evaluable"]]


def predict(scores: pd.Series, threshold: float) -> pd.Series:
    return scores >= round(float(threshold), 6)


def stored_mismatches(frame: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> int:
    valid = frame[frame["score_valid"]]
    return int((predict(valid["score"], threshold).astype(int) != valid["stored_prediction"]).sum())


def metrics(frame: pd.DataFrame, threshold: float) -> dict:
    """Confusion counts and derived rates on the labelled population of `frame`."""
    data = labelled(frame)
    actual = data["label"] == 1
    predicted = predict(data["score"], threshold)
    tp = int((actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    fp = int((~actual & predicted).sum())
    tn = int((~actual & ~predicted).sum())
    total = tp + fn + fp + tn
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn, "n": total,
        "positives": tp + fn, "prioritized": tp + fp,
        "fnr": ratio(fn, tp + fn),
        "recall": ratio(tp, tp + fn),
        "precision": ratio(tp, tp + fp),
        "fpr": ratio(fp, fp + tn),
        "agreement": ratio(tp + tn, total),
        "prioritized_share": ratio(tp + fp, total),
        "false_among_prioritized": ratio(fp, tp + fp),
    }


def gains(frame: pd.DataFrame) -> pd.DataFrame:
    """Cumulative share of incidents against share of the queue reviewed.

    One point per distinct score; linear interpolation between points equals the
    expectation under a random order inside tied scores.
    """
    data = labelled(frame)
    positives = int((data["label"] == 1).sum())
    if not positives:
        return pd.DataFrame(columns=["queue", "found", "score"])
    grouped = data.groupby("score")["label"].agg(["size", "sum"]).sort_index(ascending=False)
    cumulative = grouped.cumsum()
    return pd.DataFrame({
        "queue": np.concatenate([[0.0], cumulative["size"].to_numpy() / len(data)]),
        "found": np.concatenate([[0.0], cumulative["sum"].to_numpy() / positives]),
        "score": np.concatenate([[np.nan], grouped.index.to_numpy()]),
    })


def gain_at(curve: pd.DataFrame, queue_share: float) -> float:
    if curve.empty:
        return float("nan")
    return float(np.interp(queue_share, curve["queue"], curve["found"]))


def category_errors(frame: pd.DataFrame, threshold: float, by: str = "category") -> pd.DataFrame:
    """Missed incidents per group, ranked by FNR."""
    data = labelled(frame)
    data = data[data["label"] == 1]
    missed = ~predict(data["score"], threshold)
    table = missed.groupby(data[by]).agg(["size", "sum"])
    table.columns = ["positives", "fn"]
    table["fnr"] = table["fn"] / table["positives"]
    table["enough"] = table["positives"] >= MIN_CATEGORY_POSITIVES
    return table.sort_values(["fnr", "positives"], ascending=[False, False])


def threshold_curve(frame: pd.DataFrame, current: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """FNR and prioritized share over a threshold grid (vectorised on sorted scores)."""
    data = labelled(frame)
    grid = np.unique(np.round(
        np.concatenate([np.linspace(0, 1, 101), [DEFAULT_THRESHOLD, current]]), 6))
    scores = np.sort(data["score"].to_numpy())
    positive = np.sort(data.loc[data["label"] == 1, "score"].to_numpy())
    missed = np.searchsorted(positive, grid, side="left")
    prioritized = len(scores) - np.searchsorted(scores, grid, side="left")
    return pd.DataFrame({
        "threshold": grid,
        "fnr": missed / len(positive) if len(positive) else np.nan,
        "prioritized_share": prioritized / len(scores) if len(scores) else np.nan,
    })


def monthly(frame: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    data = labelled(frame)
    rows = {
        month: metrics(group, threshold)
        for month, group in data.groupby(data["date"].dt.strftime("%Y-%m"))
    }
    return pd.DataFrame.from_dict(rows, orient="index")
