"""Engineered features of model lgbm_gate1__v001.

Adapted from the course-provided `course_ml/data.py` (functions `prepare` and
helpers) to reconstruct the values shown next to SHAP contributions, as they are
before encoding (TF-IDF, one-hot, scaling). Only these transforms are
reproduced; no model is run.

One difference: `prepare` computes the `freq_*` shares over its own window, while
here the supplied `freq_maps.json` is used (0 for unseen values). The training
code is not available, so exact equality of those two features is unverified.
"""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pandas as pd

LIST_LEN_SOURCE = [
    "src", "dst", "suser", "duser", "CMDLINE", "Команда", "commandName",
    "processName", "FilePath", "FileName", "objectLinks", "Алерт",
    "Значение Инцидента (группировка)", "Значение Атаки (группировка)",
]
FREQ_FIELDS = {"freq_Наименование": "Наименование", "freq_Вендор": "Вендор из сием"}
TEXT_FIELDS = [
    "Наименование", "categoryMain", "categoryHigh", "categoryLow", "Пиктограмма IRP",
    "Критичность", "Критичность инцидента в источнике", "Источник инцидента",
    "Вендор из сием", "Конвейер SIEM", "Организация", "object", "CMDLINE", "Команда",
    "commandName", "processName", "Имя родителя процесса", "Путь родителя процесса",
    "ProcessPath", "object.name", "objectValue", "objectLinks", "suser", "duser", "Алерт",
    "src", "dst", "Hostname Цели", "Hostname атакующего",
]
SOURCE_COLUMNS = sorted(set(TEXT_FIELDS) | set(LIST_LEN_SOURCE) | {
    "EntityId", "Создан", "Вердикт", "Время первого события", "Время последнего события",
    "Правило корреляции SIEM", "Список вредоносных команд",
})

IP_RE = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
PRIVATE_RE = re.compile(r"^(10\.|127\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)")


def parse_json_list(value) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    text = str(value).strip()
    if text.startswith("["):
        try:
            arr = json.loads(text)
            return [str(x) for x in arr] if isinstance(arr, list) else [str(arr)]
        except ValueError:
            return [text]
    return [] if text == "" else [text]


def json_to_text(value) -> str | None:
    items = parse_json_list(value)
    return " ; ".join(items) if items else None


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for char in text:
        counts[char] = counts.get(char, 0) + 1
    total = len(text)
    return -sum((n / total) * math.log2(n / total) for n in counts.values())


def ips(value) -> list[str]:
    return IP_RE.findall(str(value)) if value is not None else []


def is_private(ip: str) -> bool:
    return bool(PRIVATE_RE.match(ip))


def _private_share(value) -> float:
    found = ips(value)
    return float(np.mean([is_private(i) for i in found])) if found else np.nan


def engineer(cards: pd.DataFrame, freq_maps: dict) -> pd.DataFrame:
    """One row of reconstructed pre-encoding feature values per card."""
    created = pd.to_datetime(cards["Создан"], format="ISO8601", utc=True)
    first = pd.to_datetime(cards["Время первого события"], format="ISO8601", utc=True)
    last = pd.to_datetime(cards["Время последнего события"], format="ISO8601", utc=True)
    bad = first < pd.Timestamp("2024-04-12", tz="UTC")
    first, last = first.mask(bad), last.mask(bad)

    out = pd.DataFrame(index=cards.index)
    out["Создан"] = created
    out["event_duration_s"] = (last - first).dt.total_seconds()
    out["create_lag_s"] = (created - last).dt.total_seconds()
    out["event_age_days"] = (created - first).dt.total_seconds() / 86400.0
    for field in LIST_LEN_SOURCE:
        out[f"len_{field}"] = cards[field].map(lambda v: len(parse_json_list(v)))
    for field in TEXT_FIELDS:
        out[field] = cards[field].map(json_to_text)

    out["n_rules"] = cards["Правило корреляции SIEM"].map(lambda v: float(len(parse_json_list(v))))
    hour, dow = created.dt.hour, created.dt.dayofweek
    out["is_business_hours"] = ((hour >= 8) & (hour < 20) & (dow < 5)).astype(int)
    out["is_night"] = (hour < 6).astype(int)

    alert = out["Алерт"].fillna("")
    out["alert_chars"] = alert.str.len()
    out["alert_words"] = alert.str.count(r"\S+")

    cmd = out["CMDLINE"].fillna("")
    out["cmd_chars"] = cmd.str.len()
    out["cmd_words"] = cmd.str.count(r"\S+")
    out["cmd_entropy"] = cmd.map(shannon_entropy)
    out["cmd_flags"] = cmd.str.split().map(
        lambda ts: float(sum(1 for t in ts if t.startswith("-") or t.startswith("/"))))
    out["cmd_has_url"] = cmd.str.contains(r"https?://", case=False, regex=True).astype(int)
    out["cmd_has_b64"] = cmd.str.contains(
        r"base64|-enc\b|-encodedcommand", case=False, regex=True).astype(int)
    out["cmd_has_pipe"] = cmd.str.contains(r"\||&&|;", regex=True).astype(int)

    path = out["ProcessPath"].fillna("")
    out["path_depth"] = path.str.count(r"\\")
    out["path_in_temp"] = path.str.lower().str.contains(
        r"\\temp\\|\\tmp\\|\\appdata\\", regex=True).astype(int)

    src, dst = out["src"], out["dst"]
    out["ip_count_src"] = src.map(lambda v: float(len(ips(v))))
    out["ip_count_dst"] = dst.map(lambda v: float(len(ips(v))))
    out["src_is_private"] = src.map(_private_share).astype(float)
    out["dst_is_private"] = dst.map(_private_share).astype(float)
    out["dst_external_count"] = dst.map(
        lambda v: float(sum(0 if is_private(i) else 1 for i in ips(v))))

    host = out["Hostname Цели"].fillna("")
    out["host_depth"] = host.str.count(r"\\")
    out["host_is_server"] = host.str.lower().str.contains(r"srv|^dc-|^dc\d", regex=True).astype(int)

    out["has_suser"] = cards["suser"].notna().astype(int)
    out["has_duser"] = cards["duser"].notna().astype(int)
    out["has_malicious"] = cards["Список вредоносных команд"].map(
        lambda v: float(len(parse_json_list(v)) > 0))

    for name, source in FREQ_FIELDS.items():
        out[name] = out[source].astype(str).map(freq_maps.get(source, {})).fillna(0.0).astype(float)
    return out
