"""Redact hosts, accounts and IP addresses before card values are displayed."""

from __future__ import annotations

import re

from src.course_features import is_private, parse_json_list

IP_RE = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.\d{1,3}\.\d{1,3}\b")
FQDN_RE = re.compile(r"\b[\w-]+(?:\.[\w-]+)*\.(?:lan|local|ru|com)\b", re.IGNORECASE)
ACCOUNT_RE = re.compile(r"\b(?:iaivd|da|dl)\\+[\w.-]+", re.IGNORECASE)
USER_PATH_RE = re.compile(r"(\\+Users\\+)[^\\\s\"]+", re.IGNORECASE)
QUOTED_USER_RE = re.compile(r"((?:[Пп]ользовател\w*|[Тт]ип входа:?)\s+\"?)(?!с |в )([\w$.-]{3,})")
# Registry value names in alert texts can be a person's name: «параметр (ivanova)».
REG_VALUE_RE = re.compile(
    r"([Пп]араметр\w*(?:\s+реестра)?\s+\\*\"?\()(?!Default\)|по умолчанию\))[^)]+(\))")
SYSTEM_WORDS = {"система", "system", "windows", "анонимный", "вход", "unknown"}
IDENTITY_FIELDS = [
    "Hostname Цели", "Hostname атакующего", "suser", "duser",
    "Значение Инцидента (группировка)",
]


def identifiers(card) -> list[str]:
    """Host and account names mentioned in the identity fields of one card."""
    names: set[str] = set()
    for field in IDENTITY_FIELDS:
        for item in parse_json_list(card.get(field)):
            for part in re.split(r"[\\|]+", item):
                short = part.split(".")[0]
                for name in (part, short):
                    # IP addresses keep their own mask (it shows internal / external).
                    if (len(name) >= 4 and not name.isdigit() and name not in ("src", "dst")
                            and not IP_RE.fullmatch(part)
                            and name.lower() not in SYSTEM_WORDS):
                        names.add(name)
    return sorted(names, key=len, reverse=True)


def _mask_ip(match: re.Match) -> str:
    if match.group(0) == "0.0.0.0":
        return "0.0.0.0 (не задан)"
    kind = "внутр." if is_private(match.group(0)) else "внешн."
    return f"{match.group(1)}.{match.group(2)}.x.x ({kind})"


def mask(text: str, names: list[str] | None = None) -> str:
    text = ACCOUNT_RE.sub("<учётная запись>", str(text))
    text = FQDN_RE.sub("<узел>", text)
    for name in names or []:
        text = re.sub(re.escape(name), "<имя>", text, flags=re.IGNORECASE)
    text = USER_PATH_RE.sub(r"\1<имя>", text)
    text = REG_VALUE_RE.sub(r"\1<имя>\2", text)
    text = QUOTED_USER_RE.sub(
        lambda m: m.group(0) if m.group(2).lower() in SYSTEM_WORDS else m.group(1) + "<имя>", text)
    return IP_RE.sub(_mask_ip, text)
