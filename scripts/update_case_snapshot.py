"""Record the numbers behind the hand-written card reviews in src/cases.py.

Usage: python -m scripts.update_case_snapshot
Run it only after rereading the review texts against the new numbers. The file
holds feature names and counts, no card values.
"""

from __future__ import annotations

import json

from src import task3
from src.data_loader import PROJECT_ROOT

SNAPSHOT = PROJECT_ROOT / "tests" / "case_snapshot.json"


def snapshot() -> dict:
    data, features = task3.load()
    cards = {}
    for _, row in task3.team_cards(data).iterrows():
        card_id = int(row["EntityId"])
        evidence = task3.evidence(card_id, row, features)
        cards[str(card_id)] = {
            "outcome": row["outcome"],
            "proba": round(float(row["proba"]), 6),
            "evidence": [
                [e["feature"], round(float(e["shap"]), 3), int(e["similar"]), int(e["incidents"])]
                for _, e in evidence.iterrows()
            ],
        }
    return cards


if __name__ == "__main__":
    SNAPSHOT.write_text(json.dumps(snapshot(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", SNAPSHOT.name)
