"""Decode the course's fixed JavaScript wrapper without executing it."""

import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "data" / "ddxplus.js"


def load_payload():
    assignment = SOURCE.read_text(encoding="utf-8").split("window.DDXPLUS =", 1)[1]
    return json.loads(assignment.strip().removesuffix(";"))


def load_dataset():
    raw = load_payload()
    features = {item["k"]: item["n"] for item in raw["features"]}
    labels = {item["k"]: item["n"] for item in raw["diseases"]}
    codes = tuple(labels)

    def decode(split):
        return [
            {
                "id": f"{split}-{index}",
                "age": age,
                "sex": ("女", "男")[sex],
                "label": codes[label_index],
                "evidence": {code: (mask >> bit) & 1 for bit, code in enumerate(features)},
            }
            for index, (age, sex, label_index, mask) in enumerate(raw[split])
        ]

    return decode("train"), decode("test"), features, labels
