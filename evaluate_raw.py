"""Train and evaluate on all rows of the five selected pathologies in raw DDXPlus."""

import argparse
import ast
import csv
import json
from collections import Counter
from pathlib import Path

from bayes import fit
from data import load_payload
from experiment import evaluate

COPD = "E_123"


def read_split(path, label_codes, features):
    """Group identical disease/mask pairs and keep their full multiplicities."""
    counts = Counter()
    scanned = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            scanned += 1
            code = label_codes.get(row["PATHOLOGY"])
            if code is None:
                continue
            evidence = set(ast.literal_eval(row["EVIDENCES"]))
            mask = sum(1 << bit for bit, key in enumerate(features) if key in evidence)
            counts[code, mask] += 1
    if not counts:
        raise ValueError(f"{path.name} 中没有找到这五类病例。")
    records = [
        {
            "label": code, "count": count,
            "evidence": {key: (mask >> bit) & 1 for bit, key in enumerate(features)},
        }
        for (code, mask), count in counts.items()
    ]
    totals = {code: sum(row["count"] for row in records if row["label"] == code)
              for code in label_codes.values()}
    return records, {"rows_scanned": scanned, "class_counts": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="包含 train.csv 和 test.csv 的目录")
    args = parser.parse_args()
    payload = load_payload()
    label_codes = {item["en"]: item["k"] for item in payload["diseases"]}
    labels = tuple(label_codes.values())
    features = tuple(item["k"] for item in payload["features"])
    train, train_info = read_split(args.directory / "train.csv", label_codes, features)
    test, test_info = read_split(args.directory / "test.csv", label_codes, features)
    network = fit(train, features, labels)
    print(json.dumps({
        "train": train_info,
        "test": test_info,
        "full_evidence": evaluate(network, test, labels),
        "hidden_copd": evaluate(network, test, labels, (COPD,)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
