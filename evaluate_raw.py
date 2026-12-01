"""Train and evaluate on all rows of the five selected pathologies in raw DDXPlus."""

import argparse
import ast
import csv
import json
from collections import Counter
from itertools import islice
from pathlib import Path

from bayes import fit, infer
from data import load_payload
from experiment import evaluate

COPD = "E_123"


def feature_mask(row, features):
    evidence = set(ast.literal_eval(row["EVIDENCES"]))
    return sum(1 << bit for bit, key in enumerate(features) if key in evidence)


def decode_mask(mask, features):
    return {key: (mask >> bit) & 1 for bit, key in enumerate(features)}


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
            mask = feature_mask(row, features)
            counts[code, mask] += 1
    if not counts:
        raise ValueError(f"{path.name} 中没有找到这五类病例。")
    records = [
        {
            "label": code, "count": count,
            "evidence": decode_mask(mask, features),
        }
        for (code, mask), count in counts.items()
    ]
    totals = {code: sum(row["count"] for row in records if row["label"] == code)
              for code in label_codes.values()}
    return records, {"rows_scanned": scanned, "class_counts": totals}


def explain_case(path, row_number, label_codes, features, network):
    if row_number < 1:
        raise ValueError("测试记录号从 1 开始。")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(islice(csv.DictReader(stream), row_number - 1, row_number), None)
    if row is None:
        raise ValueError("测试记录号超出 CSV 范围。")
    if row["PATHOLOGY"] not in label_codes:
        raise ValueError("该记录的标签不在实验的五个类别中。")

    evidence = decode_mask(feature_mask(row, features), features)
    partial = {key: value for key, value in evidence.items() if key != COPD}
    hidden_result = infer(network, partial)
    copd_factor = next(factor for factor in network if factor.scope[-1] == COPD)
    return {
        "row": row_number,
        "age": int(row["AGE"]),
        "sex": row["SEX"],
        "label": label_codes[row["PATHOLOGY"]],
        "evidence": evidence,
        "prior": {code: probability for (code,), probability in network[0].weights.items()},
        "copd_likelihood": {
            code: copd_factor.weights[code, evidence[COPD]] for code in label_codes.values()
        },
        "cough_only": infer(network, {"E_201": evidence["E_201"]})["posterior"],
        "hidden_copd": hidden_result["posterior"],
        "copd_elimination": hidden_result["eliminated"][0],
        "full_evidence": infer(network, evidence)["posterior"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="包含 train.csv 和 test.csv 的目录")
    parser.add_argument("--case-row", type=int, help="推导指定测试记录，1 表示表头后的第一条")
    args = parser.parse_args()
    payload = load_payload()
    label_codes = {item["en"]: item["k"] for item in payload["diseases"]}
    labels = tuple(label_codes.values())
    features = tuple(item["k"] for item in payload["features"])
    train, train_info = read_split(args.directory / "train.csv", label_codes, features)
    network = fit(train, features, labels)
    test_path = args.directory / "test.csv"
    if args.case_row is not None:
        try:
            case = explain_case(test_path, args.case_row, label_codes, features, network)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(case, ensure_ascii=False, indent=2))
        return

    test, test_info = read_split(test_path, label_codes, features)
    print(json.dumps({
        "train": train_info,
        "test": test_info,
        "full_evidence": evaluate(network, test, labels),
        "hidden_copd": evaluate(network, test, labels, (COPD,)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
