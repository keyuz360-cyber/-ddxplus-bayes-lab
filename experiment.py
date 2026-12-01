"""Run a synthetic case or evaluate predictions on the provided test split."""

import argparse
import json
from collections import Counter

from bayes import fit, infer
from data import load_dataset


def evaluate(network, test, labels, hidden=()):
    pairs = Counter()
    for case in test:
        evidence = {key: value for key, value in case["evidence"].items() if key not in hidden}
        prediction = next(iter(infer(network, evidence)["posterior"]))
        pairs[case["label"], prediction] += case.get("count", 1)
    correct = sum(pairs[code, code] for code in labels)
    total = sum(pairs.values())
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total,
        "labels": list(labels),
        "matrix": [[pairs[actual, predicted] for predicted in labels] for actual in labels],
    }


def main():
    train, test, features, labels = load_dataset()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=156, help="测试集行号，从 0 开始")
    parser.add_argument("--hide", choices=features, action="append", default=[])
    parser.add_argument("--alpha", type=float, default=1)
    parser.add_argument("--reverse", action="store_true", help="逆序消去未知证据")
    parser.add_argument("--evaluate", action="store_true", help="评估整个测试集，应用相同隐藏项")
    args = parser.parse_args()
    if not 0 <= args.case < len(test):
        parser.error(f"病例行号须在 0–{len(test) - 1} 之间。")

    try:
        network = fit(train, features, labels, args.alpha)
    except ValueError as error:
        parser.error(str(error))
    case = test[args.case]
    evidence = {key: value for key, value in case["evidence"].items() if key not in args.hide}
    report = {
        "case": case["id"], "gold": case["label"], "evidence": evidence,
        **infer(network, evidence, reverse=args.reverse),
    }
    if args.evaluate:
        report["evaluation"] = evaluate(network, test, labels, args.hide)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
