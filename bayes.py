"""A discrete Bayesian network and exact inference by variable elimination."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import reduce
from math import isfinite

DISEASE = "Disease"


@dataclass
class Factor:
    scope: tuple
    weights: dict

    def restrict(self, evidence):
        fixed = [(i, evidence[var]) for i, var in enumerate(self.scope) if var in evidence]
        kept = [i for i, var in enumerate(self.scope) if var not in evidence]
        return Factor(
            tuple(self.scope[i] for i in kept),
            {
                tuple(values[i] for i in kept): weight
                for values, weight in self.weights.items()
                if all(values[i] == value for i, value in fixed)
            },
        )

    def multiply(self, other):
        shared = [(i, other.scope.index(var)) for i, var in enumerate(self.scope)
                  if var in other.scope]
        extra = [i for i, var in enumerate(other.scope) if var not in self.scope]
        weights = {}
        for left, p_left in self.weights.items():
            for right, p_right in other.weights.items():
                if all(left[i] == right[j] for i, j in shared):
                    key = left + tuple(right[i] for i in extra)
                    weights[key] = p_left * p_right
        return Factor(self.scope + tuple(other.scope[i] for i in extra), weights)

    def sum_out(self, variable):
        position = self.scope.index(variable)
        weights = defaultdict(float)
        for values, weight in self.weights.items():
            weights[values[:position] + values[position + 1:]] += weight
        return Factor(self.scope[:position] + self.scope[position + 1:], dict(weights))


def fit(train, features, labels, alpha=1.0):
    if not train or not labels or not isfinite(alpha) or alpha <= 0:
        raise ValueError("需要非空训练集、疾病取值域和正的有限平滑系数。")

    totals = Counter()
    positive = Counter()
    for row in train:
        label, count = row["label"], row.get("count", 1)
        totals[label] += count
        for feature in features:
            if row["evidence"][feature] == 1:
                positive[label, feature] += count

    sample_count = sum(totals.values())
    prior = {(label,): (totals[label] + alpha) / (sample_count + alpha * len(labels))
             for label in labels}
    factors = [Factor((DISEASE,), prior)]

    for feature in features:
        weights = {}
        for label in labels:
            p = (positive[label, feature] + alpha) / (totals[label] + 2 * alpha)
            weights[label, 1] = p
            weights[label, 0] = 1 - p
        factors.append(Factor((DISEASE, feature), weights))
    return factors


def infer(network, evidence, reverse=False):
    features = [factor.scope[1] for factor in network[1:]]
    if any(key not in features or value not in (0, 1) for key, value in evidence.items()):
        raise ValueError("证据必须是已知的字段，取值为 0 或 1。")
    hidden = [feature for feature in features if feature not in evidence]
    if reverse:
        hidden.reverse()
    factors = [factor.restrict(evidence) for factor in network]
    trace = []
    for variable in hidden:
        bucket = [factor for factor in factors if variable in factor.scope]
        product = reduce(Factor.multiply, bucket)
        summed = product.sum_out(variable)
        trace.append({
            "feature": variable,
            "input_rows": len(product.weights),
            "output_rows": len(summed.weights),
            "values": {label: weight for (label,), weight in summed.weights.items()},
        })
        factors = [factor for factor in factors if variable not in factor.scope] + [summed]

    joint = reduce(Factor.multiply, factors)
    z = sum(joint.weights.values())
    if z <= 0:
        raise ValueError("证据联合概率为零，无法归一化。")
    posterior = {label: weight / z for (label,), weight in joint.weights.items()}
    return {
        "posterior": dict(sorted(posterior.items(), key=lambda item: -item[1])),
        "z": z,
        "eliminated": trace,
    }
