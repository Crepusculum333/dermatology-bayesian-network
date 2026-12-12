from itertools import combinations

import numpy as np
from pgmpy.models import DiscreteBayesianNetwork

from utils.preprocessing import FEATURES, TARGET
from models.parameters import (
    learn_parameters, load_training_data, print_summary, validate_training_data,
)


def conditional_mutual_information(data, x, y):
    """Empirical I(X; Y | psoriasis), measured in bits."""
    score = 0.0
    for disease in (0, 1):
        group = data[data[TARGET] == disease]
        n = len(group)
        if n == 0:
            continue
        for a in (0, 1):
            for b in (0, 1):
                p_xy = ((group[x] == a) & (group[y] == b)).sum() / n
                if p_xy == 0:
                    continue
                p_x = (group[x] == a).sum() / n
                p_y = (group[y] == b).sum() / n
                score += (n / len(data)) * p_xy * np.log2(p_xy / (p_x * p_y))
    return float(max(0.0, score))


def select_dependencies(training_data):
    """Greedily select two edges with different children in fixed feature order."""
    data = validate_training_data(training_data)
    candidates = [
        (x, y, conditional_mutual_information(data, x, y))
        for x, y in combinations(FEATURES, 2)
    ]
    # The feature order determines edge direction, ensuring acyclicity.
    # Python's stable sort makes ties deterministic.
    candidates.sort(key=lambda item: item[2], reverse=True)
    selected = []
    children = set()
    for x, y, score in candidates:
        if y in children:
            continue
        selected.append((x, y, score))
        children.add(y)
        if len(selected) == 2:
            break
    if len(selected) != 2:
        raise ValueError("Unable to select two additional dependencies.")
    return selected


def build_extended_network(training_data):
    edges = [(TARGET, feature) for feature in FEATURES]
    edges.extend((x, y) for x, y, _ in select_dependencies(training_data))
    return DiscreteBayesianNetwork(edges)


def train_extended_network(training_data):
    model = build_extended_network(training_data)
    return learn_parameters(model, training_data)


def main():
    data = load_training_data()
    model = train_extended_network(data)
    print("Extended Bayesian Network")
    print("\nAdditional dependencies (conditional mutual information):")
    for x, y, score in select_dependencies(data):
        print(f"{x} -> {y}: {score:.6f} bits")
    print()
    print_summary(model)


if __name__ == "__main__":
    main()
