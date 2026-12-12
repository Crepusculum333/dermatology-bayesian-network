from collections import deque
import math


def get_variable_states(model, variable):
    """
    Return all possible states of a variable.
    """

    cpd = model.get_cpds(variable)

    if cpd is None:
        raise ValueError(f"No CPT found for variable: {variable}")

    states = cpd.state_names.get(variable)

    if states is None:
        states = list(range(int(cpd.variable_card)))

    return list(states)


def validate_query_and_evidence(model, query, evidence=None):
    """
    Validate the query variable and observed evidence.
    """

    nodes = set(model.nodes())

    if query not in nodes:
        raise ValueError(f"Unknown query variable: {query}")

    if evidence is None:
        evidence = {}

    if not isinstance(evidence, dict):
        raise TypeError("Evidence must be a dictionary.")

    evidence = dict(evidence)

    for variable, state in evidence.items():

        if variable not in nodes:
            raise ValueError(
                f"Unknown evidence variable: {variable}"
            )

        valid_states = get_variable_states(model, variable)

        if state not in valid_states:
            raise ValueError(
                f"Invalid state {state} for {variable}. "
                f"Expected one of {valid_states}"
            )

    return evidence


def get_topological_order(model):
    """
    Return a topological ordering of the Bayesian network.

    Parents must appear before their children.
    Uses Kahn's algorithm.
    """

    nodes = list(model.nodes())

    children = {node: [] for node in nodes}
    in_degree = {node: 0 for node in nodes}

    for parent, child in model.edges():
        children[parent].append(child)
        in_degree[child] += 1

    queue = deque(
        node for node in nodes
        if in_degree[node] == 0
    )

    order = []

    while queue:
        node = queue.popleft()
        order.append(node)

        for child in children[node]:
            in_degree[child] -= 1

            if in_degree[child] == 0:
                queue.append(child)

    if len(order) != len(nodes):
        raise ValueError("The Bayesian network contains a cycle.")

    return order


def get_cpd_probability(model, variable, assignment):
    """
    Retrieve P(variable | its parents) for a given assignment.
    """

    cpd = model.get_cpds(variable)

    if cpd is None:
        raise ValueError(f"No CPT found for {variable}")

    required_variables = list(cpd.variables)

    missing = [
        var for var in required_variables
        if var not in assignment
    ]

    if missing:
        raise ValueError(
            f"Missing assignments required by {variable}: {missing}"
        )

    cpd_assignment = {
        var: assignment[var]
        for var in required_variables
    }

    probability = cpd.get_value(**cpd_assignment)

    return float(probability)


def normalize_distribution(distribution):
    """
    Normalize a probability distribution so that
    all probabilities sum to 1.
    """

    total = sum(distribution.values())

    if not math.isfinite(total) or total <= 0:
        raise ValueError(
            "Cannot normalize: evidence has zero probability."
        )

    return {
        state: probability / total
        for state, probability in distribution.items()
    }
