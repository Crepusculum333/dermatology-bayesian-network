from inference.common import (
    get_variable_states,
    validate_query_and_evidence,
    get_topological_order,
    get_cpd_probability,
    normalize_distribution
)


def _enumerate_all(model, variables, evidence):

    # Base case: no variables remain.
    if not variables:
        return 1.0

    # Select the first variable.
    variable = variables[0]

    # Remaining variables.
    remaining = variables[1:]

    # Case 1: Variable is already observed.
    if variable in evidence:

        probability = get_cpd_probability(
            model,
            variable,
            evidence
        )

        return probability * _enumerate_all(
            model,
            remaining,
            evidence
        )

    # Case 2: Variable is hidden.
    # Enumerate all possible states and sum their probabilities.

    total = 0.0

    for state in get_variable_states(model, variable):

        extended_evidence = dict(evidence)
        extended_evidence[variable] = state

        probability = get_cpd_probability(
            model,
            variable,
            extended_evidence
        )

        total += probability * _enumerate_all(
            model,
            remaining,
            extended_evidence
        )

    return total


def enumeration_inference(model, query, evidence=None):
    
    # Validate the inputs.
    evidence = validate_query_and_evidence(
        model,
        query,
        evidence
    )

    # Get a topological ordering of all variables.
    variables = get_topological_order(model)

    # Get all possible states of the query variable.
    query_states = get_variable_states(model, query)

    # If the query itself is observed, its posterior is
    # concentrated entirely on the observed state.
    if query in evidence:

        evidence_probability = _enumerate_all(
            model,
            variables,
            evidence
        )

        if evidence_probability <= 0:
            raise ValueError("The supplied evidence is impossible.")

        observed_state = evidence[query]

        return {
            state: float(state == observed_state)
            for state in query_states
        }

    # Initialize the unnormalized distribution.
    distribution = {}

    # Enumerate every possible state of the query variable.
    for state in query_states:

        extended_evidence = dict(evidence)
        extended_evidence[query] = state

        distribution[state] = _enumerate_all(
            model,
            variables,
            extended_evidence
        )

    # Normalize to obtain the posterior distribution.
    return normalize_distribution(distribution)
