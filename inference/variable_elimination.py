from inference.common import (
    get_topological_order,
    get_variable_states,
    normalize_distribution,
    validate_query_and_evidence,
)
from inference.factors import Factor


def _multiply_factor_list(factors):
  """Multiply all factors in a list together using a plain loop."""
  if not factors:
    return Factor(variables=(), state_names={}, values={(): 1.0})

  result = factors[0]
  for factor in factors[1:]:
    result = result.multiply(factor)
  return result


def variable_elimination(model, query, evidence=None, elimination_order=None):
  # Check that query and evidence are valid
  evidence = validate_query_and_evidence(model, query, evidence)

  topo_order = get_topological_order(model)
  query_states = get_variable_states(model, query)

  # Convert every CPT in the model into a Factor
  factors = []
  for var in topo_order:
    cpd = model.get_cpds(var)
    if cpd is None:
      raise ValueError(f"No CPT found for variable: {var}")
    factors.append(Factor.from_cpd(cpd))

  #Apply observed evidence to each factor
  restricted_factors = []
  for factor in factors:
    restricted_factors.append(factor.restrict(evidence))
  factors = restricted_factors

  # Find hidden variables 
  hidden_vars = [
      var for var in topo_order if var != query and var not in evidence
  ]

  if elimination_order is None:
    order = hidden_vars
  else:
    order = list(elimination_order)
    if len(order) != len(set(order)):
      raise ValueError("elimination_order has duplicate variables.")
    if set(order) != set(hidden_vars):
      raise ValueError("elimination_order must match hidden variables.")

  #Eliminate each hidden variable one by one
  for var in order:
    with_var = [f for f in factors if var in f.variables]
    without_var = [f for f in factors if var not in f.variables]

    if with_var:
      combined = _multiply_factor_list(with_var)
      eliminated = combined.sum_out(var)
      factors = without_var + [eliminated]
    else:
      factors = without_var

  #Multiply remaining factors and sum out any non-query variables
  final_factor = _multiply_factor_list(factors)

  for var in list(final_factor.variables):
    if var != query:
      final_factor = final_factor.sum_out(var)

  # Edge case: query variable itself was given in evidence
  if query in evidence:
    evidence_prob = final_factor.get_value(())
    if evidence_prob <= 0.0:
      raise ValueError("The supplied evidence is impossible.")

    observed_state = evidence[query]
    return {
        state: (1.0 if state == observed_state else 0.0)
        for state in query_states
    }

  # Read probabilities for each query state and normalize to sum to 1
  raw_distribution = {}
  for state in query_states:
    raw_distribution[state] = final_factor.get_value((state,))

  return normalize_distribution(raw_distribution)