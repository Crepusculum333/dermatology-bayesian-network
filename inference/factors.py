from itertools import product


class Factor:

  def __init__(self, variables, state_names, values):
    # Ordered tuple of variables
    self.variables = tuple(variables)

    # Possible values (states) for each variable in this factor
    self.state_names = {var: list(state_names[var]) for var in self.variables}

    # All valid row combinations in order
    domains = [self.state_names[var] for var in self.variables]
    expected_assignments = list(product(*domains)) if self.variables else [()]

    if set(values.keys()) != set(expected_assignments):
      raise ValueError(
          "Factor values keys do not match expected assignments for scope"
          f" {self.variables}."
      )

    self.values = {
        tuple(assign): float(values[assign]) for assign in expected_assignments
    }

  def get_value(self, assignment):
    """Look up the number for one specific combination of values."""
    key = tuple(assignment)
    if key not in self.values:
      raise KeyError(f"Assignment {key} not valid for scope {self.variables}.")
    return self.values[key]

  @classmethod
  def from_cpd(cls, cpd):
    """Turn a pgmpy probability table (CPD) into our Factor class."""
    if cpd is None:
      raise ValueError("Cannot build Factor from None CPD.")

    variables = tuple(cpd.variables)
    state_names = {}
    for var in variables:
      states = cpd.state_names.get(var)
      if states is None:
        card = int(cpd.get_cardinality([var])[var])
        states = list(range(card))
      state_names[var] = list(states)

    domains = [state_names[var] for var in variables]
    values = {}
    for combo in product(*domains):
      assign_dict = dict(zip(variables, combo))
      values[combo] = float(cpd.get_value(**assign_dict))

    return cls(variables=variables, state_names=state_names, values=values)

  def restrict(self, evidence):
    """Keep only rows matching observed evidence, and drop those variables."""
    if not evidence:
      return Factor(self.variables, self.state_names, dict(self.values))

    relevant_ev = {
        var: val for var, val in evidence.items() if var in self.variables
    }
    if not relevant_ev:
      return Factor(self.variables, self.state_names, dict(self.values))

    new_vars = tuple(v for v in self.variables if v not in relevant_ev)
    new_state_names = {v: self.state_names[v] for v in new_vars}
    var_to_idx = {v: i for i, v in enumerate(self.variables)}
    keep_indices = [i for i, v in enumerate(self.variables) if v not in relevant_ev]

    new_values = {}
    for assign, prob in self.values.items():
      matches = all(
          assign[var_to_idx[ev_var]] == ev_val
          for ev_var, ev_val in relevant_ev.items()
      )
      if matches:
        new_assign = tuple(assign[i] for i in keep_indices)
        new_values[new_assign] = prob

    return Factor(
        variables=new_vars, state_names=new_state_names, values=new_values
    )

  def multiply(self, other):
    """Combine two factors by multiplying matching rows."""
    union_vars = self.variables + tuple(
        v for v in other.variables if v not in self.variables
    )
    union_states = {}
    for v in union_vars:
      s1 = self.state_names.get(v)
      s2 = other.state_names.get(v)
      if s1 is not None and s2 is not None and s1 != s2:
        raise ValueError(f"Conflicting states for variable '{v}': {s1} vs {s2}")
      union_states[v] = s1 if s1 is not None else s2

    domains = [union_states[v] for v in union_vars]
    combos = list(product(*domains)) if union_vars else [()]

    new_values = {}
    for combo in combos:
      full_assign = dict(zip(union_vars, combo))
      a_self = tuple(full_assign[v] for v in self.variables)
      a_other = tuple(full_assign[v] for v in other.variables)
      new_values[combo] = self.values[a_self] * other.values[a_other]

    return Factor(
        variables=union_vars, state_names=union_states, values=new_values
    )

  def sum_out(self, variable):
    """Remove a variable by adding up its possible states (0 and 1)."""
    if variable not in self.variables:
      return Factor(self.variables, self.state_names, dict(self.values))

    elim_idx = self.variables.index(variable)
    new_vars = tuple(v for v in self.variables if v != variable)
    new_state_names = {v: self.state_names[v] for v in new_vars}

    new_values = {}
    for assign, prob in self.values.items():
      reduced_assign = assign[:elim_idx] + assign[elim_idx + 1 :]
      new_values[reduced_assign] = new_values.get(reduced_assign, 0.0) + prob

    return Factor(
        variables=new_vars, state_names=new_state_names, values=new_values
    )

  def normalize(self):
    """Divide values by their total so they sum to 1 (when total > 0)."""
    total = sum(self.values.values())
    if total <= 0.0:
      return Factor(self.variables, self.state_names, dict(self.values))

    new_values = {assign: prob / total for assign, prob in self.values.items()}
    return Factor(self.variables, self.state_names, new_values)