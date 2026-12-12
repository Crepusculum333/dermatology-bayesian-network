# Variable Elimination — Implementation Guide

**Project:** ITCS440 — Bayesian Disease Diagnosis
**Assigned component:** Exact Inference — Variable Elimination
**Owner:** VE implementation team member
**pgmpy version:** 1.1.2

---

## 1. Objective

Implement Variable Elimination (VE) as an exact probabilistic inference algorithm.

The implementation must:

- Work with both Naive and Extended Bayesian Networks.
- Accept a query variable and observed evidence.
- Support incomplete evidence.
- Return a normalized posterior probability distribution.
- Produce the same posterior probabilities as our Enumeration implementation.
- Implement factor operations independently rather than relying on pgmpy's built-in inference functionality.

The goal is not simply to produce correct predictions. The implementation should demonstrate an understanding of how Variable Elimination reduces computational work by manipulating factors and eliminating hidden variables.

## 2. Files to implement

You are responsible for two files:

```text
inference/
├── factors.py
└── variable_elimination.py
```

Do not modify `common.py` or `enumeration.py` without coordinating with the project lead.

### File 1: factors.py

**Purpose:** Implement the factor representation and all operations required by Variable Elimination.

A factor represents a function over a set of variables.

For example:

[
f(A,B)=P(A\mid B)
]

A factor should contain:

- Variables in its scope.
- Possible states of each variable.
- Probability values for each assignment.

**Recommended representation**

Use a Factor class with:

```python
class Factor:

    def __init__(self, variables, state_names, values):
        pass
```

For simplicity, a dictionary-based representation is recommended:

```python
variables = ("A", "B")

values = {
    (0, 0): 0.2,
    (0, 1): 0.3,
    (1, 0): 0.1,
    (1, 1): 0.4
}
```

Each tuple in `values` corresponds to an assignment in the same order as `variables`.

### TODO 1: Factor construction

- [ ] Implement the Factor class.
- [ ] Store the factor's variable scope.
- [ ] Store possible states for every variable.
- [ ] Store probability values.
- [ ] Validate that the probability table contains the expected assignments.
- [ ] Implement a method to retrieve a factor value for a given assignment.

Recommended method:

```python
get_value(assignment)
```

### TODO 2: Convert CPTs into factors

Use pgmpy to retrieve existing CPTs:

```python
cpd = model.get_cpds(variable)
```

You may use:

- `cpd.variables`
- `cpd.state_names`
- `cpd.get_value(**assignment)`

Convert each CPT into our own Factor representation.

Do not use pgmpy's built-in inference algorithms.

### TODO 3: Factor restriction

Restriction means applying observed evidence to a factor.

For example:

[
f(A,B,C)
]

Given:

[
B=1
]

The resulting factor becomes:

[
f(A,C\mid B=1)
]

Tasks:

- [ ] Implement evidence restriction.
- [ ] Remove observed variables from the resulting factor scope.
- [ ] Keep only assignments consistent with the evidence.
- [ ] Preserve the corresponding probability values.
- [ ] Handle evidence that does not involve the factor.

Recommended method:

```python
restrict(evidence)
```

### TODO 4: Factor multiplication

Given two factors:

[
f(A,B),\quad g(B,C)
]

Their product is:

[
h(A,B,C)=f(A,B)\times g(B,C)
]

Tasks:

- [ ] Implement factor multiplication.
- [ ] Identify shared variables.
- [ ] Construct the union of both factor scopes.
- [ ] Match assignments of shared variables.
- [ ] Multiply corresponding probability values.
- [ ] Preserve the correct variable ordering.

Recommended method:

```python
multiply(other_factor)
```

### TODO 5: Marginalization (Summing Out)

Marginalization removes a variable by summing over all its possible states.

For example:

[
h(A,C)=\sum_B f(A,B,C)
]

Tasks:

- [ ] Implement summing out a variable.
- [ ] Remove the eliminated variable from the factor scope.
- [ ] Group assignments that differ only in the eliminated variable.
- [ ] Sum their corresponding probabilities.
- [ ] Return the resulting factor.

Recommended method:

```python
sum_out(variable)
```

### TODO 6: Factor normalization

Normalization ensures that the resulting probability distribution sums to one.

[
P(X=x)=\frac{\phi(x)}{\sum_x\phi(x)}
]

Tasks:

- [ ] Calculate the sum of factor values.
- [ ] Divide every value by the total.
- [ ] Handle zero-probability factors.
- [ ] Avoid modifying the original factor unexpectedly.

Recommended method:

```python
normalize()
```

**Important:** Factors with an empty scope must be supported because eliminating all variables can produce a scalar factor.

---

## 3. File 2: variable_elimination.py

**Purpose:** Implement the actual Variable Elimination algorithm using the Factor class.

Recommended function signature:

```python
def variable_elimination(
    model,
    query,
    evidence=None,
    elimination_order=None
):
    pass
```

The function must return the same format as Enumeration:

```python
{
    0: 0.25,
    1: 0.75
}
```

Where:

- `0` = Psoriasis absent.
- `1` = Psoriasis present.

### TODO 1: Validate inputs

Reuse existing functions from `common.py`:

```python
get_variable_states()
validate_query_and_evidence()
get_topological_order()
normalize_distribution()
```

Tasks:

- [ ] Validate the query variable.
- [ ] Validate evidence variables.
- [ ] Validate evidence states.
- [ ] Handle missing evidence.
- [ ] Handle a query variable that is already observed.

### TODO 2: Initialize factors

Obtain the CPT of every variable and convert it into a Factor.

Tasks:

- [ ] Retrieve every CPT using `model.get_cpds()`.
- [ ] Convert each CPT into a factor using the Factor class.
- [ ] Store all factors in a list.

### TODO 3: Apply evidence

Restrict every factor using the observed evidence.

Tasks:

- [ ] Apply the restriction operation to relevant factors.
- [ ] Remove evidence variables from factor scopes.
- [ ] Preserve all probability information.

### TODO 4: Identify hidden variables

Hidden variables are variables that are neither the query nor observed evidence.

[
Hidden = Variables - Query - Evidence
]

Tasks:

- [ ] Identify all hidden variables.
- [ ] Support an optional elimination order.
- [ ] Validate a supplied elimination order.
- [ ] Provide a deterministic default order using the existing topological-order utility.

The elimination order must contain every hidden variable exactly once.

### TODO 5: Perform variable elimination

For every hidden variable:

1. Find all factors containing that variable.
2. Remove those factors from the current factor list.
3. Multiply the selected factors.
4. Sum out the selected variable.
5. Add the resulting factor back to the factor list.

The process is:

[
\phi_1,\phi_2,\ldots,\phi_n
]

[
\text{Multiply relevant factors}
]

[
\text{Sum out hidden variable}
]

[
\text{Return resulting factor to the list}
]

Tasks:

- [ ] Implement factor selection.
- [ ] Implement multiplication of selected factors.
- [ ] Implement summing out the current variable.
- [ ] Update the factor list.
- [ ] Repeat until all hidden variables are eliminated.

### TODO 6: Calculate the final posterior

After eliminating all hidden variables:

- [ ] Multiply all remaining factors.
- [ ] Confirm that only the query variable remains.
- [ ] Normalize the resulting factor.
- [ ] Extract the probability of each query state.
- [ ] Return a dictionary matching Enumeration's output.

### TODO 7: Handle edge cases

- [ ] Query variable already observed.
- [ ] Invalid query variable.
- [ ] Invalid evidence variable.
- [ ] Invalid evidence state.
- [ ] Incomplete evidence.
- [ ] Zero-probability evidence.
- [ ] Empty elimination order when no hidden variables exist.
- [ ] Different valid elimination orders.

---

## 4. Important implementation rules

### Library restrictions

Allowed:

- Python Standard Library.
- NumPy.
- Pandas.
- pgmpy 1.1.2.

pgmpy may be used to access the Bayesian network structure and CPT information.

Do not use:

```python
from pgmpy.inference import VariableElimination
```

Do not use built-in factor operations such as `DiscreteFactor.product()`, `marginalize()` or `reduce()` to perform the core algorithm.

All core factor operations must be implemented in `factors.py`.

### Shared interface

Both algorithms must use the same interface:

```python
enumeration_inference(
    model,
    query,
    evidence=None
)
```

```python
variable_elimination(
    model,
    query,
    evidence=None,
    elimination_order=None
)
```

Both must return:

```python
{
    0: probability_of_absence,
    1: probability_of_presence
}
```

Do not change the output format without coordinating with the project lead.

---

## 5. Verification requirements

The implementation must be checked against our existing Enumeration algorithm.

Test both networks:

- Naive Bayesian Network.
- Extended Bayesian Network.

Use the following evidence scenarios:

| Scenario            | Evidence                                                                      |
| ------------------- | ----------------------------------------------------------------------------- |
| No evidence         | `{}`                                                                          |
| One symptom         | `{"erythema": 1}`                                                             |
| Multiple symptoms   | `{"erythema": 1, "scaling": 1, "itching": 1}`                                 |
| Mixed evidence      | `{"erythema": 1, "scaling": 1, "koebner_phenomenon": 0, "family_history": 1}` |
| Incomplete evidence | `{"scalp_involvement": 1, "knee_elbow_involvement": 1}`                       |

### Expected verification

For every case:

[
P\_{VE}(D\mid e)\approx P\_{Enumeration}(D\mid e)
]

Use a numerical tolerance such as:

```python
abs(ve_result[state] - enumeration_result[state]) < 1e-10
```

Also verify:

- [ ] Probabilities sum to 1.
- [ ] Both models produce valid distributions.
- [ ] Different valid elimination orders produce the same posterior.
- [ ] Impossible evidence is handled correctly.
- [ ] The query can be observed.
- [ ] No pgmpy inference algorithm is called.

---

## 6. Expected final deliverables

The VE implementation should contain:

| File                      | Expected content                              |
| ------------------------- | --------------------------------------------- |
| `factors.py`              | Factor class and all factor operations        |
| `variable_elimination.py` | Complete exact Variable Elimination algorithm |

Before handing over the implementation:

- [ ] Both files run without errors.
- [ ] Both network structures are supported.
- [ ] All factor operations work independently.
- [ ] Results agree with Enumeration.
- [ ] The implementation is documented with meaningful comments.
- [ ] The implementation is pushed to the group's GitHub repository.

---

## 7. Questions to be able to answer during the demonstration

The implementation is not considered complete until you can explain:

1. What is a factor in a Bayesian network?
2. Why do we multiply factors?
3. What is the difference between restriction and marginalization?
4. Why do we eliminate hidden variables?
5. Why does the elimination order affect computational efficiency?
6. Why do different valid elimination orders produce the same posterior?
7. Why is Variable Elimination generally more efficient than Enumeration?
8. Why are both algorithms exact?
9. What happens when evidence is impossible?
10. How does the algorithm handle missing symptoms?

**Final objective:** Implement Variable Elimination independently and demonstrate that it produces the same exact posterior probabilities as Enumeration while potentially reducing redundant computations.
