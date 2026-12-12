<<<<<<< HEAD
# Bayesian Disease Diagnosis

**ITCS440 — Artificial Intelligence Project**

A comparative study of Bayesian network structures and probabilistic inference algorithms for disease prediction using symptoms and risk factors.

## Overview

Bayesian networks represent uncertain relationships between variables using directed acyclic graphs (DAGs) and conditional probability tables (CPTs). Given observed symptoms and risk factors, a Bayesian network can infer a posterior probability distribution over a disease variable, even when some information is unavailable.

This project aims to develop a disease prediction system and investigate two aspects of Bayesian reasoning:

1. **Network structure:** How does relaxing the conditional independence assumptions of Naive Bayes affect predictive performance and model complexity?
2. **Probabilistic inference:** How do exact and approximate inference algorithms compare in computational efficiency and inference error?

## Objectives

- Construct a Naive Bayes network and an extended Bayesian network using the same variables and dataset.
- Estimate conditional probability tables from training data and validate both networks.
- Implement and compare exact and approximate inference algorithms.
- Support predictions with complete and incomplete evidence.
- Evaluate the trade-offs between network complexity, predictive performance, inference accuracy, and execution time.
- Provide an interactive interface for entering evidence and displaying posterior probabilities.

## Bayesian Network Structures

### Naive Bayes Network

The disease variable is the parent of every observable feature. Features are assumed to be conditionally independent given the disease.

```mermaid
graph TD
    D[Disease] --> S1[Symptom 1]
    D --> S2[Symptom 2]
    D --> S3[Symptom 3]
    D --> S4[Symptom 4]
```

The joint distribution factorizes as:

$$
P(D,X_1,\ldots,X_n)=P(D)\prod_{i=1}^{n}P(X_i\mid D)
$$

### Extended Bayesian Network

The extended network uses the same variables but introduces selected dependencies between observable features, relaxing some of the conditional independence assumptions of Naive Bayes.

```mermaid
graph TD
    D[Disease] --> S1[Symptom 1]
    D --> S2[Symptom 2]
    D --> S3[Symptom 3]
    D --> S4[Symptom 4]
    S1 --> S2
    S2 --> S3
```

For the illustrative structure above:

$$
P(D,X_1,X_2,X_3,X_4)=P(D)P(X_1\mid D)P(X_2\mid D,X_1)P(X_3\mid D,X_2)P(X_4\mid D)
$$

The diagrams are illustrative; actual additional dependencies will be justified using domain knowledge or relationships observed in the training data. Both models will use the same feature set, data splits, and parameter estimation approach for a controlled comparison.

## Inference Algorithms

| Algorithm | Type | Planned implementation | Description |
| --- | --- | --- | --- |
| Enumeration | Exact | From scratch | Sums over possible assignments of unobserved variables. |
| Variable Elimination | Exact | pgmpy | Eliminates unobserved variables through factor multiplication and marginalization. |
| Rejection Sampling | Approximate | From scratch | Generates samples and discards those inconsistent with the observed evidence. |
| Likelihood Weighting | Approximate | From scratch | Fixes evidence variables and weights samples by the likelihood of the evidence. |

The inference algorithms will share a common interface and support both network structures. Exact inference will provide a reference posterior for evaluating approximate inference.

## Dataset

The project will use a publicly available disease-related dataset. The [UCI Dermatology dataset](https://archive.ics.uci.edu/dataset/33/dermatology) is a candidate, subject to the final choice of disease target and available features.

The intended scope is one disease target variable and approximately 6–10 observable features. If a binary target is required, it will distinguish the selected disease from the other represented conditions rather than from the entire healthy population.

Data preparation will include handling missing values, selecting relevant features, encoding or discretizing variables where necessary, and splitting records into training and testing sets. Feature selection, learned preprocessing parameters, network dependency selection, and CPT estimation will use training data only.

## Experimental Evaluation

| Experiment | Comparison | Evaluation metrics |
| --- | --- | --- |
| Network structure | Naive Bayes vs. extended BN | Accuracy, macro F1-score, log loss, number of independent CPT parameters |
| Exact inference | Enumeration vs. Variable Elimination | Runtime, posterior agreement |
| Approximate inference | Rejection Sampling vs. Likelihood Weighting | Runtime, posterior error, sample size, acceptance rate or effective sample size |
| Incomplete evidence | Different proportions of observed features | Predictive accuracy, log loss, posterior entropy |

For sampling experiments, multiple random seeds and sample sizes will be used. Posterior error will be measured against exact inference, for example using total variation distance. Runs with no accepted samples or zero total weight will be reported explicitly rather than silently omitted. If necessary, small synthetic networks will supplement the disease network for scalability experiments.

Predictive performance (agreement with actual disease labels) and inference accuracy (agreement with the model's exact posterior) will be evaluated separately.

## Contributors

- Fatima Ali Salman Madan
- Nawraa Ahmed Abdulla Abdullah
- Adel AbdulMohsen Buabood
=======
# Bayesian Disease Diagnosis

**ITCS440 — Artificial Intelligence Project**

A comparative study of Bayesian network structures and probabilistic inference algorithms for disease prediction using symptoms and risk factors.

> **Project status:** In planning and development. The network designs and experiments below describe the intended implementation. Final dataset, features, and network dependencies are subject to selection and validation.

## Overview

Bayesian networks represent uncertain relationships between variables using directed acyclic graphs (DAGs) and conditional probability tables (CPTs). Given observed symptoms and risk factors, a Bayesian network can infer a posterior probability distribution over a disease variable, even when some information is unavailable.

This project aims to develop a disease prediction system and investigate two aspects of Bayesian reasoning:

1. **Network structure:** How does relaxing the conditional independence assumptions of Naive Bayes affect predictive performance and model complexity?
2. **Probabilistic inference:** How do exact and approximate inference algorithms compare in computational efficiency and inference error?

## Objectives

- Construct a Naive Bayes network and an extended Bayesian network using the same variables and dataset.
- Estimate conditional probability tables from training data and validate both networks.
- Implement and compare exact and approximate inference algorithms.
- Support predictions with complete and incomplete evidence.
- Evaluate the trade-offs between network complexity, predictive performance, inference accuracy, and execution time.
- Provide an interactive interface for entering evidence and displaying posterior probabilities.

## Bayesian Network Structures

### Naive Bayes Network

The disease variable is the parent of every observable feature. Features are assumed to be conditionally independent given the disease.

```mermaid
graph TD
    D[Disease] --> S1[Symptom 1]
    D --> S2[Symptom 2]
    D --> S3[Symptom 3]
    D --> S4[Symptom 4]
```

The joint distribution factorizes as:

$$
P(D,X_1,\ldots,X_n)=P(D)\prod_{i=1}^{n}P(X_i\mid D)
$$

### Extended Bayesian Network

The extended network uses the same variables but introduces selected dependencies between observable features, relaxing some of the conditional independence assumptions of Naive Bayes.

```mermaid
graph TD
    D[Disease] --> S1[Symptom 1]
    D --> S2[Symptom 2]
    D --> S3[Symptom 3]
    D --> S4[Symptom 4]
    S1 --> S2
    S2 --> S3
```

For the illustrative structure above:

$$
P(D,X_1,X_2,X_3,X_4)=P(D)P(X_1\mid D)P(X_2\mid D,X_1)P(X_3\mid D,X_2)P(X_4\mid D)
$$

The diagrams are illustrative; actual additional dependencies will be justified using domain knowledge or relationships observed in the training data. Both models will use the same feature set, data splits, and parameter estimation approach for a controlled comparison.

## Inference Algorithms

| Algorithm | Type | Planned implementation | Description |
| --- | --- | --- | --- |
| Enumeration | Exact | From scratch | Sums over possible assignments of unobserved variables. |
| Variable Elimination | Exact | pgmpy | Eliminates unobserved variables through factor multiplication and marginalization. |
| Rejection Sampling | Approximate | From scratch | Generates samples and discards those inconsistent with the observed evidence. |
| Likelihood Weighting | Approximate | From scratch | Fixes evidence variables and weights samples by the likelihood of the evidence. |

The inference algorithms will share a common interface and support both network structures. Exact inference will provide a reference posterior for evaluating approximate inference.

## Dataset

The project will use a publicly available disease-related dataset. The [UCI Dermatology dataset](https://archive.ics.uci.edu/dataset/33/dermatology) is a candidate, subject to the final choice of disease target and available features.

The intended scope is one disease target variable and approximately 6–10 observable features. If a binary target is required, it will distinguish the selected disease from the other represented conditions rather than from the entire healthy population.

Data preparation will include handling missing values, selecting relevant features, encoding or discretizing variables where necessary, and splitting records into training and testing sets. Feature selection, learned preprocessing parameters, network dependency selection, and CPT estimation will use training data only.

## Experimental Evaluation

| Experiment | Comparison | Evaluation metrics |
| --- | --- | --- |
| Network structure | Naive Bayes vs. extended BN | Accuracy, macro F1-score, log loss, number of independent CPT parameters |
| Exact inference | Enumeration vs. Variable Elimination | Runtime, posterior agreement |
| Approximate inference | Rejection Sampling vs. Likelihood Weighting | Runtime, posterior error, sample size, acceptance rate or effective sample size |
| Incomplete evidence | Different proportions of observed features | Predictive accuracy, log loss, posterior entropy |

For sampling experiments, multiple random seeds and sample sizes will be used. Posterior error will be measured against exact inference, for example using total variation distance. Runs with no accepted samples or zero total weight will be reported explicitly rather than silently omitted. If necessary, small synthetic networks will supplement the disease network for scalability experiments.

Predictive performance (agreement with actual disease labels) and inference accuracy (agreement with the model's exact posterior) will be evaluated separately.

## Contributors

- Fatima Ali Salman Madan
- Nawraa Ahmed Abdulla Abdullah
- Adel AbdulMohsen Buabood
>>>>>>> 683837e (Add UCI Dermatology dataset and initialize data directories)
