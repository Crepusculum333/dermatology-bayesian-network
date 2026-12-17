# Bayesian Disease Diagnosis

A comparative study of Bayesian network structures and exact probabilistic inference for psoriasis prediction using the [UCI Dermatology Dataset](https://archive.ics.uci.edu/dataset/33/dermatology).

## Objectives

- Compare Naive Bayes and Extended Bayesian Networks in terms of predictive performance and model complexity.
- Learn conditional probability tables (CPTs) using Bayesian parameter estimation with K2 smoothing.
- Implement Enumeration and Variable Elimination from scratch and compare their computational efficiency.
- Investigate the impact of elimination ordering on inference efficiency.
- Evaluate predictive performance and uncertainty under incomplete evidence.
- Provide an interactive graphical interface for probabilistic inference and experimental evaluation.

## Dataset

The dataset contains 366 records, with 292 used for training and 74 for testing. The binary target, `psoriasis`, distinguishes psoriasis (`1`) from other dermatological conditions (`0`).

| Variable | Binary Feature |
|---|---|
| $X_1$ | Erythema |
| $X_2$ | Scaling |
| $X_3$ | Definite borders |
| $X_4$ | Itching |
| $X_5$ | Koebner phenomenon |
| $X_6$ | Polygonal papules |
| $X_7$ | Knee/elbow involvement |
| $X_8$ | Scalp involvement |
| $X_9$ | Family history |

Preprocessing validates the selected features, converts them to binary values, and creates a reproducible stratified train/test split using seed `440`. Only training data is used for CPT estimation and dependency selection.

## Bayesian Network Structures

Both models use the same dataset, features, and parameter estimation method. Let $D$ denote psoriasis status.

### Naive Bayes Network

All features are conditionally independent given the disease variable:

$$
P(D,X_1,\ldots,X_9)=P(D)\prod_{i=1}^{9}P(X_i\mid D)
$$

### Extended Bayesian Network

The extended network relaxes selected conditional independence assumptions by introducing two additional edges based on conditional mutual information (CMI):

| Additional Dependency | CMI (bits) |
|---|---:|
| Koebner phenomenon → Polygonal papules | 0.111038 |
| Knee/elbow involvement → Family history | 0.076509 |

$$
\begin{aligned}
P(D,X_1,\ldots,X_9)={}&P(D)\prod_{i\in\{1,2,3,4,5,7,8\}}P(X_i\mid D)\\
&\cdot P(X_6\mid D,X_5)P(X_9\mid D,X_7)
\end{aligned}
$$

Edge directions follow the fixed feature ordering and represent statistical dependencies rather than established causal relationships.

### Structural Comparison

| Property | Naive Bayes | Extended Bayes |
|---|---:|---:|
| Nodes | 10 | 10 |
| Edges | 9 | 11 |
| Independent CPT parameters | 19 | 23 |

## Parameter Estimation

Conditional probability tables are estimated from the training dataset using Bayesian parameter estimation with K2 smoothing.

K2 smoothing introduces a pseudo-count of one for each possible state under each parent configuration:

$$
P(X=x\mid Pa(X)=u)=\frac{N(x,u)+1}{N(u)+r}
$$

where $r$ is the number of possible states of $X$.

This prevents unseen state combinations from being assigned zero probabilities, which could otherwise eliminate plausible hypotheses during probabilistic inference.

## Exact Inference

Both exact inference algorithms are implemented independently from scratch.

| Algorithm | Approach |
|---|---|
| Enumeration | Recursively sums over assignments of hidden variables and normalizes the result. |
| Variable Elimination | Restricts, multiplies, and marginalizes factors before final normalization. |

Both algorithms compute the same posterior distribution:

$$
P(X\mid e)=\alpha\sum_{\mathbf{h}}P(X,e,\mathbf{h})
$$

Here, $X$ is the query variable, $e$ is the observed evidence, $\mathbf{h}$ represents hidden-variable assignments, and $\alpha$ is the normalization constant.

`pgmpy` is used for network representation and CPT estimation. Core inference algorithms and factor operations are implemented independently without relying on its built-in inference algorithms.

Unknown features are omitted from the evidence rather than encoded as absent.

## Experimental Evaluation

| Experiment | Evaluation Metrics |
|---|---|
| Naive Bayes vs. Extended Bayes | Accuracy, precision, recall, macro F1, log loss, parameter count |
| Enumeration vs. Variable Elimination | Runtime, posterior agreement, computational operations, intermediate factor size |
| Elimination Order Comparison | Runtime, computational operations, intermediate factor size, posterior agreement |
| Incomplete Evidence | Predictive performance and posterior entropy |

Both networks are evaluated using the same 74 test records and a classification threshold of 0.5.

### Model Performance

| Metric | Naive Bayes | Extended Bayes |
|---|---:|---:|
| Accuracy | 91.89% | 91.89% |
| Precision | 84.00% | 84.00% |
| Recall | 91.30% | 91.30% |
| Macro F1 | 0.9075 | 0.9075 |
| Log Loss | 0.2367 | 0.1977 |
| Independent Parameters | 19 | 23 |

Although both networks achieve identical classification performance on the test set, the Extended Bayesian Network achieves lower log loss, indicating improved probabilistic predictions under this metric at the cost of increased model complexity.

All experimental results are available in [`results/metrics/`](results/metrics/).

## Graphical User Interface

An interactive graphical interface developed using Tkinter allows users to:

- Select a Bayesian network structure.
- Select an exact inference algorithm.
- Specify observed or unknown clinical features.
- Calculate posterior probabilities.
- Explore experimental results.

## Repository Structure

```text
dermatology-bayesian-network/
├── data/
│   ├── raw/
│   │   ├── dermatology.data
│   │   └── dermatology.names
│   └── processed/
│       ├── dermatology_processed.csv
│       ├── train.csv
│       └── test.csv
├── models/
│   ├── __init__.py
│   ├── naive_bayes.py
│   ├── extended_bayes.py
│   └── parameters.py
├── inference/
│   ├── __init__.py
│   ├── common.py
│   ├── enumeration.py
│   ├── factors.py
│   └── variable_elimination.py
├── evaluation/
│   ├── __init__.py
│   ├── model_evaluation.py
│   ├── inference_comparison.py
│   ├── incomplete_evidence.py
│   └── results.py
├── gui/
│   └── app.py
├── utils/
│   └── preprocessing.py
├── results/
│   └── metrics/
│       ├── model_evaluation.csv
│       ├── inference_comparison.csv
│       ├── elimination_order_comparison.csv
│       ├── incomplete_evidence_detailed.csv
│       └── incomplete_evidence_summary.csv
├── main.py
├── .gitignore
└── README.md
```

## Installation and Usage

```bash
python -m pip install pgmpy==1.1.2 pandas numpy
python main.py
```

To reproduce all experiments:

```bash
python main.py --run-eval --headless
```

Tkinter is required for the GUI.

## Limitations

This project is intended for educational and research purposes only. The negative class represents other dermatological conditions rather than a healthy population. The system is trained on a relatively small dataset, has not been clinically validated, and must not be used for medical diagnosis or treatment decisions.

## Contributors

- Fatima Ali Salman Madan
- Nawraa Ahmed Abdulla Abdullah
- Adel AbdulMohsen Buabood
