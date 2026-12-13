# Bayesian Disease Diagnosis

**ITCS440 — Artificial Intelligence Project**

A comparative study of Bayesian network structures and exact probabilistic inference for psoriasis prediction using the [UCI Dermatology Dataset](https://archive.ics.uci.edu/dataset/33/dermatology).

## Objectives

- Compare Naive Bayes and Extended Bayesian Networks in terms of predictive performance and model complexity.
- Learn conditional probability tables (CPTs) using Bayesian parameter estimation with K2 smoothing.
- Implement Enumeration and Variable Elimination from scratch and compare their computational efficiency.
- Investigate inference with incomplete evidence and provide an interactive graphical interface.

## Dataset

The dataset contains 366 records, with 292 used for training and 74 for testing. The binary target, `psoriasis`, distinguishes psoriasis (`1`) from other dermatological conditions (`0`).

| Variable | Binary feature |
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

Preprocessing validates the selected features, converts them to binary values, and creates a reproducible stratified train/test split (seed `440`). Only training data is used for CPT estimation and dependency selection.

## Bayesian Network Structures

Both models use the same dataset, features and parameter estimation method. Let $D$ denote psoriasis status.

### Naive Bayes Network

All features are conditionally independent given the disease variable:

$$
P(D,X_1,\ldots,X_9)=P(D)\prod_{i=1}^{9}P(X_i\mid D)
$$

### Extended Bayesian Network

The extended network relaxes selected conditional independence assumptions by adding two edges based on conditional mutual information (CMI):

| Additional dependency | CMI (bits) |
|---|---:|
| Koebner phenomenon → Polygonal papules | 0.111038 |
| Knee/elbow involvement → Family history | 0.076509 |

$$
\begin{aligned}
P(D,X_1,\ldots,X_9)={}&P(D)\prod_{i\in\{1,2,3,4,5,7,8\}}P(X_i\mid D)\\
&\cdot P(X_6\mid D,X_5)P(X_9\mid D,X_7)
\end{aligned}
$$

Edge directions follow the fixed feature ordering and represent statistical dependencies, not established causal relationships.

| Property | Naive Bayes | Extended Bayes |
|---|---:|---:|
| Nodes | 10 | 10 |
| Edges | 9 | 11 |
| Independent CPT parameters | 19 | 23 |

## Exact Inference

| Algorithm | Approach | Status |
|---|---|---|
| Enumeration | Recursively sums over assignments of hidden variables and normalizes the result. | Implemented |
| Variable Elimination | Restricts, multiplies and marginalizes factors before final normalization. | Planned |

Both algorithms target the same posterior distribution:

$$
P(X\mid e)=\alpha\sum_{\mathbf{h}}P(X,e,\mathbf{h})
$$

Here, $X$ is the query, $e$ is the evidence, $\mathbf{h}$ represents hidden-variable assignments, and $\alpha$ is the normalization constant.

`pgmpy` is used for network representation and CPT estimation. Core inference and factor operations are implemented independently without its built-in inference algorithms. Unknown features are omitted from the evidence rather than encoded as absent.

## Experimental Evaluation

| Experiment | Metrics | Status |
|---|---|---|
| Naive Bayes vs. Extended Bayes | Accuracy, precision, recall, macro F1, log loss, parameter count | Completed |
| Enumeration vs. Variable Elimination | Runtime, posterior agreement, computational operations, intermediate factor size | Planned |
| Incomplete evidence | Predictive performance, posterior entropy | Planned |

Network evaluation uses the same 74 test records, Enumeration, and a classification threshold of 0.5. Exact inference algorithms are expected to agree within numerical precision.

## Repository Structure

Intended final layout (some components are still under development):

```text
dermatology-bayesian-network/
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   ├── naive_bayes.py
│   ├── extended_bayes.py
│   └── parameters.py
├── inference/
│   ├── common.py
│   ├── enumeration.py
│   ├── factors.py
│   ├── variable_elimination.py
│   └── VARIABLE_ELIMINATION_TODO.md
├── evaluation/
│   ├── model_evaluation.py
│   ├── inference_comparison.py
│   ├── incomplete_evidence.py
│   └── results.py
├── gui/
│   └── app.py
├── utils/
│   └── preprocessing.py
├── results/
│   ├── metrics/
│   └── screenshots/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

**Dependencies:** Python, pgmpy 1.1.2, pandas and NumPy. Tkinter is planned for the GUI and may require separate system installation on Linux/WSL.

From the repository root (Linux, macOS or WSL):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Prepare data, inspect models and run the implemented evaluation:

```bash
python -m utils.preprocessing
python -m models.naive_bayes
python -m models.extended_bayes
python -m evaluation.model_evaluation
```

Once the GUI is implemented, run `python main.py` to select a network and inference algorithm, enter evidence and view posterior probabilities.

## Limitations

This project is for educational purposes only. The negative class represents other dermatological conditions, not a healthy population. The system is not clinically validated and must not be used for medical diagnosis or treatment decisions.

## Contributors

- Fatima Ali Salman Madan
- Nawraa Ahmed Abdulla Abdullah
- Adel AbdulMohsen Buabood
