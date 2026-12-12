# Bayesian Disease Diagnosis

**ITCS440 — Artificial Intelligence Project**

A comparative study of Bayesian network structures and exact probabilistic inference algorithms for dermatological disease prediction.

## Overview

Bayesian networks are probabilistic graphical models that represent uncertain relationships between variables using directed acyclic graphs (DAGs) and conditional probability tables (CPTs).

This project develops a Bayesian disease prediction system using the UCI Dermatology dataset. It investigates how different network structures influence probabilistic predictions and explores how exact inference algorithms calculate posterior probabilities given observed symptoms and risk factors.

The project focuses on two main aspects of Bayesian reasoning:

1. **Network structure:** How does relaxing the conditional independence assumptions of Naive Bayes affect predictive performance and model complexity?
2. **Exact probabilistic inference:** How do Enumeration and Variable Elimination calculate posterior probabilities, and how do their computational costs differ?

## Objectives

- Construct and compare a Naive Bayes network and an Extended Bayesian network using the same variables and dataset.
- Estimate conditional probability tables from training data using Bayesian parameter estimation with K2 smoothing.
- Implement Enumeration and Variable Elimination from scratch.
- Understand and demonstrate the mathematical operations underlying both exact inference algorithms.
- Support inference with complete and incomplete evidence.
- Compare the computational efficiency and posterior results of the two algorithms.
- Develop an interactive graphical user interface for entering evidence and displaying posterior probabilities.

## Bayesian Network Structures

Both networks contain the same ten variables: one disease variable and nine observable features.

### Naive Bayes Network

The disease variable is the parent of every observable feature. All features are assumed to be conditionally independent given the disease.

The joint distribution factorizes as:

\[
P(D,X_1,\ldots,X_9)
=
P(D)\prod_{i=1}^{9}P(X_i\mid D)
\]

Characteristics:

- 10 nodes.
- 9 directed edges.
- 19 independent CPT parameters.

### Extended Bayesian Network

The Extended Bayesian Network relaxes selected conditional independence assumptions by introducing additional dependencies between observable features.

The network retains the disease-to-feature relationships of the Naive Bayes model and introduces two additional dependencies:

- Koebner phenomenon → Polygonal papules.
- Knee/elbow involvement → Family history.

These dependencies were selected using conditional mutual information calculated from the training data.

The resulting network contains:

- 10 nodes.
- 11 directed edges.
- 23 independent CPT parameters.

The extended structure allows certain features to depend on both the disease and another observable feature.

Both networks use the same training data, feature set, and parameter estimation approach to ensure a controlled comparison.

## Dataset

The project uses the publicly available [UCI Dermatology Dataset](https://archive.ics.uci.edu/dataset/33/dermatology).

The prediction target is **psoriasis**, represented as a binary variable:

- `1`: Psoriasis.
- `0`: Other dermatological conditions represented in the dataset.

The nine selected binary features are:

| Feature | Description |
|---|---|
| erythema | Presence of erythema |
| scaling | Presence of scaling |
| definite_borders | Presence of definite borders |
| itching | Presence of itching |
| koebner_phenomenon | Presence of Koebner phenomenon |
| polygonal_papules | Presence of polygonal papules |
| knee_elbow_involvement | Knee/elbow involvement |
| scalp_involvement | Scalp involvement |
| family_history | Family history |

### Data Preparation

Preprocessing includes:

- Handling missing values.
- Selecting the relevant features.
- Converting selected variables into binary representations.
- Separating the dataset into training and testing sets.
- Saving the processed datasets as CSV files.

Training data is used for parameter estimation and selecting additional network dependencies. Testing data is reserved for evaluating predictive performance.

## Exact Inference Algorithms

The project implements two exact probabilistic inference algorithms from scratch.

Both algorithms support the Naive and Extended Bayesian networks and use the same query and evidence interface.

### 1. Enumeration

**Type:** Exact inference  
**Implementation:** From scratch

Enumeration calculates posterior probabilities by recursively considering all possible assignments of hidden variables.

The algorithm:

1. Takes a query variable and observed evidence.
2. Enumerates every possible state of the query variable.
3. Recursively explores possible assignments of hidden variables.
4. Retrieves the corresponding conditional probabilities from the CPTs.
5. Multiplies probabilities along each assignment.
6. Sums over hidden variable assignments.
7. Normalizes the resulting distribution.

Enumeration provides a direct implementation of the full probabilistic inference equation:

\[
P(X\mid e)=\alpha P(X,e)
\]

Where:

- \(X\) is the query variable.
- \(e\) represents observed evidence.
- \(\alpha\) is the normalization constant.

### 2. Variable Elimination

**Type:** Exact inference  
**Implementation:** From scratch

Variable Elimination computes posterior probabilities using factor operations instead of explicitly enumerating every complete assignment.

The algorithm:

1. Converts the network CPTs into factors.
2. Restricts factors using observed evidence.
3. Selects an elimination order for hidden variables.
4. Multiplies factors containing the selected variable.
5. Sums out the eliminated variable.
6. Repeats until only the query variable remains.
7. Normalizes the final factor.

The implementation includes the fundamental factor operations:

- Factor restriction.
- Factor multiplication.
- Marginalization (summing out variables).
- Normalization.

This implementation demonstrates how exact inference can reduce redundant calculations by eliminating hidden variables progressively.

### Implementation Philosophy

`pgmpy` is used for Bayesian network representation, CPT storage, and parameter estimation.

However, the built-in inference algorithms provided by pgmpy will not be used.

Enumeration, factor operations, and Variable Elimination are implemented independently to demonstrate an understanding of their underlying mathematical principles and computational procedures.

## Experimental Evaluation

The project evaluates both network structures and both exact inference algorithms.

| Experiment | Comparison | Evaluation |
|---|---|---|
| Network structure | Naive Bayes vs. Extended Bayes | Accuracy, macro F1-score, log loss, CPT parameter count |
| Exact inference | Enumeration vs. Variable Elimination | Execution time, posterior agreement |
| Incomplete evidence | Different combinations of observed features | Posterior probabilities, predictive performance, posterior entropy |
| Computational complexity | Enumeration vs. Variable Elimination | Recursive assignments, factor operations, intermediate factor sizes |

### Network Structure Comparison

Both networks will be evaluated using the same testing dataset.

Predictive performance will be measured using:

- Accuracy.
- Macro F1-score.
- Log loss.
- Number of independent CPT parameters.

This experiment investigates whether introducing additional dependencies improves predictive performance and whether the improvement justifies the increased model complexity.

### Exact Inference Comparison

Enumeration and Variable Elimination will be evaluated using identical queries and evidence.

The comparison will focus on:

- Execution time.
- Agreement between posterior probability distributions.
- Number of recursive assignments in Enumeration.
- Factor operations and intermediate factor sizes in Variable Elimination.

Since both algorithms are exact, their posterior distributions should agree, subject to numerical precision.

### Incomplete Evidence

The system will also be evaluated when some symptoms or risk factors are unavailable.

Unknown variables will remain unobserved rather than being automatically assigned a value of zero.

This experiment investigates how the amount of available evidence affects posterior probabilities and predictive uncertainty.

## Technologies and Libraries

The project uses the following technologies:

| Technology | Purpose |
|---|---|
| Python | Main programming language and algorithm implementation |
| pgmpy | Bayesian network representation and CPT parameter estimation |
| Pandas | Dataset loading and preprocessing |
| NumPy | Numerical operations and probability calculations |
| Python Standard Library | Recursive algorithms, data structures, timing, and GUI support |
| Tkinter | Graphical user interface |

No built-in pgmpy inference algorithms are used.

## Repository Structure

```text
dermatology-bayesian-network/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── __init__.py
│   ├── naive_bayes.py
│   ├── extended_bayes.py
│   └── parameters.py
│
├── inference/
│   ├── __init__.py
│   ├── common.py
│   ├── enumeration.py
│   ├── factors.py
│   └── variable_elimination.py
│
├── experiments/
│   ├── compare_networks.py
│   ├── compare_exact.py
│   └── missing_evidence.py
│
├── gui/
│   └── app.py
│
├── utils/
│   ├── preprocessing.py
│   └── metrics.py
│
├── results/
│   ├── metrics/
│   └── screenshots/
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

### Main Components

- **models/**: Defines the two Bayesian network structures and estimates their CPTs.
- **inference/**: Contains the independent implementations of Enumeration and Variable Elimination, along with shared utilities and factor operations.
- **experiments/**: Contains experiments comparing network structures, exact inference algorithms, and incomplete evidence scenarios.
- **gui/**: Implements the interactive graphical interface.
- **utils/**: Contains preprocessing and evaluation utilities.
- **results/**: Stores experimental metrics and application screenshots.
- **main.py**: Application entry point.

## Installation and Usage

### 1. Clone the repository

```bash
git clone <repository-url>
cd dermatology-bayesian-network
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it on Linux, macOS, or WSL:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

The requirements file contains the required external libraries:

```text
pgmpy==1.1.2
pandas
numpy
```

### 4. Run the application

Once the GUI is implemented:

```bash
python main.py
```

The application will allow users to:

- Select a Bayesian network structure.
- Select an exact inference algorithm.
- Enter observed symptoms and risk factors.
- Leave unavailable information unspecified.
- View the resulting posterior probability distribution.

## Limitations

This project is an educational investigation of Bayesian networks and probabilistic inference. It is not a clinically validated diagnostic system.

## Contributors

- Fatima Ali Salman Madan
- Nawraa Ahmed Abdulla Abdullah
- Adel AbdulMohsen Buabood