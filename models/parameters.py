from pathlib import Path
import os

import numpy as np
import pandas as pd
from pgmpy.parameter_estimator import DiscreteBayesianEstimator

from utils.preprocessing import FEATURES, TARGET


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"


def validate_training_data(data):
    columns = FEATURES + [TARGET]

    if not set(columns).issubset(data.columns):
        raise ValueError("Training data is missing required columns.")

    if data.empty or not data[columns].isin([0, 1]).all().all():
        raise ValueError("Training data must contain only binary values.")

    if data[TARGET].nunique() != 2:
        raise ValueError("Both target classes must be represented.")

    return data[columns].copy()


def load_training_data():
    return validate_training_data(pd.read_csv(TRAIN_PATH))



def learn_parameters(model, training_data):
    data = validate_training_data(training_data)

    # Explicitly retain both states for every binary variable.
    state_names = {
        node: [0, 1]
        for node in model.nodes()
    }

    # Initialize the new Bayesian estimator.
    estimator = DiscreteBayesianEstimator(
        state_names=state_names,
        prior_type="K2",
        n_jobs=1
    )

    # Learn the conditional probability distributions.
    estimator.fit(model, data)

    # Attach the learned CPTs to the Bayesian network.
    model.add_cpds(*estimator.parameters_)

    if not model.check_model():
        raise ValueError("Invalid Bayesian network.")

    return model

def count_parameters(model):
    # A binary node with k binary parents has 2**k
    # independent CPT parameters.
    return sum(
        2 ** len(model.get_parents(node))
        for node in model.nodes()
    )


def print_summary(model):
    os.environ["COLUMNS"] = "250"

    print(f"Nodes: {len(model.nodes())}")
    print(f"Edges: {len(model.edges())}")
    print(f"CPTs: {len(model.get_cpds())}")
    print(
        f"Independent CPT parameters: "
        f"{count_parameters(model)}"
    )
    print(f"Valid model: {model.check_model()}")

    print("\n" + "=" * 60)
    print("CONDITIONAL PROBABILITY TABLES")
    print("=" * 60)

    for node in [TARGET] + FEATURES:
        cpd = model.get_cpds(node)

        print(f"\nVariable: {node}")
        print(f"Parents: {model.get_parents(node)}")
        print(cpd)

        # Verify that every CPT column sums to 1.
        assert np.allclose(
            cpd.get_values().sum(axis=0),
            1.0
        )

    print("\nAll CPTs successfully validated.")
