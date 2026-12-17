from pathlib import Path

import numpy as np
import pandas as pd

from models.parameters import load_training_data, count_parameters
from models.naive_bayes import train_naive_network
from models.extended_bayes import train_extended_network

from inference.enumeration import enumeration_inference

from utils.preprocessing import FEATURES, TARGET

from evaluation.results import save_dataframe, MODEL_EVALUATION


ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = ROOT / "data" / "processed" / "test.csv"

CLASSIFICATION_THRESHOLD = 0.5


# 1. LOAD AND VALIDATE TEST DATA

def load_test_data():

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Testing dataset not found: {TEST_PATH}"
        )

    data = pd.read_csv(TEST_PATH)

    columns = FEATURES + [TARGET]

    if not set(columns).issubset(data.columns):
        raise ValueError(
            "Testing data is missing required columns."
        )

    data = data[columns].copy()

    if data.empty:
        raise ValueError("Testing dataset is empty.")

    if data.isnull().any().any():
        raise ValueError(
            "Testing data contains missing values."
        )

    if not data.isin([0, 1]).all().all():
        raise ValueError(
            "Testing data must contain only binary values."
        )

    if data[TARGET].nunique() != 2:
        raise ValueError(
            "Testing data must contain both target classes."
        )

    return data


# 2. CALCULATE EVALUATION METRICS

def calculate_metrics(y_true, y_prob):
    """
    Calculate predictive performance metrics.

    Precision and recall refer to the positive class
    (psoriasis = 1).

    Macro F1 gives equal weight to both classes.
    Log loss evaluates predicted probabilities.
    """

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    if len(y_true) != len(y_prob):
        raise ValueError(
            "Actual labels and predictions must have equal lengths."
        )

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    if not np.isfinite(y_prob).all():
        raise ValueError(
            "Predicted probabilities must be finite."
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Actual labels must be binary.")

    if ((y_prob < 0) | (y_prob > 1)).any():
        raise ValueError(
            "Predicted probabilities must be between 0 and 1."
        )

    # Convert posterior probabilities into predictions.
    y_pred = (
        y_prob >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    # Confusion matrix components.
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    # Accuracy.
    accuracy = (tp + tn) / len(y_true)

    # Precision for psoriasis = 1.
    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0 else 0.0
    )

    # Recall for psoriasis = 1.
    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0.0
    )

    # F1 for positive class.
    f1_positive = (
        2 * tp / (2 * tp + fp + fn)
        if (2 * tp + fp + fn) > 0 else 0.0
    )

    # F1 for negative class.
    f1_negative = (
        2 * tn / (2 * tn + fp + fn)
        if (2 * tn + fp + fn) > 0 else 0.0
    )

    # Macro F1: equal importance for both classes.
    macro_f1 = (
        f1_positive + f1_negative
    ) / 2

    # Clip probabilities to avoid log(0).
    epsilon = 1e-15
    y_prob = np.clip(y_prob, epsilon, 1 - epsilon)

    # Binary cross-entropy / log loss.
    log_loss = -np.mean(
        y_true * np.log(y_prob)
        + (1 - y_true) * np.log(1 - y_prob)
    )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro F1": macro_f1,
        "Log Loss": log_loss,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


# 3. GENERATE PREDICTIONS

def predict_probabilities(model, test_data):
    """
    Predict P(psoriasis = 1) for every test record.

    Each record's nine features are provided as evidence.
    """

    probabilities = []

    for _, row in test_data.iterrows():

        # Construct evidence from observed features.
        evidence = {
            feature: int(row[feature])
            for feature in FEATURES
        }

        # Perform exact inference using Enumeration.
        posterior = enumeration_inference(
            model=model,
            query=TARGET,
            evidence=evidence
        )

        # Extract the probability of psoriasis = 1.
        probabilities.append(
            float(posterior[1])
        )

    return np.asarray(probabilities)


# 4. EVALUATE ONE NETWORK

def evaluate_network(model, test_data):
    """
    Evaluate a trained Bayesian Network.

    Returns its predictive metrics and
    independent CPT parameter count.
    """

    y_true = test_data[TARGET].to_numpy(dtype=int)

    # Obtain posterior probabilities.
    y_prob = predict_probabilities(
        model,
        test_data
    )

    # Calculate predictive metrics.
    metrics = calculate_metrics(
        y_true,
        y_prob
    )

    # Include model complexity.
    metrics["Parameters"] = count_parameters(model)

    return metrics


# 5. COMPARE BOTH NETWORK STRUCTURES

def run_model_comparison():
    """
    Train and evaluate Naive Bayes and Extended Bayes.

    Both networks use the same training data,
    testing data, and inference algorithm.
    """

    print("=" * 65)
    print("BAYESIAN NETWORK MODEL EVALUATION")
    print("=" * 65)

    # Load datasets.
    training_data = load_training_data()
    test_data = load_test_data()

    print(f"\nTraining records: {len(training_data)}")
    print(f"Testing records: {len(test_data)}")

    print(
        "Testing target distribution:",
        test_data[TARGET].value_counts().sort_index().to_dict()
    )

    # Train both models using training data only.
    print("\nTraining Bayesian Networks...")

    models = {
        "Naive Bayes": train_naive_network(training_data),
        "Extended Bayes": train_extended_network(training_data)
    }

    results = {}

    # Evaluate each network.
    for name, model in models.items():

        print(f"\nEvaluating {name}...")

        results[name] = evaluate_network(
            model,
            test_data
        )

    # Convert results into a comparison table.
    comparison = pd.DataFrame(results).T

    print("\n" + "=" * 65)
    print("MODEL COMPARISON RESULTS")
    print("=" * 65)

    with pd.option_context(
        "display.float_format",
        "{:.4f}".format
    ):
        print(comparison.to_string())

    # Save results for the GUI and report.
    path = save_dataframe(
        comparison.rename_axis("Model").reset_index(),
        MODEL_EVALUATION
    )

    print(f"\nResults saved to: {path}")

    print("\n" + "=" * 65)
    print("MODEL EVALUATION COMPLETED")
    print("=" * 65)

    return comparison


if __name__ == "__main__":
    run_model_comparison()
