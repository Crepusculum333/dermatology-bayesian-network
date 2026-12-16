import numpy as np
import pandas as pd

from models.parameters import load_training_data
from models.naive_bayes import train_naive_network
from models.extended_bayes import train_extended_network

from inference.enumeration import enumeration_inference

from evaluation.model_evaluation import (
    load_test_data,
    calculate_metrics
)

from evaluation.results import (
    save_dataframe,
    INCOMPLETE_DETAILED,
    INCOMPLETE_SUMMARY,
)

from utils.preprocessing import FEATURES, TARGET


MISSING_RATES = [0.0, 0.25, 0.50, 0.75, 1.0]
REPEATS = 5
RANDOM_STATE = 440


#  ENTROPY

def calculate_entropy(posterior):
    entropy = 0.0
    for probability in posterior.values():
        if probability > 0:
            entropy -= probability * np.log2(probability)
    return float(entropy)


# GENERATE INCOMPLETE EVIDENCE

def generate_incomplete_evidence(test_data, missing_rate, rng):

    if not 0.0 <= missing_rate <= 1.0:
        raise ValueError("Missing rate must be between 0 and 1.")

    mask = rng.random(
        (len(test_data), len(FEATURES))
    ) < missing_rate

    evidence_list = []

    for row_index, (_, row) in enumerate(test_data.iterrows()):
        evidence = {}
        for feature_index, feature in enumerate(FEATURES):
            if not mask[row_index, feature_index]:
                evidence[feature] = int(row[feature])
        evidence_list.append(evidence)

    actual_missing_rate = float(mask.mean() * 100)

    return evidence_list, actual_missing_rate


#  PREDICT WITH INCOMPLETE EVIDENCE

def predict_with_incomplete_evidence(model, evidence_list):

    probabilities = []
    entropies = []

    for evidence in evidence_list:
        posterior = enumeration_inference(
            model=model,
            query=TARGET,
            evidence=evidence
        )
        probabilities.append(float(posterior[1]))
        entropies.append(calculate_entropy(posterior))

    return (
        np.asarray(probabilities),
        np.asarray(entropies)
    )


#  EVALUATE ONE NETWORK

def evaluate_incomplete_evidence(model, test_data, evidence_list):

    y_true = test_data[TARGET].to_numpy(dtype=int)
    y_prob, entropies = predict_with_incomplete_evidence(model, evidence_list)
    metrics = calculate_metrics(y_true, y_prob)

    return {
        "Accuracy": metrics["Accuracy"],
        "Precision": metrics["Precision"],
        "Recall": metrics["Recall"],
        "Macro F1": metrics["Macro F1"],
        "Log Loss": metrics["Log Loss"],
        "Mean Posterior Entropy": float(np.mean(entropies))
    }


#  RUN EXPERIMENT

def run_incomplete_evidence_experiment():

    print("=" * 70)
    print("INCOMPLETE EVIDENCE EXPERIMENT")
    print("=" * 70)

    training_data = load_training_data()
    test_data = load_test_data()

    print(f"\nTraining records: {len(training_data)}")
    print(f"Testing records: {len(test_data)}")
    print(f"Number of symptoms: {len(FEATURES)}")
    print(f"Repetitions per missingness level: {REPEATS}")

    print("\nTraining Bayesian Networks...")

    models = {
        "Naive Bayes": train_naive_network(training_data),
        "Extended Bayes": train_extended_network(training_data)
    }

    rng = np.random.default_rng(RANDOM_STATE)

    results = []

    for missing_rate in MISSING_RATES:

        print(f"\nTesting {missing_rate * 100:.0f}% missing symptoms...")

        for repeat in range(REPEATS):

            evidence_list, actual_missing_rate = generate_incomplete_evidence(
                test_data, missing_rate, rng
            )

            for model_name, model in models.items():
                metrics = evaluate_incomplete_evidence(model, test_data, evidence_list)
                results.append({
                    "Network": model_name,
                    "Requested Missing (%)": missing_rate * 100,
                    "Actual Missing (%)": actual_missing_rate,
                    "Repeat": repeat + 1,
                    **metrics
                })

    detailed_results = pd.DataFrame(results)

    metric_columns = [
        "Accuracy", "Precision", "Recall",
        "Macro F1", "Log Loss", "Mean Posterior Entropy"
    ]

    summary = (
        detailed_results
        .groupby(["Network", "Requested Missing (%)"])[metric_columns]
        .agg(["mean", "std"])
        .round(4)
        .reset_index()
    )
    
    summary.columns = [
        f"{col[0]} ({col[1]})" if isinstance(col, tuple) and col[1] else col[0]
        for col in summary.columns
    ]

    detailed_path = save_dataframe(detailed_results, INCOMPLETE_DETAILED)
    summary_path = save_dataframe(summary, INCOMPLETE_SUMMARY)

    print("\n" + "=" * 70)
    print("INCOMPLETE EVIDENCE SUMMARY")
    print("=" * 70)
    print(summary.to_string(index=False))

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETED")
    print("=" * 70)
    print(f"\nDetailed results saved to: {detailed_path}")
    print(f"Summary results saved to: {summary_path}")

    return detailed_results, summary


if __name__ == "__main__":
    run_incomplete_evidence_experiment()