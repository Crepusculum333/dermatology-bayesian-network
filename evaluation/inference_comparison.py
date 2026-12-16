from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from models.parameters import load_training_data
from models.naive_bayes import train_naive_network
from models.extended_bayes import train_extended_network

from inference.enumeration import enumeration_inference
from inference.variable_elimination import variable_elimination
from inference.common import get_topological_order
from inference.factors import Factor

from utils.preprocessing import FEATURES, TARGET

from evaluation.results import (
    save_dataframe,
    INFERENCE_COMPARISON,
    ELIMINATION_ORDER,
)


REPEATS = 5
AGREEMENT_TOLERANCE = 1e-10


#  EVIDENCE SCENARIOS
def define_evidence_scenarios():

    return {
        "No evidence": {},

        "Single symptom": {
            "erythema": 1
        },

        "Multiple symptoms": {
            "erythema": 1,
            "scaling": 1,
            "itching": 1
        },

        "Mixed evidence": {
            "erythema": 1,
            "scaling": 1,
            "koebner_phenomenon": 0,
            "family_history": 1
        },

        "Incomplete evidence": {
            "scalp_involvement": 1,
            "knee_elbow_involvement": 1
        }
    }



#  MEASURE RUNTIME


def measure_runtime(inference_function, model, evidence,
                    elimination_order=None):

    durations = [] #stores the runtimes of each inference run
    posterior = None

    for _ in range(REPEATS):

        start = perf_counter()

        if elimination_order is None: #enumeration inference does not require an elimination order, while variable elimination does
            posterior = inference_function(
                model=model,
                query=TARGET,
                evidence=evidence
            )
        else:
            posterior = inference_function(
                model=model,
                query=TARGET,
                evidence=evidence,
                elimination_order=elimination_order
            )

        durations.append(perf_counter() - start)

    return float(np.mean(durations)), posterior


#  MEASURE VE OPERATIONS

def measure_ve_operations(model, evidence, elimination_order=None):

    statistics = {
        "factor_multiplications": 0,
        "sum_out_operations": 0,
        "intermediate_factor_entries": [],
        "intermediate_factor_scopes": []
    }

    original_multiply = Factor.multiply #saving the original multiply and sum_out methods of the Factor class to count the number of operations and track the size of intermediate factors
    original_sum_out = Factor.sum_out

    def tracked_multiply(self, other):

        result = original_multiply(self, other)

        statistics["factor_multiplications"] += 1
        statistics["intermediate_factor_entries"].append(len(result.values))
        statistics["intermediate_factor_scopes"].append(len(result.variables))

        return result

    def tracked_sum_out(self, variable):

        result = original_sum_out(self, variable)

        statistics["sum_out_operations"] += 1
        statistics["intermediate_factor_entries"].append(len(result.values))
        statistics["intermediate_factor_scopes"].append(len(result.variables))

        return result

    try:
        Factor.multiply = tracked_multiply
        Factor.sum_out = tracked_sum_out

        posterior = variable_elimination(
            model=model,
            query=TARGET,
            evidence=evidence,
            elimination_order=elimination_order
        )

    finally:
        Factor.multiply = original_multiply
        Factor.sum_out = original_sum_out

    entries = statistics["intermediate_factor_entries"]
    scopes = statistics["intermediate_factor_scopes"]

    statistics["maximum_factor_entries"] = max(entries) if entries else 0
    statistics["maximum_factor_scope"] = max(scopes) if scopes else 0

    return posterior, statistics


#  COMPARE POSTERIORS- checks if the posteriors from enumeration and variable elimination are similar enough to be considered equivalent

def compare_posteriors(enumeration_result, ve_result):

    states = sorted(enumeration_result.keys())

    differences = [
        abs(enumeration_result[state] - ve_result[state])
        for state in states
    ]

    max_difference = max(differences)
    total_variation = 0.5 * sum(differences)

    probabilities_sum_to_one = (
        np.isclose(sum(enumeration_result.values()), 1.0)
        and np.isclose(sum(ve_result.values()), 1.0)
    )

    agreement = (
        probabilities_sum_to_one
        and max_difference <= AGREEMENT_TOLERANCE
    )

    return {
        "Max Absolute Difference": max_difference,
        "Total Variation Distance": total_variation,
        "Probabilities Sum to 1": probabilities_sum_to_one,
        "Agreement": agreement
    }


#  MAIN INFERENCE COMPARISON

def run_inference_comparison():

    print("=" * 70)
    print("ENUMERATION VS VARIABLE ELIMINATION")
    print("=" * 70)

    training_data = load_training_data()

    models = {
        "Naive Bayes": train_naive_network(training_data),
        "Extended Bayes": train_extended_network(training_data)
    }

    scenarios = define_evidence_scenarios()

    results = []

    for model_name, model in models.items():

        print(f"\nNetwork: {model_name}")

        for scenario_name, evidence in scenarios.items():

            print(f"  Scenario: {scenario_name}")

            enum_time, enum_posterior = measure_runtime(
                enumeration_inference, model, evidence
            )

            ve_time, ve_posterior = measure_runtime(
                variable_elimination, model, evidence
            )

            _, statistics = measure_ve_operations(model, evidence)

            agreement = compare_posteriors(enum_posterior, ve_posterior)

            results.append({
                "Network": model_name,
                "Scenario": scenario_name,
                "Evidence Variables": len(evidence),
                "Enumeration Runtime (s)": enum_time,
                "VE Runtime (s)": ve_time,
                "Enumeration P(psoriasis=1)": enum_posterior[1],
                "VE P(psoriasis=1)": ve_posterior[1],
                **agreement,
                "Factor Multiplications": statistics["factor_multiplications"],
                "Sum-out Operations": statistics["sum_out_operations"],
                "Maximum Factor Entries": statistics["maximum_factor_entries"],
                "Maximum Factor Scope": statistics["maximum_factor_scope"]
            })

    comparison = pd.DataFrame(results)

    output_path = save_dataframe(comparison, INFERENCE_COMPARISON)

    print("\n" + "=" * 70)
    print("INFERENCE COMPARISON RESULTS")
    print("=" * 70)

    with pd.option_context(
        "display.max_columns", None,
        "display.width", 200,
        "display.float_format", "{:.8f}".format
    ):
        print(comparison.to_string(index=False))

    print(f"\nResults saved to: {output_path}")

    return comparison


# ELIMINATION ORDER COMPARISON

def run_elimination_order_comparison():

    print("\n" + "=" * 70)
    print("ELIMINATION ORDER COMPARISON")
    print("=" * 70)

    training_data = load_training_data()

    models = {
        "Naive Bayes": train_naive_network(training_data),
        "Extended Bayes": train_extended_network(training_data)
    }

    scenarios = define_evidence_scenarios()

    results = []

    for model_name, model in models.items():

        topo_order = get_topological_order(model)

        for scenario_name, evidence in scenarios.items():

            hidden_vars = [
                var for var in topo_order
                if var != TARGET and var not in evidence
            ]

            orders = {
                "Topological": hidden_vars,
                "Reverse Topological": list(reversed(hidden_vars)),
                "Alphabetical": sorted(hidden_vars)
            }

            unique_orders = {}
            for name, order in orders.items():
                key = tuple(order)
                if key not in unique_orders:
                    unique_orders[key] = name

            reference_posterior = enumeration_inference(
                model=model, query=TARGET, evidence=evidence
            )

            for order, order_name in unique_orders.items():

                runtime, posterior = measure_runtime(
                    variable_elimination,
                    model,
                    evidence,
                    elimination_order=list(order)
                )

                _, statistics = measure_ve_operations(
                    model,
                    evidence,
                    elimination_order=list(order)
                )

                agreement = compare_posteriors(reference_posterior, posterior)

                results.append({
                    "Network": model_name,
                    "Scenario": scenario_name,
                    "Elimination Order": order_name,
                    "Runtime (s)": runtime,
                    **agreement,
                    "Factor Multiplications": statistics["factor_multiplications"],
                    "Sum-out Operations": statistics["sum_out_operations"],
                    "Maximum Factor Entries": statistics["maximum_factor_entries"],
                    "Maximum Factor Scope": statistics["maximum_factor_scope"]
                })

    comparison = pd.DataFrame(results)

    output_path = save_dataframe(comparison, ELIMINATION_ORDER)

    print("\nELIMINATION ORDER RESULTS")

    with pd.option_context(
        "display.max_columns", None,
        "display.width", 200,
        "display.float_format", "{:.8f}".format
    ):
        print(comparison.to_string(index=False))

    print(f"\nResults saved to: {output_path}")

    return comparison


#  RUN BOTH

def main():

    run_inference_comparison()
    run_elimination_order_comparison()

    print("\nAll inference experiments completed.")


if __name__ == "__main__":
    main()