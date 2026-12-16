"""
Project entry point.

- --run-eval  : run all evaluation scripts, save CSVs, then open the GUI
- --headless  : do not open the GUI (use with --run-eval)
- default     : open the GUI only
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_evaluations():
    """Run all evaluation scripts so the CSVs exist."""

    from evaluation.model_evaluation import run_model_comparison
    from evaluation.inference_comparison import (
        run_inference_comparison,
        run_elimination_order_comparison,
    )
    from evaluation.incomplete_evidence import (
        run_incomplete_evidence_experiment,
    )
    from evaluation.results import save_dataframe, MODEL_EVALUATION

    # model_evaluation.py returns a DataFrame but does not save it.
    # Save it here without modifying that file.
    print("\n### Running model evaluation ###")
    comparison = run_model_comparison()
    if comparison is not None:
        comparison_to_save = comparison.reset_index().rename(
            columns={"index": "Network"}
        )
        save_dataframe(comparison_to_save, MODEL_EVALUATION)
        print(f"Model evaluation saved to {MODEL_EVALUATION}")

    print("\n### Running inference comparison ###")
    run_inference_comparison()

    print("\n### Running elimination order comparison ###")
    run_elimination_order_comparison()

    print("\n### Running incomplete evidence experiment ###")
    run_incomplete_evidence_experiment()


def launch_gui():
    try:
        from gui.app import launch
    except ImportError as exc:
        print(f"GUI could not be imported: {exc}", file=sys.stderr)
        sys.exit(1)
    launch()


def main():
    parser = argparse.ArgumentParser(
        description="Bayesian Disease Diagnosis — main entry point"
    )
    parser.add_argument(
        "--run-eval", action="store_true",
        help="Run all evaluation scripts before launching the GUI"
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Do not open the GUI (used with --run-eval)"
    )
    args = parser.parse_args()

    if args.run_eval:
        run_evaluations()

    if not args.headless:
        launch_gui()


if __name__ == "__main__":
    main()