"""Shared paths and helpers for evaluation result files."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "metrics"

MODEL_EVALUATION = "model_evaluation.csv"
INFERENCE_COMPARISON = "inference_comparison.csv"
ELIMINATION_ORDER = "elimination_order_comparison.csv"
INCOMPLETE_DETAILED = "incomplete_evidence_detailed.csv"
INCOMPLETE_SUMMARY = "incomplete_evidence_summary.csv"

ALL_FILES = {
    "Model Evaluation": MODEL_EVALUATION,
    "Inference Comparison": INFERENCE_COMPARISON,
    "Elimination Order": ELIMINATION_ORDER,
    "Incomplete Evidence (Detailed)": INCOMPLETE_DETAILED,
    "Incomplete Evidence (Summary)": INCOMPLETE_SUMMARY,
}


def ensure_results_dir() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR


def save_dataframe(df: pd.DataFrame, filename: str) -> Path:
    ensure_results_dir()
    path = RESULTS_DIR / filename
    df.to_csv(path, index=False)
    return path


def load_dataframe(filename: str) -> pd.DataFrame:
    path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    return pd.read_csv(path)