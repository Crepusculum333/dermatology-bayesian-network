from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "dermatology.data"
PROCESSED_DIR = ROOT / "data" / "processed"


COLUMN_NAMES = {
    0: "erythema",
    1: "scaling",
    2: "definite_borders",
    3: "itching",
    4: "koebner_phenomenon",
    5: "polygonal_papules",
    8: "knee_elbow_involvement",
    9: "scalp_involvement",
    10: "family_history",
    34: "disease",
}

FEATURES = list(COLUMN_NAMES.values())[:-1]
TARGET = "psoriasis"
RANDOM_STATE = 440


def load_dataset():
    df = pd.read_csv(RAW_PATH, header=None, na_values="?")

    if df.shape[1] != 35:
        raise ValueError("Expected 35 columns in the raw dataset.")

    return df


def preprocess_data(df):
    # Select and rename the required columns.
    df = df[list(COLUMN_NAMES)].rename(
        columns=COLUMN_NAMES
    ).copy()

    # Check for missing values before encoding.
    if df.isna().any().any():
        raise ValueError("Missing values found in selected columns.")

    # Validate feature values.
    for feature in FEATURES:
        allowed = [0, 1] if feature == "family_history" else [0, 1, 2, 3]

        if not df[feature].isin(allowed).all():
            raise ValueError(f"Invalid values in {feature}.")

    # Validate the original disease labels.
    if not df["disease"].isin(range(1, 7)).all():
        raise ValueError("Invalid disease class.")

    # Convert clinical features into binary values.
    # 0 = absent, 1 = present.
    df[FEATURES] = (df[FEATURES] > 0).astype(int)

    # Convert the disease label into a binary target.
    # 1 = psoriasis, 0 = other condition.
    df[TARGET] = (df["disease"] == 1).astype(int)

    df = df.drop(columns="disease")

    return df


def split_dataset(df):
    rng = np.random.default_rng(RANDOM_STATE)

    test_size = int(np.ceil(len(df) * 0.2))

    # Separate patient records by target class.
    positive = df[df[TARGET] == 1]
    negative = df[df[TARGET] == 0]

    # Allocate test records proportionally to each class.
    n_positive = round(test_size * len(positive) / len(df))
    n_negative = test_size - n_positive

    # Shuffle the indices of each class independently.
    positive_indices = rng.permutation(positive.index)
    negative_indices = rng.permutation(negative.index)

    # Select testing records.
    test_indices = np.concatenate([
        positive_indices[:n_positive],
        negative_indices[:n_negative],
    ])

    # Select training records.
    train_indices = np.concatenate([
        positive_indices[n_positive:],
        negative_indices[n_negative:],
    ])

    # Combine and shuffle the two classes in each split.
    train = df.loc[rng.permutation(train_indices)]
    test = df.loc[rng.permutation(test_indices)]

    return train, test


def main():
    raw = load_dataset()
    processed = preprocess_data(raw)
    train, test = split_dataset(processed)

    # Create the processed directory if it does not exist.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Save the generated datasets.
    processed.to_csv(
        PROCESSED_DIR / "dermatology_processed.csv",
        index=False
    )

    train.to_csv(
        PROCESSED_DIR / "train.csv",
        index=False
    )

    test.to_csv(
        PROCESSED_DIR / "test.csv",
        index=False
    )

    # Display dataset dimensions.
    print(f"Raw dataset: {raw.shape}")
    print(f"Processed dataset: {processed.shape}")
    print(f"Training dataset: {train.shape}")
    print(f"Testing dataset: {test.shape}")

    print("\nTarget distribution (0 = other condition, 1 = psoriasis):")
    print(processed[TARGET].value_counts().sort_index())

    print("\nTraining target distribution:")
    print(train[TARGET].value_counts().sort_index())

    print("\nTesting target distribution:")
    print(test[TARGET].value_counts().sort_index())

    print(f"\nFiles saved to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
