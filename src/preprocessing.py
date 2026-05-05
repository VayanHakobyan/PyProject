"""
preprocessing.py
----------------
Cleans the Mall Customers dataset and prepares the feature matrix X
for K-Means clustering.

PREPROCESSING STEPS
-------------------
1.  Drop "CustomerID" — it is just a row identifier, no information.   (drop)
2.  Rename "Genre" -> "Gender" (the source CSV has an English typo).   (rename)
3.  Drop duplicate rows.                                               (cleaning)
4.  Filter out any rows with non-positive Age or Income (defensive).   (filter)
5.  Sort by Age (arbitrary but deterministic).                         (sort)
6.  Encode Gender as a 0/1 column ("is_male").                         (encode)
7.  Engineer a new column "spend_per_income" =
    Spending Score / max(1, Annual Income (k$)).                       (new col)
8.  NumPy task: print min/mean/max of the numeric features.            (np)
9.  NumPy task: compute pairwise correlations of the numeric features. (np)
10. NumPy task: standardise numeric features to zero mean / unit var
    using NumPy directly (not StandardScaler) so each feature
    contributes equally to Euclidean distance.                         (np)
11. NumPy task: clip the engineered "spend_per_income" feature at
    its 99th percentile to suppress one extreme outlier.               (np)
12. Choose the feature subset for clustering (Age, Annual Income,
    Spending Score). This is the classic 3D segmentation problem.      (split features)

CLUSTERING NOTE
---------------
K-Means uses Euclidean distance, which is scale-sensitive: without
standardising, a feature ranging 0..150 (income) would dominate one
ranging 1..100 (spending score) which would dominate one ranging 18..70
(age). We standardise BEFORE fitting K-Means so every dimension has the
same weight in the distance metric.
"""

import numpy as np
import pandas as pd

RANDOM_STATE = 42

# Features used for clustering (the classic 3D segmentation).
CLUSTER_COLS = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unused cols, rename, drop duplicates, filter, encode, engineer."""

    # 1. Drop ID
    if "CustomerID" in df.columns:
        df = df.drop(columns=["CustomerID"])

    # 2. Rename misspelt column
    if "Genre" in df.columns:
        df = df.rename(columns={"Genre": "Gender"})
        print("Renamed 'Genre' -> 'Gender'.")

    # 3. Drop duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Dropped {before - len(df)} duplicate rows.")

    # 4. Filter out impossible values
    before = len(df)
    df = df[(df["Age"] > 0) & (df["Annual Income (k$)"] >= 0)].reset_index(
        drop=True
    )
    print(f"Filtered out {before - len(df)} rows with non-positive Age/Income.")

    # 5. Sort by Age for inspection (arbitrary but deterministic)
    df = df.sort_values("Age").reset_index(drop=True)

    # 6. Encode Gender -> is_male
    df["is_male"] = (df["Gender"] == "Male").astype(int)

    # 7. Engineer spend_per_income
    df["spend_per_income"] = df["Spending Score (1-100)"] / np.maximum(
        df["Annual Income (k$)"].values, 1.0
    )

    return df


def numpy_feature_treatment(df: pd.DataFrame):
    """NumPy: stats, correlation, clipping, standardisation."""
    df = df.copy()

    # NumPy task #1 — basic stats
    arr = df[CLUSTER_COLS].values.astype(float)
    print("\nClustering features stats (raw):")
    print(f"  min  = {arr.min(axis=0)}")
    print(f"  mean = {arr.mean(axis=0).round(2)}")
    print(f"  max  = {arr.max(axis=0)}")

    # NumPy task #2 — pairwise correlations (3x3 matrix)
    corr = np.corrcoef(arr.T)
    print("\nFeature correlation matrix (Age, Income, Spending):")
    for row, name in zip(corr, CLUSTER_COLS):
        print(f"  {name:25s} {row.round(3)}")

    # NumPy task #3 — clip the engineered ratio's outliers (in-place on df)
    cap = np.percentile(df["spend_per_income"].values, 99)
    df["spend_per_income"] = np.clip(
        df["spend_per_income"].values, a_min=0, a_max=cap
    )

    # NumPy task #4 — standardise the clustering features manually.
    # K-Means needs equal scaling for fair Euclidean distance.
    means = arr.mean(axis=0)
    stds = arr.std(axis=0)
    arr_std = (arr - means) / stds
    print("\nAfter manual standardisation (NumPy):")
    print(f"  mean = {arr_std.mean(axis=0).round(3)}  (should be ~0)")
    print(f"  std  = {arr_std.std(axis=0).round(3)}  (should be ~1)")

    # Stash the standardised array on the df for the next step.
    return df, arr_std, means, stds


def build_feature_matrix(df: pd.DataFrame):
    """Return X (numpy), the column names, and the cleaned dataframe."""
    df, X, means, stds = numpy_feature_treatment(df)
    print(f"\nFinal feature matrix X shape: {X.shape}")
    print(f"Feature columns used: {CLUSTER_COLS}")
    return X, CLUSTER_COLS, df, means, stds


def run_preprocessing(df: pd.DataFrame):
    df = clean_dataframe(df)
    X, feature_names, df_clean, means, stds = build_feature_matrix(df)
    return {
        "X": X,
        "feature_names": feature_names,
        "df_clean": df_clean,
        "scaler_mean": means,
        "scaler_std": stds,
    }


if __name__ == "__main__":
    from data_exploration import load_data
    df = load_data()
    run_preprocessing(df)
