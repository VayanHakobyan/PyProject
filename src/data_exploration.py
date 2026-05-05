"""
data_exploration.py
-------------------
Loads the Mall Customers segmentation dataset and prints exploratory
information.

DATASET SOURCE
--------------
"Mall Customer Segmentation Data" — a well-known teaching dataset for
unsupervised learning. It originated as a sample dataset used in the
"Machine Learning A-Z" course and has been mirrored on Kaggle and
several public GitHub repositories. We use a public mirror:
https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/...

WHAT THE DATA IS
----------------
A made-up but plausible record of 200 customers of a shopping mall.
For each customer we have:

  CustomerID                  - unique id (we drop it before modeling)
  Genre                       - "Male" or "Female"  (column is misspelled
                                in the source CSV; we rename to "Gender")
  Age                         - in years
  Annual Income (k$)          - thousands of US dollars per year
  Spending Score (1-100)      - a mall-internal score that summarises a
                                customer's purchase behaviour and loyalty
                                (higher = the mall sees them as more
                                valuable). It is NOT a target — it's just
                                another feature.

There is no label column — the task is to *find* customer segments,
not to predict a known one.

TASK TYPE
---------
Clustering (unsupervised). We want to group customers into segments
based on Age, Annual Income, and Spending Score so that the marketing
team can design targeted campaigns: high-spender VIPs, careful
high-earners, young trendsetters with limited budget, etc.

We use K-Means and pick K with the elbow method on inertia (within-
cluster sum of squares).
"""

import os
import pandas as pd

DATA_PATH = os.path.join("data", "mall_customers.csv")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the dataset from CSV."""
    df = pd.read_csv(path)
    return df


def explore(df: pd.DataFrame) -> None:
    print("=" * 70)
    print("FIRST 5 ROWS")
    print("=" * 70)
    print(df.head())
    print()

    print("=" * 70)
    print("DATAFRAME INFO")
    print("=" * 70)
    df.info()
    print()

    print("=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(df.describe())
    print()

    print("=" * 70)
    print("MISSING VALUES PER COLUMN")
    print("=" * 70)
    print(df.isnull().sum())
    print(f"\nTotal missing cells: {df.isnull().sum().sum()}")
    print()

    # groupby — average spending score per gender (the typo'd column)
    gender_col = "Genre" if "Genre" in df.columns else "Gender"

    print("=" * 70)
    print(f"AVERAGE SPENDING SCORE BY {gender_col.upper()} (groupby)")
    print("=" * 70)
    avg = df.groupby(gender_col)[["Age",
                                  "Annual Income (k$)",
                                  "Spending Score (1-100)"]].mean().round(2)
    print(avg)
    print()


if __name__ == "__main__":
    df = load_data()
    explore(df)
