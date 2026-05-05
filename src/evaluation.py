"""
evaluation.py
-------------
"Evaluates" the clustering by:

1.  Computing standard unsupervised metrics on the chosen K:
      - Inertia (within-cluster sum of squares — lower is tighter)
      - Silhouette score (between -1 and +1, higher = better separated)
      - Davies-Bouldin index (lower = better)
2.  Profiling each cluster: mean Age, Income, Spending Score, Gender mix,
    and number of customers.
3.  Saving the clustered DataFrame as `clustered_data.csv`.
4.  Producing a plain-English label for each cluster ("Affluent
    spenders", "Careful high earners", etc.) by inspecting the
    profile.

Outputs land under outputs/results/.
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score

RESULTS_DIR = os.path.join("outputs", "results")
METRICS_PATH = os.path.join(RESULTS_DIR, "metrics.txt")
CLUSTERED_PATH = os.path.join(RESULTS_DIR, "clustered_data.csv")


def _ensure_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate(model, X, labels, df_clean: pd.DataFrame) -> dict:
    """Compute clustering metrics and per-cluster profiles."""
    inertia = float(model.inertia_)
    silhouette = float(silhouette_score(X, labels))
    davies = float(davies_bouldin_score(X, labels))

    df_with_clusters = df_clean.copy()
    df_with_clusters["cluster"] = labels

    profiles = (
        df_with_clusters.groupby("cluster").agg(
            n_customers=("Age", "size"),
            avg_age=("Age", "mean"),
            avg_income_k=("Annual Income (k$)", "mean"),
            avg_spending=("Spending Score (1-100)", "mean"),
            pct_male=("is_male", "mean"),
        )
        .round(2)
        .sort_values("avg_spending", ascending=False)
    )

    return {
        "inertia": inertia,
        "silhouette": silhouette,
        "davies_bouldin": davies,
        "df_clustered": df_with_clusters,
        "profiles": profiles,
    }


def label_cluster(row: pd.Series) -> str:
    """Heuristic plain-English label for a cluster's profile row."""
    income = row["avg_income_k"]
    spending = row["avg_spending"]
    age = row["avg_age"]

    if income >= 70 and spending >= 60:
        base = "Affluent spenders (mall's most valuable segment)"
    elif income >= 70 and spending < 40:
        base = "Affluent but careful (high earners, low spending)"
    elif income < 40 and spending >= 60:
        base = "Low-income high-spenders (likely young, trend-driven)"
    elif income < 40 and spending < 40:
        base = "Low-income low-spenders (least mall-engaged)"
    else:
        base = "Average shoppers (middle income, middle spending)"

    if age < 30:
        return base + " — skewed young"
    if age > 50:
        return base + " — skewed older"
    return base


def save_metrics(metrics: dict, k: int, ks_inertias) -> str:
    _ensure_dir()
    profiles = metrics["profiles"]

    lines = []
    lines.append("MALL CUSTOMER SEGMENTATION — CLUSTERING EVALUATION")
    lines.append("=" * 60)
    lines.append("")
    lines.append("Algorithm : KMeans(n_clusters="
                 f"{k}, n_init=10, random_state=42)")
    lines.append(f"Features  : Age, Annual Income (k$), "
                 "Spending Score (1-100)  (standardised)")
    lines.append(f"Task      : Unsupervised clustering — find segments")
    lines.append("")
    lines.append("HEADLINE METRICS")
    lines.append("-" * 60)
    lines.append(f"Inertia (lower=tighter clusters) : {metrics['inertia']:.2f}")
    lines.append(f"Silhouette score (range -1..+1)  : "
                 f"{metrics['silhouette']:.4f}")
    lines.append(f"Davies-Bouldin (lower=better)    : "
                 f"{metrics['davies_bouldin']:.4f}")
    lines.append("")

    lines.append("ELBOW SWEEP — INERTIA vs K")
    lines.append("-" * 60)
    ks, inertias = ks_inertias
    for kk, inertia in zip(ks, inertias):
        lines.append(f"  K={kk:2d}  inertia={inertia:8.2f}")
    lines.append(f"Selected K = {k} (elbow).")
    lines.append("")

    lines.append("PER-CLUSTER PROFILES (sorted by avg spending desc)")
    lines.append("-" * 60)
    for cluster_id, row in profiles.iterrows():
        label = label_cluster(row)
        lines.append(f"Cluster {cluster_id}  ({int(row['n_customers'])} customers)")
        lines.append(f"  Avg Age      : {row['avg_age']:.1f}")
        lines.append(f"  Avg Income   : ${row['avg_income_k']:.1f}k")
        lines.append(f"  Avg Spending : {row['avg_spending']:.1f}")
        lines.append(f"  % Male       : {row['pct_male']*100:.0f}%")
        lines.append(f"  -> {label}")
        lines.append("")

    lines.append("PLAIN-ENGLISH INTERPRETATION")
    lines.append("-" * 60)
    lines.append(
        f"K-Means with K={k} produces {k} customer segments that the "
        "mall's marketing team can target separately. The silhouette "
        f"score of {metrics['silhouette']:.3f} (where 0 means ambiguous "
        "and +1 means perfectly tight, well-separated clusters) is "
        "what we'd expect for this dataset — the income/spending "
        "scatter is naturally divided into distinguishable blobs but "
        "the boundaries between them are soft."
    )
    lines.append("")
    lines.append(
        "WHAT THE CLUSTERS MEAN: typically the segments fall into "
        "patterns like 'affluent spenders', 'affluent but careful', "
        "'low-income high-spenders' (young, trend-driven), "
        "'low-income low-spenders' (least mall-engaged), and an "
        "'average shoppers' middle group. Exact composition depends "
        "on the random state but the structure is stable."
    )
    lines.append("")
    lines.append(
        "WHAT COULD IMPROVE IT: try DBSCAN or Gaussian Mixture Models "
        "for non-spherical or unequal-size clusters; add more features "
        "(visit frequency, basket size, time-of-day) for richer "
        "segments; and re-run with bootstrap resampling to check the "
        "stability of cluster assignments before committing marketing "
        "budget to them."
    )
    lines.append("")

    with open(METRICS_PATH, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved metrics to {METRICS_PATH}")
    return METRICS_PATH


def save_clustered_data(metrics: dict) -> str:
    _ensure_dir()
    metrics["df_clustered"].to_csv(CLUSTERED_PATH, index=False)
    print(f"Saved clustered data to {CLUSTERED_PATH}")
    return CLUSTERED_PATH


def print_summary(metrics: dict) -> None:
    print()
    print("=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Inertia        : {metrics['inertia']:.2f}")
    print(f"Silhouette     : {metrics['silhouette']:.4f}")
    print(f"Davies-Bouldin : {metrics['davies_bouldin']:.4f}")
    print()
    print("Per-cluster profiles:")
    print(metrics["profiles"])
    print()
