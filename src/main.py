"""
main.py
-------
Runs the full Mall Customers clustering pipeline.

Usage (from the project root):
    python src/main.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_exploration import load_data, explore
from preprocessing import run_preprocessing
from visualization import make_pre_cluster_plots, make_post_cluster_plots
from model import find_inertias, build_model, fit_model, predict_clusters, DEFAULT_K
from evaluation import evaluate, save_metrics, save_clustered_data, print_summary


def main():
    print("\n" + "#" * 70)
    print("# STEP 1 — LOAD DATASET")
    print("#" * 70)
    df_raw = load_data()
    print(f"Loaded {len(df_raw):,} rows and {df_raw.shape[1]} columns.")

    print("\n" + "#" * 70)
    print("# STEP 2 — EXPLORE")
    print("#" * 70)
    explore(df_raw)

    print("\n" + "#" * 70)
    print("# STEP 3 — VISUALIZE (raw data)")
    print("#" * 70)
    make_pre_cluster_plots(df_raw)

    print("\n" + "#" * 70)
    print("# STEP 4 — PREPROCESS")
    print("#" * 70)
    bundle = run_preprocessing(df_raw)

    print("\n" + "#" * 70)
    print("# STEP 5 — ELBOW SWEEP + FIT KMEANS")
    print("#" * 70)
    ks, inertias = find_inertias(bundle["X"])
    print("K vs inertia:")
    for k, inertia in zip(ks, inertias):
        print(f"  K={k}  inertia={inertia:.2f}")

    k = DEFAULT_K
    model = build_model(k=k)
    fit_model(model, bundle["X"])
    labels = predict_clusters(model, bundle["X"])
    print(f"\nFitted K-Means with K={k}.")

    print("\n" + "#" * 70)
    print("# STEP 6 — EVALUATE + PROFILE CLUSTERS")
    print("#" * 70)
    metrics = evaluate(model, bundle["X"], labels, bundle["df_clean"])
    print_summary(metrics)

    print("\n" + "#" * 70)
    print("# STEP 7 — POST-CLUSTER VISUALS + SAVE OUTPUTS")
    print("#" * 70)
    make_post_cluster_plots(metrics["df_clustered"], ks, inertias)
    save_metrics(metrics, k=k, ks_inertias=(ks, inertias))
    save_clustered_data(metrics)

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
