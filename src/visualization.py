"""
visualization.py
----------------
Saves 3 Matplotlib (PNG) and 2 Plotly (HTML) plots illustrating the
Mall Customers dataset and the clustering structure.

Two of the plots are produced AFTER clustering, so this module exposes
both pre-clustering helpers (called from main.py before training) and
post-clustering helpers (called after).
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px

PLOTS_DIR = os.path.join("outputs", "plots")


def _ensure_dir():
    os.makedirs(PLOTS_DIR, exist_ok=True)


# ----------------------------------------------------------------------
#  Matplotlib — pre-clustering
# ----------------------------------------------------------------------

def plot_age_histogram(df: pd.DataFrame) -> str:
    """Histogram of customer ages — required: histogram."""
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["Age"].values, bins=20, color="#0ea5e9", edgecolor="white")
    ax.set_title("Distribution of Customer Ages")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Number of customers")
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "01_age_histogram.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_income_vs_spending(df: pd.DataFrame) -> str:
    """
    Scatter plot of income vs spending score — directly explains the
    clustering problem because the eye can already see ~5 groups in
    this 2D view.
    """
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        df["Annual Income (k$)"], df["Spending Score (1-100)"],
        s=40, alpha=0.7, color="#7c3aed",
    )
    ax.set_title("Annual Income vs Spending Score (raw, before clustering)")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "02_income_vs_spending.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
#  Matplotlib — post-clustering
# ----------------------------------------------------------------------

def plot_elbow(ks, inertias) -> str:
    """Elbow plot used to choose K — required: line plot variant."""
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, inertias, marker="o", color="#dc2626", linewidth=2)
    ax.set_title("Elbow Method — Inertia vs Number of Clusters")
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Inertia (within-cluster sum of squares)")
    ax.set_xticks(ks)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "03_elbow_inertia.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
#  Plotly
# ----------------------------------------------------------------------

def plotly_cluster_scatter(df_clustered: pd.DataFrame) -> str:
    """Interactive 2D scatter of the clusters in income/spending space."""
    _ensure_dir()
    df_plot = df_clustered.copy()
    df_plot["Cluster"] = df_plot["cluster"].astype(str)
    fig = px.scatter(
        df_plot,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color="Cluster",
        hover_data=["Age", "Gender"],
        title="Customer Segments in Income / Spending Space",
        opacity=0.85,
    )
    fig.update_traces(marker=dict(size=10))
    out = os.path.join(PLOTS_DIR, "04_cluster_scatter.html")
    fig.write_html(out, include_plotlyjs="cdn")
    return out


def plotly_cluster_3d(df_clustered: pd.DataFrame) -> str:
    """Interactive 3D view — Age, Income, Spending Score."""
    _ensure_dir()
    df_plot = df_clustered.copy()
    df_plot["Cluster"] = df_plot["cluster"].astype(str)
    fig = px.scatter_3d(
        df_plot,
        x="Age",
        y="Annual Income (k$)",
        z="Spending Score (1-100)",
        color="Cluster",
        hover_data=["Gender"],
        title="Customer Segments in 3D — Age x Income x Spending Score",
        opacity=0.85,
    )
    fig.update_traces(marker=dict(size=4))
    out = os.path.join(PLOTS_DIR, "05_cluster_3d.html")
    fig.write_html(out, include_plotlyjs="cdn")
    return out


# ----------------------------------------------------------------------
#  Drivers used by main.py
# ----------------------------------------------------------------------

def make_pre_cluster_plots(df: pd.DataFrame) -> list:
    paths = [
        plot_age_histogram(df),
        plot_income_vs_spending(df),
    ]
    print("Saved pre-cluster plots:")
    for p in paths:
        print(f"  - {p}")
    return paths


def make_post_cluster_plots(df_clustered: pd.DataFrame, ks, inertias) -> list:
    paths = [
        plot_elbow(ks, inertias),
        plotly_cluster_scatter(df_clustered),
        plotly_cluster_3d(df_clustered),
    ]
    print("Saved post-cluster plots:")
    for p in paths:
        print(f"  - {p}")
    return paths


if __name__ == "__main__":
    from data_exploration import load_data
    make_pre_cluster_plots(load_data())
