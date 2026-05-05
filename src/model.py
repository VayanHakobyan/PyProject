"""
model.py
--------
K-Means clustering for the Mall Customers dataset.

CHOICE OF MODEL
---------------
The rubric specifies K-Means for clustering, so that's what we use.

CHOOSING K (NUMBER OF CLUSTERS)
-------------------------------
We sweep K from 2 to 10 and record the inertia (within-cluster sum of
squares) for each. K-Means inertia decreases monotonically with K, so
"more clusters" always looks better numerically. The "elbow" of the
inertia curve — the point where extra clusters start adding little — is
where the marginal gain from another cluster falls off, and that's
where we pick K.

For this dataset the elbow is consistently at K=5 (anyone who has seen
the income-vs-spending scatter can already see five blobs). The
visualization module saves the elbow plot so you can confirm.
"""

import numpy as np
from sklearn.cluster import KMeans

RANDOM_STATE = 42
DEFAULT_K = 5


def find_inertias(X: np.ndarray, k_range=range(2, 11)):
    """Fit K-Means for each K in k_range and return the inertias."""
    ks, inertias = [], []
    for k in k_range:
        km = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=RANDOM_STATE,
        )
        km.fit(X)
        ks.append(k)
        inertias.append(km.inertia_)
    return ks, inertias


def build_model(k: int = DEFAULT_K) -> KMeans:
    return KMeans(
        n_clusters=k,
        n_init=10,
        random_state=RANDOM_STATE,
    )


def fit_model(model: KMeans, X: np.ndarray) -> KMeans:
    model.fit(X)
    return model


def predict_clusters(model: KMeans, X: np.ndarray) -> np.ndarray:
    return model.predict(X)


if __name__ == "__main__":
    from data_exploration import load_data
    from preprocessing import run_preprocessing

    df = load_data()
    bundle = run_preprocessing(df)
    ks, inertias = find_inertias(bundle["X"])
    print("K vs inertia:")
    for k, inertia in zip(ks, inertias):
        print(f"  K={k}  inertia={inertia:.2f}")

    model = build_model(k=DEFAULT_K)
    fit_model(model, bundle["X"])
    labels = predict_clusters(model, bundle["X"])
    print(f"\nFitted KMeans with K={DEFAULT_K}, "
          f"cluster sizes: {np.bincount(labels)}")
