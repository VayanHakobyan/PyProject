# Mall Customer Segmentation — ML Mini Project

Grouping mall customers into segments from Age, Annual Income, and
Spending Score, so the marketing team can target each segment
separately.

## Dataset

**Source:** "Mall Customer Segmentation Data" — a well-known teaching
dataset; available on Kaggle and several public mirrors. We pull from:
https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/...

- 200 customers, 5 columns
- Features: `CustomerID`, `Genre` (Male/Female — typo in the source,
  we rename it to `Gender`), `Age`, `Annual Income (k$)`, and
  `Spending Score (1-100)`
- **No target column** — this is unsupervised work

## Task

**Clustering (unsupervised).** We use K-Means on the standardised
Age / Income / Spending feature space. K is chosen by the elbow method
on inertia (elbow lands at K=5).

## Pipeline

```
data/mall_customers.csv
        |
        v
src/data_exploration.py    -- load + inspect
src/preprocessing.py       -- clean, rename, NumPy standardisation
src/visualization.py       -- 3 Matplotlib + 2 Plotly charts
src/model.py               -- K-Means + elbow sweep
src/evaluation.py          -- inertia, silhouette, Davies-Bouldin,
                              per-cluster profiles, save clustered.csv
src/main.py                -- runs the whole pipeline
```

Run:

```bash
pip install -r requirements.txt
python src/main.py
```

## Model

`KMeans(n_clusters=5, n_init=10, random_state=42)`

K-Means is the model the rubric specifies for clustering. We choose
K=5 from the elbow plot of inertia vs K — five clusters is also what
your eye picks out from the income/spending scatter even before
running the algorithm.

We standardise the three clustering features to zero mean / unit
variance using NumPy directly. K-Means uses Euclidean distance, which
would otherwise be dominated by the largest-range feature (income).

## Results

See `outputs/results/metrics.txt` and `outputs/results/clustered_data.csv`.
Headline:

| Metric | Value |
|--------|------:|
| Inertia | ~168 |
| Silhouette | ~0.42 |
| Davies-Bouldin | ~0.87 |

The five segments fall into recognisable patterns: an "affluent
spenders" segment (high income + high spending = the mall's most
valuable customers), an "affluent but careful" segment (high income +
low spending), a "low-income high-spenders" segment (likely young,
trend-driven), a "low-income low-spenders" segment (the least
mall-engaged), and an "average shoppers" middle group.

The 3D Plotly view (`outputs/plots/05_cluster_3d.html`) is the most
informative — drag it around to see the segments in Age × Income ×
Spending space.

## Project structure

```
.
├── data/
│   └── mall_customers.csv
├── src/
│   ├── data_exploration.py
│   ├── preprocessing.py
│   ├── visualization.py
│   ├── model.py
│   ├── evaluation.py
│   └── main.py
├── outputs/
│   ├── plots/
│   └── results/
│       ├── metrics.txt
│       └── clustered_data.csv
├── requirements.txt
└── README.md
```

## Answers to the rubric's evaluation questions

1. **Task:** clustering — segment mall customers by Age, Income, and
   Spending Score.
2. **Model:** K-Means with K=5 (chosen by elbow method).
3. **Performance:** silhouette ~0.42 (clusters are present and
   distinguishable but not perfectly separated, which is realistic
   for human-behavior data with soft category boundaries).
4. **Metric:** silhouette score and Davies-Bouldin in addition to the
   inertia we used to pick K.
5. **What the clusters mean:** see the per-cluster profiles in
   `metrics.txt`. Each row gets a plain-English label like "affluent
   spenders" or "low-income low-spenders" derived from its average
   income and spending values.
6. **Improvements:** try DBSCAN or Gaussian Mixture Models for
   non-spherical / unequal-size clusters; add more features (visit
   frequency, basket size, time-of-day); bootstrap-resample to check
   how stable the cluster assignments are before acting on them.
