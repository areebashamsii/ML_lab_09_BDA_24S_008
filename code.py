# Task 1: Load Dataset & Explore Data

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("Mall_Customers.csv")

print(df.head())
print(df.shape)
print(df.isnull().sum())
print(df.describe())
print(df.info())

# Task 2: Data Preprocessing & Compare Clusters

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

cols = ["Annual Income (k$)", "Spending Score (1-100)"]

X = df[cols]

versions = {
    "raw": X.values,
    "scaled": StandardScaler().fit_transform(X),
    "log+scaled": StandardScaler().fit_transform(np.log1p(X))
}

for name, A in versions.items():
    km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(A)
    sizes = sorted(np.bincount(km.labels_).tolist(), reverse=True)
    print(f"{name} sizes={sizes} silhouette={silhouette_score(A, km.labels_):.3f}")

Xl = versions["scaled"]

# Task 3: Visualize Data & Skewness

print(df[cols].skew().round(2))

plt.figure(figsize=(6, 4))
plt.hist(df["Annual Income (k$)"], bins=20)
plt.title("Annual Income Distribution")
plt.xlabel("Annual Income")
plt.ylabel("Customers")
plt.show()

plt.figure(figsize=(6, 4))
plt.hist(np.log1p(df["Annual Income (k$)"]), bins=20)
plt.title("Log Annual Income Distribution")
plt.xlabel("Log Annual Income")
plt.ylabel("Customers")
plt.show()

# Task 4: K-Means from Scratch

def my_kmeans(X, k, seed, iters=100):
    rng = np.random.RandomState(seed)
    C = X[rng.choice(len(X), k, replace=False)]

    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)

        newC = np.array([
            X[labels == j].mean(axis=0) if (labels == j).any() else C[j]
            for j in range(k)
        ])

        if np.allclose(newC, C):
            break

        C = newC

    return labels, C, ((X - C[labels]) ** 2).sum()


mine = sorted(
    {round(float(my_kmeans(Xl, 3, s)[2]), 1) for s in range(10)}
)

print("My K-Means, 10 random starts:", mine)

best = KMeans(n_clusters=3, n_init=10, random_state=42).fit(Xl)

print("Sklearn inertia:", round(best.inertia_, 1))

# Task 5: Elbow Method & Silhouette Score

ks = range(2, 9)
inertia = []
sil = []

for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xl)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(Xl, km.labels_))

    print(f"K={k}, Inertia={km.inertia_:.2f}, Silhouette={sil[-1]:.3f}")

plt.figure(figsize=(6, 4))
plt.plot(list(ks), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(list(ks), sil, marker="o")
plt.title("Silhouette Score")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.show()

# Task 6: Cluster Stability (Seed & Bootstrap ARI)

from sklearn.metrics import adjusted_rand_score

rng = np.random.RandomState(0)

for k in [4, 5]:
    labs = [
        KMeans(n_clusters=k, n_init=10, random_state=s).fit(Xl).labels_
        for s in range(10)
    ]

    seed_ari = min(
        adjusted_rand_score(labs[0], l) for l in labs[1:]
    )

    ref = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xl)
    boot = []

    for b in range(20):
        idx = rng.choice(len(Xl), len(Xl), replace=True)
        m = KMeans(n_clusters=k, n_init=10, random_state=b).fit(Xl[idx])
        boot.append(adjusted_rand_score(ref.labels_, m.predict(Xl)))

    print(
        f"K={k}, Seed ARI={seed_ari:.3f}, "
        f"Bootstrap Mean={np.mean(boot):.3f}, "
        f"Bootstrap Min={np.min(boot):.3f}"
    )

    # Task 7: Profile & Name the Segments

km = KMeans(n_clusters=5, n_init=10, random_state=42).fit(Xl)

df["Cluster"] = km.labels_

print(df["Cluster"].value_counts().sort_index())

print(df.groupby("Cluster")[cols].median().round(1))

print(df.groupby("Cluster")[cols].mean().round(1))

# Task 7: PCA Visualization

from sklearn.decomposition import PCA

pca = PCA(n_components=2).fit(Xl)
Z = pca.transform(Xl)

print("Variance explained:", pca.explained_variance_ratio_.round(3))
print("Total variance:", pca.explained_variance_ratio_.sum().round(3))

plt.figure(figsize=(7, 5))

for c in range(5):
    m = df["Cluster"] == c
    plt.scatter(Z[m, 0], Z[m, 1], label=f"Cluster {c}")

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Mall Customer Segments")
plt.legend()
plt.show()

# Task 8: Explain Clusters with Decision Tree

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import cross_val_score

tree = DecisionTreeClassifier(max_depth=3, random_state=42)

scores = cross_val_score(tree, Xl, df["Cluster"], cv=5)

print("Tree CV Accuracy:", scores.mean().round(3))

tree.fit(Xl, df["Cluster"])

print(export_text(tree, feature_names=cols))

# Task 9: Test Adding Age

cols_age = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]

X_age = df[cols_age]

X_age_scaled = StandardScaler().fit_transform(X_age)

for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_age_scaled)
    score = silhouette_score(X_age_scaled, km.labels_)
    print(f"K={k}, Silhouette={score:.3f}")

    # Task 10: Business Playbook

profile = df.groupby("Cluster")[cols].mean().round(2)

for cluster in profile.index:
    income = profile.loc[cluster, "Annual Income (k$)"]
    score = profile.loc[cluster, "Spending Score (1-100)"]

    print(f"\nCluster {cluster}")
    print(f"Average Income: {income}")
    print(f"Average Spending Score: {score}")

    if score >= 60:
        print("Action: Offer premium products and loyalty rewards")
        print("Metric: Repeat purchase rate")
        print("Risk: Discounts may reduce profit unnecessarily")

    elif score <= 40:
        print("Action: Offer targeted discounts and budget-friendly products")
        print("Metric: Conversion rate")
        print("Risk: Customers may only buy during discounts")

    else:
        print("Action: Offer personalized promotions")
        print("Metric: Average purchase value")
        print("Risk: Customers may not respond to promotions")

        # Task 11: Compare Clustering Algorithms

from sklearn.cluster import AgglomerativeClustering

km = KMeans(n_clusters=5, n_init=10, random_state=42).fit(Xl)

agg = AgglomerativeClustering(n_clusters=5).fit(Xl)

print("ARI:", adjusted_rand_score(km.labels_, agg.labels_))

# Task 12: Find Outliers Using DBSCAN

from sklearn.cluster import DBSCAN

db = DBSCAN(eps=0.3, min_samples=5).fit(Xl)

print("Cluster Labels:", np.unique(db.labels_))
print("Noise Customers:", (db.labels_ == -1).sum())

outliers = df[db.labels_ == -1]

print(outliers.head())