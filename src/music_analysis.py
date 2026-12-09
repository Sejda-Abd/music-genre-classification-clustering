"""Music Analysis with Supervised and Unsupervised Learning

27-step analysis of Spotify tracks using supervised and unsupervised methods.
"""

from IPython.display import display

# %%
# 1. Software and library versions (for reproducibility)
import sys

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

print("Python:", sys.version)
print("pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("scikit-learn:", sklearn.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Seaborn:", sns.__version__)

RANDOM_STATE = 42  # fixed seed used everywhere


# %%


# 2. Load the dataset
dataset_source = (
    "Modified Spotify Tracks Dataset (spotify.csv, provided by the course). "
    "Based on: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset"
)
print("Dataset source:", dataset_source)

df = pd.read_csv("../data/spotify.csv", sep=";", low_memory=False)

print("Shape (rows, columns):", df.shape)
display(df.head())


# %%


# 3. Inspect column names and data types
df.info()


# %%


# 4. Find values that are not numeric in columns that should be numeric
numeric_cols = [
    "duration_ms", "danceability", "energy", "key", "loudness", "mode",
    "speechiness", "acousticness", "instrumentalness", "liveness",
    "valence", "tempo", "time_signature"
]

for col in numeric_cols:
    converted = pd.to_numeric(df[col], errors="coerce")
    bad = df.loc[converted.isna() & df[col].notna(), col]
    if len(bad) > 0:
        print(f"{col}: {len(bad)} non-numeric values ->", bad.unique()[:10])

print("\nexplicit values:", df["explicit"].unique())


# %%


# 5. Fix decimal-comma values and convert explicit to 0/1
cols_to_fix = ["energy", "acousticness", "instrumentalness", "valence"]

for col in cols_to_fix:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )

df["explicit"] = (
    df["explicit"]
    .astype(str)
    .str.upper()
    .map({"TRUE": 1, "FALSE": 0, "VERDADEIRO": 1, "FALSO": 0})
)

# Check: everything should now be numeric, with no missing values
print(df.dtypes)
print("\nMissing values per column:")
print(df.isna().sum())


# %%


# 6. Missing values (total) and duplicate records
print("Total missing values:", df.isna().sum().sum())

# Exact duplicates: rows identical in ALL columns (including genre)
exact_dups = df.duplicated().sum()
print("Exact duplicate rows:", exact_dups)

# Same audio features but possibly a different genre
feature_cols = [c for c in df.columns if c != "track_genre"]
feature_dups = df.duplicated(subset=feature_cols).sum()
print("Rows with identical features (any genre):", feature_dups)

# How many identical-feature tracks appear in MORE THAN ONE genre?
multi_genre = (
    df.groupby(feature_cols)["track_genre"]
    .nunique()
    .reset_index(name="n_genres")
    .query("n_genres > 1")
)
print("Tracks that appear under more than one genre:", len(multi_genre))


# %%


# 7. Remove exact duplicate records
rows_before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
rows_after = len(df)

print("Rows before:", rows_before)
print("Rows after removing exact duplicates:", rows_after)
print("Rows removed:", rows_before - rows_after)


# %%


# 8. Summary statistics (to spot strange values)
pd.set_option("display.float_format", "{:.3f}".format)
display(df.describe().T)


# %%


# 9. Outlier inspection: boxplots + suspicious values
import os
os.makedirs("../figures", exist_ok=True)

plot_cols = [
    "duration_ms", "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]

fig, axes = plt.subplots(2, 5, figsize=(20, 8))
for ax, col in zip(axes.flat, plot_cols):
    sns.boxplot(y=df[col], ax=ax, color="skyblue")
    ax.set_title(col)
    ax.set_ylabel("")
plt.suptitle("Boxplots of Audio Features (outlier inspection)", fontsize=14)
plt.tight_layout()
plt.savefig("../figures/01_boxplots_outliers.png", dpi=150)
plt.show()

# Values that are musically impossible or suspicious
print("Tracks with tempo = 0:", (df["tempo"] == 0).sum())
print("Tracks with time_signature = 0:", (df["time_signature"] == 0).sum())
print("time_signature values:", sorted(df["time_signature"].unique()))
print("Tracks shorter than 30 s:", (df["duration_ms"] < 30_000).sum())
print("Tracks longer than 10 min:", (df["duration_ms"] > 600_000).sum())


# %%


# 10. Remove musically impossible values (measurement errors)
invalid = (
    (df["tempo"] == 0) |
    (df["time_signature"] == 0) |
    (df["duration_ms"] == 0)
)

print("Rows with impossible values:", invalid.sum())

rows_before = len(df)
df = df[~invalid].reset_index(drop=True)
print("Rows before:", rows_before)
print("Rows after:", len(df))
print("time_signature values now:", sorted(df["time_signature"].unique()))


# %%


# 11. Number of tracks per genre (after cleaning)
genre_counts = df["track_genre"].value_counts()

print("Number of genres:", genre_counts.shape[0])
print("\nLargest genres:")
print(genre_counts.head(20))
print("\nSmallest genres:")
print(genre_counts.tail(10))
print("\nGenres with at least 900 tracks:", (genre_counts >= 900).sum())


# %%


# 12. Genre selection rule:
# A fixed group of 15 broad, well-known genres with different musical
# profiles, chosen from musical knowledge BEFORE any model was trained.
selected_genres = [
    "ambient", "blues", "classical", "country", "disco",
    "edm", "folk", "hip-hop", "jazz", "latin",
    "metal", "pop", "punk", "reggae", "rock"
]

# Check that all genres exist in the dataset
missing = [g for g in selected_genres if g not in df["track_genre"].unique()]
print("Genres not found:", missing)

df_model = df[df["track_genre"].isin(selected_genres)].copy()

print("Selected genres:", df_model["track_genre"].nunique())
print("Total tracks:", len(df_model))
print(df_model["track_genre"].value_counts())


# %%


# 13. Songs with identical features under MORE THAN ONE selected genre
feature_cols = [c for c in df_model.columns if c != "track_genre"]

genres_per_track = df_model.groupby(feature_cols)["track_genre"].transform("nunique")
ambiguous = genres_per_track > 1

print("Rows belonging to songs labelled with 2+ selected genres:", ambiguous.sum())
print("\nWhich genres are involved:")
print(df_model.loc[ambiguous, "track_genre"].value_counts())

# Remove ALL copies of these songs (we cannot know which label is correct)
df_model = df_model[~ambiguous].reset_index(drop=True)

print("\nTracks after removing ambiguous songs:", len(df_model))
print(df_model["track_genre"].value_counts())


# %%


# 13b. Ambiguous duplicates: how many, and what they imply for evaluation
# (uses df = all 114 genres after exact-duplicate and invalid-value removal)
all_features = [c for c in df.columns if c != "track_genre"]

def ambiguity_summary(data):
    groups = data.groupby(all_features)["track_genre"]
    n_genres = groups.transform("nunique")
    # Best possible accuracy for ANY classifier that only sees the features:
    # inside a group of identical feature vectors it can predict only one label.
    max_count = data.groupby(all_features + ["track_genre"]).size().groupby(level=all_features).max()
    return {
        "rows": len(data),
        "feature vectors with 2+ genres": int((groups.nunique() > 1).sum()),
        "rows in those vectors": int((n_genres > 1).sum()),
        "accuracy ceiling": round(max_count.sum() / len(data), 4),
    }

df_selected_raw = df[df["track_genre"].isin(selected_genres)]
ambiguity_df = pd.DataFrame({
    "all 114 genres (clustering data)": ambiguity_summary(df),
    "15 selected genres, before step 13": ambiguity_summary(df_selected_raw),
    "15 selected genres, after step 13": ambiguity_summary(df_model),
}).T
display(ambiguity_df)


# %%


# 14. Class imbalance check
genre_counts = df_model["track_genre"].value_counts().sort_values()
genre_proportions = df_model["track_genre"].value_counts(normalize=True).sort_values()

summary = pd.DataFrame({"tracks": genre_counts, "proportion": genre_proportions.round(3)})
print(summary)

print("\nSmallest class:", genre_counts.idxmin(), genre_counts.min())
print("Largest class:", genre_counts.idxmax(), genre_counts.max())
print("Ratio largest / smallest:", round(genre_counts.max() / genre_counts.min(), 2))

plt.figure(figsize=(10, 6))
genre_counts.plot(kind="barh", color="steelblue")
plt.xlabel("Number of Tracks")
plt.ylabel("Genre")
plt.title("Number of Tracks per Selected Genre (after cleaning)")
plt.tight_layout()
plt.savefig("../figures/02_genre_distribution.png", dpi=150)
plt.show()


# %%


# 15. Input features (X), target (y), and stratified train/test split
from sklearn.model_selection import train_test_split

feature_columns = [
    "duration_ms", "explicit", "danceability", "energy", "key",
    "loudness", "mode", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "time_signature"
]

# Explicit missing-value step on the features and the target used for modelling
# (runs BEFORE the train/test split, so no row with a missing value can reach a model)
rows_before_na = len(df_model)
df_model = df_model.dropna(subset=feature_columns + ["track_genre"])
print("Rows before dropna:", rows_before_na)
print("Rows after dropna: ", len(df_model))
print("Rows dropped (missing values):", rows_before_na - len(df_model))

X = df_model[feature_columns]
y = df_model["track_genre"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training set:", X_train.shape)
print("Test set:", X_test.shape)

split_check = pd.DataFrame({
    "train_%": y_train.value_counts(normalize=True).round(3),
    "test_%": y_test.value_counts(normalize=True).round(3)
})
print(split_check)

# class_weight="balanced": the 15 classes are imbalanced (latin 262 vs ambient 900 tracks,
# ratio 3.44, see step 14). Weights n_samples / (n_classes * n_class) make every genre count
# equally in the loss, which matches our main metric (macro-F1). Evidence: step 16b.
class_weight = "balanced"


# %%


# 15a. Duplicate / leakage check after the split
# Does any test-set feature vector also appear (identically) in the training set?
train_keys = set(map(tuple, X_train.to_numpy()))
test_in_train = sum(tuple(r) in train_keys for r in X_test.to_numpy())
print("Duplicate feature vectors left in df_model:", df_model.duplicated(subset=feature_columns).sum())
print("Test rows whose exact feature vector is also in the training set:", test_in_train)


# %%


# 16. Train and compare the three classifiers
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, classification_report
)

def build_models(class_weight=class_weight):
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight=class_weight,
                                         random_state=RANDOM_STATE))
        ]),
        "Decision Tree": Pipeline([
            ("model", DecisionTreeClassifier(max_depth=5, class_weight=class_weight,
                                             random_state=RANDOM_STATE))
        ]),
        "Linear SVC": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearSVC(class_weight=class_weight, random_state=RANDOM_STATE))
        ])
    }

models = build_models()

results = []
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_train = model.predict(X_train)
    predictions[name] = y_pred

    results.append({
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "macro_precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "train_macro_f1": f1_score(y_train, y_pred_train, average="macro", zero_division=0),
    })

    print(f"\n===== {name} =====")
    print(classification_report(y_test, y_pred, zero_division=0))

results_df = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
display(results_df)


# %%


# 16b. Evidence for class_weight="balanced": same models, same split, with vs without weighting
weight_comparison = []
for cw in [None, "balanced"]:
    for name, model in build_models(cw).items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        weight_comparison.append({
            "model": name,
            "class_weight": "balanced" if cw else "none",
            "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
            "accuracy": accuracy_score(y_test, pred),
            "min_class_recall": recall_score(y_test, pred, average=None, zero_division=0).min(),
        })

weight_comparison_df = pd.DataFrame(weight_comparison).pivot(
    index="model", columns="class_weight", values=["macro_f1", "accuracy", "min_class_recall"]
).round(3)
display(weight_comparison_df)


# %%


# 17. Confusion matrix for each model
from sklearn.metrics import ConfusionMatrixDisplay

genre_labels = sorted(y.unique())

for name, y_pred in predictions.items():
    fig, ax = plt.subplots(figsize=(11, 9))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        labels=genre_labels,
        normalize="true",          # each row sums to 1 (recall per genre)
        values_format=".2f",
        cmap="Blues",
        xticks_rotation=45,
        ax=ax,
        colorbar=False
    )
    ax.set_title(f"Confusion Matrix (normalized by true genre) – {name}")
    plt.tight_layout()
    filename = name.lower().replace(" ", "_")
    plt.savefig(f"../figures/03_confusion_matrix_{filename}.png", dpi=150)
    plt.show()


# %%


# 18. Extension: numeric vs categorical (one-hot) encoding of key and time_signature
categorical_cols = ["key", "time_signature"]

X_onehot = pd.get_dummies(
    df_model[feature_columns],
    columns=categorical_cols,
    prefix=categorical_cols,
    dtype=int
)

# Use EXACTLY the same train/test rows as before (fair comparison)
X_train_oh = X_onehot.loc[X_train.index]
X_test_oh = X_onehot.loc[X_test.index]

print("Number of features — numeric:", X_train.shape[1], "| one-hot:", X_train_oh.shape[1])

comparison = []
for name, model in build_models().items():
    for rep, (Xtr, Xte) in {
        "numeric": (X_train, X_test),
        "one-hot": (X_train_oh, X_test_oh)
    }.items():
        model.fit(Xtr, y_train)
        pred = model.predict(Xte)
        comparison.append({
            "model": name,
            "encoding": rep,
            "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
            "accuracy": accuracy_score(y_test, pred),
        })

comparison_df = pd.DataFrame(comparison).pivot(
    index="model", columns="encoding", values=["macro_f1", "accuracy"]
).round(3)
display(comparison_df)


# %%


# 19. Data for unsupervised learning (genre NOT used as input)
from sklearn.preprocessing import StandardScaler

cluster_features = [
    "duration_ms", "explicit", "danceability", "energy", "key",
    "loudness", "mode", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "time_signature"
]

cluster_df = df.dropna(subset=cluster_features + ["track_genre"]).copy()
X_cluster = cluster_df[cluster_features]

scaler_cluster = StandardScaler()
X_scaled = scaler_cluster.fit_transform(X_cluster)

print("Tracks used for clustering:", X_scaled.shape[0])
print("Features:", X_scaled.shape[1])


# %%


# 20. PCA for 2D visualisation
from sklearn.decomposition import PCA

pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)

print("Explained variance ratio:", pca.explained_variance_ratio_.round(3))
print("Total explained variance:", round(pca.explained_variance_ratio_.sum(), 3))

# Which features drive each component
import os
os.makedirs("../results", exist_ok=True)

loadings = pd.DataFrame(
    pca.components_.T,
    index=cluster_features,
    columns=["PC1", "PC2"]
).round(3)
print(loadings.sort_values("PC1"))
loadings.to_csv("../results/pca_loadings.csv")

plt.figure(figsize=(10, 7))
plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.15, s=4)
plt.xlabel("PC1  (<-  acoustic / calm      |      energetic / loud  ->)")
plt.ylabel("PC2  (v  long / instrumental      |      danceable / vocal  ^)")
plt.title("PCA Representation of Tracks")
plt.tight_layout()
plt.savefig("../figures/04_pca_tracks.png", dpi=150)
plt.show()


# %%


# 21. Test several values of k (elbow method + silhouette score)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

scores = []
for k in range(2, 16):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    km_labels = km.fit_predict(X_scaled)
    sil = silhouette_score(
        X_scaled, km_labels,
        sample_size=10_000,          # silhouette on 100k rows is too slow
        random_state=RANDOM_STATE
    )
    sizes = np.bincount(km_labels)
    scores.append({
        "k": k,
        "inertia": km.inertia_,
        "silhouette": sil,
        "smallest_cluster_%": round(100 * sizes.min() / len(km_labels), 1),
    })
    print(f"k={k} done")

scores_df = pd.DataFrame(scores)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(scores_df["k"], scores_df["inertia"], marker="o")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia")
axes[1].plot(scores_df["k"], scores_df["silhouette"], marker="o", color="darkorange")
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
plt.tight_layout()
plt.savefig("../figures/05_elbow_silhouette.png", dpi=150)
plt.show()

display(scores_df)


# %%


# 22. Final K-Means model with the chosen k
chosen_k = 9

kmeans = KMeans(n_clusters=chosen_k, n_init=10, random_state=RANDOM_STATE)
cluster_df["cluster"] = kmeans.fit_predict(X_scaled)

cluster_sizes = cluster_df["cluster"].value_counts().sort_index()
print("Cluster sizes:")
print(pd.DataFrame({
    "tracks": cluster_sizes,
    "percent": (100 * cluster_sizes / len(cluster_df)).round(1)
}))

plt.figure(figsize=(10, 7))
scatter = plt.scatter(
    X_pca[:, 0], X_pca[:, 1],
    c=cluster_df["cluster"], cmap="tab10",
    alpha=0.35, s=4
)
plt.xlabel("PC1  (<-  acoustic / calm      |      energetic / loud  ->)")
plt.ylabel("PC2  (v  long / instrumental      |      danceable / vocal  ^)")
plt.title(f"K-Means Clusters (k={chosen_k}) in PCA Space")
plt.colorbar(scatter, label="Cluster")
plt.tight_layout()
plt.savefig("../figures/06_kmeans_clusters_pca.png", dpi=150)
plt.show()


# %%


# 23. Cluster profiles: mean feature values per cluster
from scipy.stats import zscore

cluster_profile = cluster_df.groupby("cluster")[cluster_features].mean()
display(cluster_profile.round(3))

cluster_profile_z = cluster_profile.apply(zscore, axis=0)

plt.figure(figsize=(12, 7))
sns.heatmap(
    cluster_profile_z.T,
    cmap="coolwarm", center=0,
    annot=True, fmt=".1f"
)
plt.title("Standardized Mean Feature Values by Cluster")
plt.xlabel("Cluster")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("../figures/07_cluster_profiles_heatmap.png", dpi=150)
plt.show()


# %%


# 24. Clusters vs genres (genre used ONLY for interpretation, after clustering)
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# Top 5 genres in each cluster
for c in sorted(cluster_df["cluster"].unique()):
    top = cluster_df.loc[cluster_df["cluster"] == c, "track_genre"].value_counts(normalize=True).head(5)
    print(f"\nCluster {c}  ({(cluster_df['cluster'] == c).sum()} tracks)")
    print((top * 100).round(1).astype(str) + " %")

# Dominant genre per cluster
dominant = (
    cluster_df.groupby("cluster")["track_genre"]
    .agg(lambda s: s.value_counts(normalize=True).index[0])
)
dominant_share = (
    cluster_df.groupby("cluster")["track_genre"]
    .agg(lambda s: s.value_counts(normalize=True).iloc[0])
)
print("\nDominant genre per cluster:")
print(pd.DataFrame({"dominant_genre": dominant, "share_%": (dominant_share * 100).round(1)}))

# How spread out is each genre across clusters? (number of clusters holding >10% of the genre)
genre_spread = pd.crosstab(cluster_df["track_genre"], cluster_df["cluster"], normalize="index")
n_clusters_used = (genre_spread > 0.10).sum(axis=1)
print("\nMost concentrated genres (fewest clusters):")
print(n_clusters_used.sort_values().head(10))
print("\nMost spread genres:")
print(n_clusters_used.sort_values().tail(10))

# External metrics (post-hoc only — NOT used to choose k)
ari = adjusted_rand_score(cluster_df["track_genre"], cluster_df["cluster"])
nmi = normalized_mutual_info_score(cluster_df["track_genre"], cluster_df["cluster"])
print(f"\nAdjusted Rand Index: {ari:.3f}")
print(f"Normalized Mutual Information: {nmi:.3f}")


# %% 25. Extension: clustering using only continuous acoustic features


# 25. Extension: clustering using only continuous acoustic features
acoustic_features = [
    "duration_ms", "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]

X_scaled_ac = StandardScaler().fit_transform(cluster_df[acoustic_features])

scores_ac = []
for k in range(2, 16):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    km_labels = km.fit_predict(X_scaled_ac)
    sizes = np.bincount(km_labels)
    scores_ac.append({
        "k": k,
        "inertia": km.inertia_,
        "silhouette": silhouette_score(X_scaled_ac, km_labels, sample_size=10_000,
                                       random_state=RANDOM_STATE),
        "smallest_cluster_%": round(100 * sizes.min() / len(km_labels), 1),
    })
    print(f"k={k} done")

scores_ac_df = pd.DataFrame(scores_ac)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(scores_ac_df["k"], scores_ac_df["inertia"], marker="o")
axes[0].set_title("Elbow Method (acoustic features only)")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia")
axes[1].plot(scores_ac_df["k"], scores_ac_df["silhouette"], marker="o", color="darkorange")
axes[1].set_title("Silhouette Score (acoustic features only)")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
plt.tight_layout()
plt.savefig("../figures/08_elbow_silhouette_acoustic_only.png", dpi=150)
plt.show()

display(scores_ac_df)


# %% 26. Final K-Means on acoustic features only (k=7)


# 26. Final K-Means on acoustic features only (k=7)
chosen_k_ac = 7

kmeans_ac = KMeans(n_clusters=chosen_k_ac, n_init=10, random_state=RANDOM_STATE)
cluster_df["cluster_ac"] = kmeans_ac.fit_predict(X_scaled_ac)

# Sizes
sizes_ac = cluster_df["cluster_ac"].value_counts().sort_index()
print("Cluster sizes (acoustic-only):")
print(pd.DataFrame({"tracks": sizes_ac, "percent": (100 * sizes_ac / len(cluster_df)).round(1)}))

# Profiles (heatmap)
profile_ac = cluster_df.groupby("cluster_ac")[acoustic_features].mean()
display(profile_ac.round(3))

plt.figure(figsize=(10, 6))
sns.heatmap(profile_ac.apply(zscore, axis=0).T, cmap="coolwarm", center=0, annot=True, fmt=".1f")
plt.title("Standardized Mean Feature Values by Cluster (acoustic features only, k=7)")
plt.xlabel("Cluster")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("../figures/09_cluster_profiles_acoustic_only.png", dpi=150)
plt.show()

# PCA view of these clusters
pca_ac = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca_ac = pca_ac.fit_transform(X_scaled_ac)
print("Explained variance (acoustic-only PCA):", pca_ac.explained_variance_ratio_.round(3),
      "total:", round(pca_ac.explained_variance_ratio_.sum(), 3))

plt.figure(figsize=(10, 7))
sc = plt.scatter(X_pca_ac[:, 0], X_pca_ac[:, 1], c=cluster_df["cluster_ac"], cmap="tab10", alpha=0.35, s=4)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("K-Means Clusters (acoustic features only, k=7) in PCA Space")
plt.colorbar(sc, label="Cluster")
plt.tight_layout()
plt.savefig("../figures/10_kmeans_acoustic_only_pca.png", dpi=150)
plt.show()

# Top genres per cluster
for c in sorted(cluster_df["cluster_ac"].unique()):
    top = cluster_df.loc[cluster_df["cluster_ac"] == c, "track_genre"].value_counts(normalize=True).head(5)
    print(f"\nCluster {c}  ({(cluster_df['cluster_ac'] == c).sum()} tracks)")
    print((top * 100).round(1).astype(str) + " %")

# Compare external metrics: original vs acoustic-only (post-hoc only)
comparison_clusters = pd.DataFrame({
    "features": ["All 14 features (k=9)", "Acoustic only (k=7)"],
    "ARI": [
        adjusted_rand_score(cluster_df["track_genre"], cluster_df["cluster"]),
        adjusted_rand_score(cluster_df["track_genre"], cluster_df["cluster_ac"]),
    ],
    "NMI": [
        normalized_mutual_info_score(cluster_df["track_genre"], cluster_df["cluster"]),
        normalized_mutual_info_score(cluster_df["track_genre"], cluster_df["cluster_ac"]),
    ],
}).round(3)
display(comparison_clusters)


# %% 27. Save result tables for the report


# 27. Save result tables for the report
import os
os.makedirs("../results", exist_ok=True)

results_df.to_csv("../results/supervised_metrics.csv", index=False)
comparison_df.to_csv("../results/encoding_comparison.csv")
weight_comparison_df.to_csv("../results/class_weight_comparison.csv")
ambiguity_df.to_csv("../results/ambiguous_duplicates.csv")
scores_df.to_csv("../results/kmeans_k_selection.csv", index=False)
scores_ac_df.to_csv("../results/kmeans_k_selection_acoustic_only.csv", index=False)
cluster_profile.to_csv("../results/cluster_profiles_k9.csv")
profile_ac.to_csv("../results/cluster_profiles_acoustic_k7.csv")
comparison_clusters.to_csv("../results/ari_nmi_comparison.csv", index=False)
pd.crosstab(cluster_df["cluster"], cluster_df["track_genre"], normalize="index") \
  .to_csv("../results/genre_by_cluster_k9.csv")

print("Saved files:")
for f in sorted(os.listdir("../results")):
    print(" -", f)

