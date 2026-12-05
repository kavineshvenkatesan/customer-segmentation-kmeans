# %% [markdown]
# # Customer Segmentation using K-Means Clustering
#
# **Goal:** group mall customers into distinct segments using age, annual income and
# spending score, so the marketing team can design targeted campaigns.
#
# **Workflow:** load data -> data quality checks -> EDA -> scaling -> choose K
# (Elbow Method + Silhouette Score) -> K-Means -> segment profiling -> business actions.

# %% [markdown]
# ## 1. Setup

# %%
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

# Works both as a script (python src/customer_segmentation.py) and inside the notebook
try:
    BASE_DIR = Path(__file__).resolve().parents[1]
except NameError:
    BASE_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

RAW_DIR = BASE_DIR / "data" / "raw"
IMG_DIR = BASE_DIR / "images"
OUT_DIR = BASE_DIR / "outputs"
IMG_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

IN_NOTEBOOK = "ipykernel" in sys.modules


def show(obj):
    """Pretty-print in Jupyter, plain print in a terminal."""
    try:
        display(obj)  # noqa: F821  (built in to Jupyter)
    except NameError:
        print(obj)


def save_fig(name):
    """Save the current figure to images/ and show it (notebook) or close it (script)."""
    plt.tight_layout()
    plt.savefig(IMG_DIR / name, dpi=150, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    else:
        plt.close()


def to_markdown_table(frame, index=True):
    """Tiny DataFrame -> markdown table helper (no extra dependencies)."""
    frame = frame.reset_index() if index else frame.copy()
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)


# %% [markdown]
# ## 2. Load the data
#
# Download `Mall_Customers.csv` from Kaggle and place it in `data/raw/`
# (see the README for the link).

# %%
csv_files = sorted(RAW_DIR.glob("*.csv"))
if not csv_files:
    raise FileNotFoundError(
        f"No CSV found in {RAW_DIR}. Download Mall_Customers.csv from Kaggle and put it there."
    )

df = pd.read_csv(csv_files[0])
print(f"Loaded: {csv_files[0].name}")

# Standardise column names (older versions of the file call Gender 'Genre')
df = df.rename(
    columns={
        "Genre": "Gender",
        "Annual Income (k$)": "Annual_Income",
        "Spending Score (1-100)": "Spending_Score",
    }
)

FEATURES = ["Age", "Annual_Income", "Spending_Score"]
missing_cols = [c for c in FEATURES if c not in df.columns]
if missing_cols:
    raise ValueError(f"Expected columns {FEATURES}, but these are missing: {missing_cols}")

show(df.head())

# %% [markdown]
# ## 3. Data quality checks

# %%
print("Shape:", df.shape)
df.info()
show(df.describe().round(2))

cleaning_log = []

# Missing values
n_missing = int(df[FEATURES].isna().sum().sum())
if n_missing > 0:
    df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())
cleaning_log.append(f"Missing values in model features: {n_missing} (filled with median if any)")

# Duplicates
n_dup_rows = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
cleaning_log.append(f"Duplicate rows removed: {n_dup_rows}")

if "CustomerID" in df.columns:
    n_dup_ids = int(df["CustomerID"].duplicated().sum())
    cleaning_log.append(f"Duplicate CustomerID values: {n_dup_ids}")

# Outliers (IQR rule) - reported only, not removed, because they are genuine customers
for col in FEATURES:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
    cleaning_log.append(f"Outliers in {col} (IQR rule, kept): {n_out}")

print("\n".join(cleaning_log))
print("Rows after cleaning:", len(df))

# %% [markdown]
# ## 4. Exploratory Data Analysis (EDA)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, FEATURES):
    sns.histplot(df[col], kde=True, bins=15, ax=ax, color="#4C72B0")
    ax.set_title(f"Distribution of {col}")
save_fig("01_feature_distributions.png")

# %%
if "Gender" in df.columns:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.countplot(data=df, x="Gender", hue="Gender", ax=axes[0], palette="Set2", legend=False)
    axes[0].set_title("Customers by Gender")
    sns.boxplot(data=df, x="Gender", y="Spending_Score", hue="Gender", ax=axes[1], palette="Set2", legend=False)
    axes[1].set_title("Spending Score by Gender")
    save_fig("02_gender_analysis.png")

# %%
plt.figure(figsize=(6, 5))
sns.heatmap(df[FEATURES].corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation between features")
save_fig("03_correlation_heatmap.png")

# %%
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Annual_Income",
    y="Spending_Score",
    hue="Gender" if "Gender" in df.columns else None,
    s=70,
)
plt.title("Annual Income vs Spending Score (before clustering)")
plt.xlabel("Annual Income (k$)")
save_fig("04_income_vs_spending_raw.png")

# %% [markdown]
# ## 5. Feature scaling
#
# K-Means uses distances, so features on different scales (age vs income) must be standardised.

# %%
scaler = StandardScaler()
X = scaler.fit_transform(df[FEATURES])
print("Scaled feature matrix:", X.shape)

# %% [markdown]
# ## 6. Choose the number of clusters (K)
#
# - **Elbow Method:** look for the point where the drop in inertia (within-cluster
#   sum of squares) flattens out.
# - **Silhouette Score:** higher is better (range -1 to 1); used to validate the elbow choice.

# %%
K_RANGE = list(range(1, 11))
inertias, silhouettes = [], []
for k in K_RANGE:
    model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    inertias.append(model.inertia_)
    silhouettes.append(silhouette_score(X, model.labels_) if k > 1 else np.nan)


def find_elbow(ks, values):
    """Point with the largest distance from the straight line joining first and last points."""
    x = np.array(ks, dtype=float)
    y = np.array(values, dtype=float)
    x_n = (x - x.min()) / (x.max() - x.min())
    y_n = (y - y.min()) / (y.max() - y.min())
    line = y_n[0] + (y_n[-1] - y_n[0]) * (x_n - x_n[0]) / (x_n[-1] - x_n[0])
    return int(x[np.argmax(np.abs(y_n - line))])


K_ELBOW = find_elbow(K_RANGE, inertias)
K_SILHOUETTE = K_RANGE[int(np.nanargmax(silhouettes))]
print(f"Elbow Method suggests K = {K_ELBOW}")
print(f"Best Silhouette Score at K = {K_SILHOUETTE}")
if K_ELBOW != K_SILHOUETTE:
    print(
        "NOTE: the two methods disagree. Look at both plots below, pick the K that gives "
        "clear, business-meaningful segments, and set K_FINAL in the next section."
    )

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(K_RANGE, inertias, marker="o", color="#4C72B0")
axes[0].axvline(K_ELBOW, color="red", linestyle="--", label=f"Elbow at K={K_ELBOW}")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of clusters (K)")
axes[0].set_ylabel("Inertia (WCSS)")
axes[0].legend()

axes[1].plot(K_RANGE[1:], silhouettes[1:], marker="o", color="#55A868")
axes[1].axvline(K_SILHOUETTE, color="red", linestyle="--", label=f"Best at K={K_SILHOUETTE}")
axes[1].set_title("Silhouette Score by K")
axes[1].set_xlabel("Number of clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].legend()
save_fig("05_elbow_and_silhouette.png")

# %% [markdown]
# ## 7. Fit the final K-Means model
#
# By default K comes from the Elbow Method. After looking at the plots above you can
# override it by setting `K_FINAL` to a number (for example `K_FINAL = 5`).

# %%
K_FINAL = None  # e.g. 5  -> leave as None to use the Elbow Method suggestion
K = max(2, K_FINAL if K_FINAL else K_ELBOW)

kmeans = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE)
df["Cluster"] = kmeans.fit_predict(X)

sil = silhouette_score(X, df["Cluster"])
dbi = davies_bouldin_score(X, df["Cluster"])
chi = calinski_harabasz_score(X, df["Cluster"])
print(f"Final K = {K}")
print(f"Silhouette Score        : {sil:.3f}  (higher is better)")
print(f"Davies-Bouldin Index    : {dbi:.3f}  (lower is better)")
print(f"Calinski-Harabasz Score : {chi:.1f}  (higher is better)")

# %% [markdown]
# ## 8. Profile and name the segments

# %%
profile = df.groupby("Cluster").agg(
    Customers=("Cluster", "size"),
    Avg_Age=("Age", "mean"),
    Avg_Income_k=("Annual_Income", "mean"),
    Avg_Spending_Score=("Spending_Score", "mean"),
)
profile["Share_%"] = profile["Customers"] / len(df) * 100
if "Gender" in df.columns:
    profile["Female_%"] = df.groupby("Cluster")["Gender"].apply(lambda s: (s == "Female").mean() * 100)
profile = profile.round(1)


def level(value, series, tol=0.25):
    """Label a cluster average as High / Mid / Low relative to all customers."""
    mean, std = series.mean(), series.std()
    if value > mean + tol * std:
        return "High"
    if value < mean - tol * std:
        return "Low"
    return "Mid"


def suggest_action(income_level, spend_level):
    if spend_level == "High" and income_level in ("High", "Mid"):
        return "Reward with a loyalty / VIP programme and early access to new products."
    if spend_level == "High" and income_level == "Low":
        return "Keep engaged with budget-friendly bundles and loyalty points."
    if spend_level == "Low" and income_level == "High":
        return "Re-engage with personalised premium offers - high budget but low spending."
    if spend_level == "Low":
        return "Use low-cost awareness campaigns and avoid heavy discounting."
    return "Run seasonal promotions and cross-sell campaigns to lift spending."


segment_names, segment_actions = {}, {}
age_words = {"Low": "Younger", "Mid": "Mid-age", "High": "Older"}
for cluster_id, row in profile.iterrows():
    inc = level(row["Avg_Income_k"], df["Annual_Income"])
    spd = level(row["Avg_Spending_Score"], df["Spending_Score"])
    age = level(row["Avg_Age"], df["Age"])
    segment_names[cluster_id] = f"{inc} income, {spd} spending, {age_words[age]}"
    segment_actions[cluster_id] = suggest_action(inc, spd)

profile.insert(0, "Segment", pd.Series(segment_names))
profile["Suggested_Action"] = pd.Series(segment_actions)
df["Segment"] = df["Cluster"].map(segment_names)

show(profile)

# %% [markdown]
# ## 9. Visualise the segments

# %%
centroids = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=FEATURES)
palette = sns.color_palette("tab10", K)

fig, ax = plt.subplots(figsize=(10, 6))
for c in range(K):
    mask = df["Cluster"] == c
    ax.scatter(
        df.loc[mask, "Annual_Income"],
        df.loc[mask, "Spending_Score"],
        s=60,
        color=palette[c],
        alpha=0.8,
        label=f"Cluster {c}: {segment_names[c]}",
    )
ax.scatter(
    centroids["Annual_Income"],
    centroids["Spending_Score"],
    marker="*",
    s=350,
    c="black",
    edgecolor="white",
    label="Centroids",
)
ax.set_title(f"Customer Segments (K={K}) - Income vs Spending (2D view of 3-feature model)")
ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
save_fig("06_segments_income_vs_spending.png")

# %%
pca = PCA(n_components=2, random_state=RANDOM_STATE)
coords = pca.fit_transform(X)
plt.figure(figsize=(8, 6))
for c in range(K):
    mask = (df["Cluster"] == c).values
    plt.scatter(coords[mask, 0], coords[mask, 1], s=55, color=palette[c], alpha=0.8, label=f"Cluster {c}")
plt.title(f"Clusters in PCA space (explained variance: {pca.explained_variance_ratio_.sum() * 100:.1f}%)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
save_fig("07_segments_pca.png")

# %%
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(projection="3d")
for c in range(K):
    mask = df["Cluster"] == c
    ax.scatter(
        df.loc[mask, "Age"],
        df.loc[mask, "Annual_Income"],
        df.loc[mask, "Spending_Score"],
        s=40,
        color=palette[c],
        label=f"Cluster {c}",
    )
ax.set_xlabel("Age")
ax.set_ylabel("Annual Income (k$)")
ax.set_zlabel("Spending Score")
ax.set_title("Customer segments in 3D")
ax.legend()
save_fig("08_segments_3d.png")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
size_plot = profile["Customers"].rename(index=lambda c: f"Cluster {c}")
axes[0].bar(size_plot.index, size_plot.values, color=palette)
axes[0].set_title("Customers per segment")
axes[0].set_ylabel("Number of customers")
for i, v in enumerate(size_plot.values):
    axes[0].text(i, v + 0.5, str(v), ha="center")

centroid_z = pd.DataFrame(kmeans.cluster_centers_, columns=FEATURES)
centroid_z.index = [f"Cluster {c}" for c in range(K)]
sns.heatmap(centroid_z, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1])
axes[1].set_title("Cluster centres (standardised values)")
save_fig("09_segment_size_and_profile.png")

# %% [markdown]
# ## 10. Save results

# %%
df.to_csv(OUT_DIR / "customers_with_segments.csv", index=False)
profile.to_csv(OUT_DIR / "segment_profile.csv")

summary_lines = [
    "# Results summary (auto-generated)",
    "",
    "## Dataset",
    f"- Customers analysed: **{len(df)}**",
    f"- Features used: {', '.join(FEATURES)} (standardised with StandardScaler)",
    "",
    "## Data quality",
    *[f"- {line}" for line in cleaning_log],
    "",
    "## Choosing K",
    f"- Elbow Method suggested K = **{K_ELBOW}**",
    f"- Highest Silhouette Score was at K = {K_SILHOUETTE}",
    f"- Final K used: **{K}**",
    "",
    "## Model quality",
    f"- Silhouette Score: **{sil:.3f}** (higher is better)",
    f"- Davies-Bouldin Index: **{dbi:.3f}** (lower is better)",
    f"- Calinski-Harabasz Score: **{chi:.1f}** (higher is better)",
    "",
    "## Segment profile",
    to_markdown_table(profile.drop(columns=["Suggested_Action"])),
    "",
    "## Suggested marketing actions (review before using)",
    *[f"- **Cluster {c} - {segment_names[c]}:** {segment_actions[c]}" for c in profile.index],
    "",
    "> Segment names and actions are rule-based suggestions. Review them against the numbers above.",
]
(OUT_DIR / "results_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

print("\n".join(summary_lines))
print(f"\nDone. Figures saved in {IMG_DIR}, tables saved in {OUT_DIR}.")
