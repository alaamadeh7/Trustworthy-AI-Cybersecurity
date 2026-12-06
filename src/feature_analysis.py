
from pathlib import Path
import pandas as pd
import numpy as np

# =====================================
# 1. PATHS
# =====================================

DATA_PATH = Path(
    r"E:\Trustworthy_AI_Cybersecurity\results\clean_dataset.csv.gz"
)

OUTPUT_PATH = Path(
    r"E:\Trustworthy_AI_Cybersecurity\results"
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("FEATURE ANALYSIS")
print("=" * 60)

# =====================================
# 2. LOAD DATA
# =====================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH, compression="gzip")

X = df.drop(columns=["Label"])
y = df["Label"]

print("Dataset Shape:", df.shape)
print("Features:", X.shape[1])


# =====================================
# 3. DUPLICATE COLUMNS
# =====================================

print("\nChecking duplicate columns...")

duplicate_pairs = []

for i, col in enumerate(X.columns):

    for previous_col in X.columns[:i]:

        if X[col].equals(X[previous_col]):

            duplicate_pairs.append({
                "Duplicate Feature": col,
                "Identical To": previous_col
            })

duplicate_report = pd.DataFrame(duplicate_pairs)

print("\nDuplicate Feature Pairs:")

print(duplicate_report.to_string(index=False))

duplicate_report.to_csv(
    OUTPUT_PATH / "duplicate_feature_pairs.csv",
    index=False
)

# =====================================
# 4. CONSTANT FEATURES
# =====================================

print("\nChecking constant features...")

constant_features = [
    col for col in X.columns
    if X[col].nunique(dropna=False) <= 1
]

print("Constant Features:", constant_features)

# =====================================
# 5. CORRELATION ANALYSIS
# =====================================

print("\nCalculating correlation...")

# Use a sample to make correlation faster
sample_size = min(100_000, len(X))

X_sample = X.sample(
    n=sample_size,
    random_state=42
)

correlation = X_sample.corr().abs()

upper_triangle = correlation.where(
    np.triu(
        np.ones(correlation.shape),
        k=1
    ).astype(bool)
)

high_correlation = [
    column
    for column in upper_triangle.columns
    if any(upper_triangle[column] > 0.95)
]

print("Features with correlation > 0.95:")
print(high_correlation)

# =====================================
# 6. FEATURE STATISTICS
# =====================================

print("\nGenerating feature statistics...")

feature_stats = X.describe().T

feature_stats["Unique Values"] = X.nunique()

feature_stats.to_csv(
    OUTPUT_PATH / "feature_statistics.csv"
)

# =====================================
#
# =====================================
# 7. SAVE REPORTS
# =====================================

# Save duplicate feature pairs
duplicate_report.to_csv(
    OUTPUT_PATH / "duplicate_feature_pairs.csv",
    index=False
)

# Save constant features
pd.DataFrame({
    "Constant Features": constant_features
}).to_csv(
    OUTPUT_PATH / "constant_features.csv",
    index=False
)

# Save highly correlated features
pd.DataFrame({
    "Highly Correlated Features": high_correlation
}).to_csv(
    OUTPUT_PATH / "high_correlation_features.csv",
    index=False
)

print("\n" + "=" * 60)
print("FEATURE ANALYSIS COMPLETED")
print("=" * 60)

print("\nReports saved in:")
print(OUTPUT_PATH)
