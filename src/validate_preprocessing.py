
import os
import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================

DATA_DIR = r"E:\Trustworthy_AI_Cybersecurity\processed"

print("=" * 60)
print("PREPROCESSING VALIDATION")
print("=" * 60)


# ============================================================
# 1. CHECK CLASS DISTRIBUTION
# ============================================================

print("\n1. CLASS DISTRIBUTION")

report_path = os.path.join(
    DATA_DIR,
    "class_distribution_report.csv"
)

report = pd.read_csv(report_path)

summary = report.pivot(
    index="Class",
    columns="Split",
    values="Count"
).fillna(0).astype(int)

summary["Total"] = (
    summary["Train"] +
    summary["Validation"] +
    summary["Test"]
)

summary["Train %"] = (
    summary["Train"] / summary["Total"] * 100
).round(2)

print("\nClass Distribution:")
print(summary.to_string())


# ============================================================
# 2. CHECK CLASS IMBALANCE
# ============================================================

print("\n2. CLASS IMBALANCE ANALYSIS")

total_per_class = summary["Total"]

majority_count = total_per_class.max()
minority_count = total_per_class.min()

imbalance_ratio = majority_count / minority_count

print("Majority Class:", total_per_class.idxmax())
print("Majority Samples:", majority_count)

print("Minority Class:", total_per_class.idxmin())
print("Minority Samples:", minority_count)

print("Imbalance Ratio:", round(imbalance_ratio, 2))

print("\nClasses with less than 100 samples:")

rare_classes = summary[summary["Total"] < 100]

if len(rare_classes) > 0:
    print(rare_classes[["Train", "Validation", "Test", "Total"]])
else:
    print("None")


# ============================================================
# 3. CHECK ARRAY SHAPES
# ============================================================

print("\n3. ARRAY SHAPE VALIDATION")

files = [
    "X_train.npy",
    "X_val.npy",
    "X_test.npy",
    "y_train.npy",
    "y_val.npy",
    "y_test.npy"
]

arrays = {}

for filename in files:
    path = os.path.join(DATA_DIR, filename)

    # Memory mapping avoids loading the entire file into RAM
    arrays[filename] = np.load(path, mmap_mode="r")

    print(filename, ":", arrays[filename].shape)


# ============================================================
# 4. CHECK DATA CONSISTENCY
# ============================================================

print("\n4. DATA CONSISTENCY")

splits = [
    ("Train", "X_train.npy", "y_train.npy"),
    ("Validation", "X_val.npy", "y_val.npy"),
    ("Test", "X_test.npy", "y_test.npy")
]

for split_name, x_file, y_file in splits:

    X = arrays[x_file]
    y = arrays[y_file]

    print(f"\n{split_name}:")

    print("Samples match:", X.shape[0] == y.shape[0])
    print("Features:", X.shape[1])

    # Check values in chunks to reduce memory usage
    all_finite = True

    for start in range(0, X.shape[0], 100_000):
        chunk = X[start:start + 100_000]

        if not np.isfinite(chunk).all():
            all_finite = False
            break

    print("All values finite:", all_finite)

    print("Labels valid:", np.all((y >= 0) & (y < 10)))


# ============================================================
# 5. CHECK LOG TRANSFORMATION
# ============================================================

print("\n5. LOG TRANSFORMATION")

log_features_path = os.path.join(
    DATA_DIR,
    "log_features.json"
)

import json

with open(log_features_path, "r", encoding="utf-8") as file:
    log_features = json.load(file)

print("Transformed Features:", len(log_features))
print("Remaining Features:", 65 - len(log_features))


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 60)
print("VALIDATION CHECK COMPLETED")
print("=" * 60)
