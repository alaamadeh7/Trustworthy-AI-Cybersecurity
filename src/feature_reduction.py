
from pathlib import Path
import pandas as pd

# ==========================================
# 1. PROJECT PATHS
# ==========================================

DATA_PATH = Path(
    r"E:\Trustworthy_AI_Cybersecurity\results\clean_dataset.csv.gz"
)

OUTPUT_PATH = Path(
    r"E:\Trustworthy_AI_Cybersecurity\results"
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

REDUCED_FILE = OUTPUT_PATH / "feature_reduced_dataset.csv.gz"

print("=" * 60)
print("FEATURE REDUCTION")
print("=" * 60)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading cleaned dataset...")

df = pd.read_csv(
    DATA_PATH,
    compression="gzip"
)

print("Original Dataset Shape:", df.shape)

# Separate features and target
X = df.drop(columns=["Label"])
y = df["Label"]

original_features = X.shape[1]

# ==========================================
# 3. REMOVE CONSTANT FEATURES
# ==========================================

print("\nRemoving constant features...")

constant_features = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate"
]

# Verify that these columns exist
constant_features = [
    col for col in constant_features
    if col in X.columns
]

X = X.drop(columns=constant_features)

print("Removed Constant Features:")
for col in constant_features:
    print("-", col)

# ==========================================
# 4. REMOVE DUPLICATE FEATURES
# ==========================================

print("\nRemoving duplicate features...")

duplicate_features = [
    "SYN Flag Count",
    "CWE Flag Count",
    "Fwd Header Length.1",
    "Subflow Fwd Packets",
    "Subflow Bwd Packets"
]

# Verify each duplicate against its original
duplicate_pairs = {
    "SYN Flag Count": "Fwd PSH Flags",
    "CWE Flag Count": "Fwd URG Flags",
    "Fwd Header Length.1": "Fwd Header Length",
    "Subflow Fwd Packets": "Total Fwd Packets",
    "Subflow Bwd Packets": "Total Backward Packets"
}

removed_duplicates = []

for duplicate, original in duplicate_pairs.items():

    if duplicate not in X.columns:
        continue

    if original not in X.columns:
        raise ValueError(
            f"Original feature not found: {original}"
        )

    if X[duplicate].equals(X[original]):

        X = X.drop(columns=[duplicate])

        removed_duplicates.append(duplicate)

        print(
            f"Removed: {duplicate} "
            f"(identical to {original})"
        )

    else:
        print(
            f"WARNING: {duplicate} is not identical "
            f"to {original}. Keeping it."
        )

# ==========================================
# 5. COMBINE FEATURES AND LABEL
# ==========================================

reduced_df = X.copy()

reduced_df["Label"] = y

final_features = X.shape[1]

print("\nOriginal Features:", original_features)
print("Removed Constant Features:", len(constant_features))
print("Removed Duplicate Features:", len(removed_duplicates))
print("Remaining Features:", final_features)

print("\nReduced Dataset Shape:", reduced_df.shape)

# ==========================================
# 6. SAVE REDUCED DATASET
# ==========================================

print("\nSaving reduced dataset...")

if REDUCED_FILE.exists():
    REDUCED_FILE.unlink()

reduced_df.to_csv(
    REDUCED_FILE,
    index=False,
    encoding="utf-8",
    compression="gzip"
)

# ==========================================
# 7. SAVE REMOVAL REPORT
# ==========================================

removed_report = pd.DataFrame({
    "Feature": constant_features + removed_duplicates,
    "Reason": (
        ["Constant Feature"] * len(constant_features)
        + ["Duplicate Feature"] * len(removed_duplicates)
    )
})

removed_report.to_csv(
    OUTPUT_PATH / "feature_removal_report.csv",
    index=False
)

# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("FEATURE REDUCTION COMPLETED")
print("=" * 60)

print("Original Features:", original_features)
print("Final Features:", final_features)

print("Original Dataset Shape:", df.shape)
print("Reduced Dataset Shape:", reduced_df.shape)

print("\nReduced Dataset Saved To:")
print(REDUCED_FILE)

print("\nRemoval Report Saved To:")
print(OUTPUT_PATH / "feature_removal_report.csv")

print("\nFile Size:")
print(
    f"{REDUCED_FILE.stat().st_size / (1024 ** 2):.2f} MB"
)

print("\nSUCCESS!")
