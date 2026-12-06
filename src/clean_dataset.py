
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# 1. PROJECT PATHS
# ==========================================

DATASET_PATH = Path("dl project dataset")

OUTPUT_PATH = Path(
    r"E:\Trustworthy_AI_Cybersecurity\results"
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

CLEAN_FILE = OUTPUT_PATH / "clean_dataset.csv.gz"

CHUNK_SIZE = 100_000

# ==========================================
# 2. TARGET CLASSES
# ==========================================

TARGET_CLASSES = {
    "BENIGN",
    "DoS Hulk",
    "PortScan",
    "DDoS",
    "DoS GoldenEye",
    "DoS slowloris",
    "DoS Slowhttptest",
    "Bot",
    "Infiltration",
    "Heartbleed",
}

# ==========================================
# 3. CHECK DATASET
# ==========================================

csv_files = sorted(DATASET_PATH.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        "No dataset CSV files found!"
    )

# Remove previous incomplete output
if CLEAN_FILE.exists():
    CLEAN_FILE.unlink()

total_before = 0
total_kept = 0
total_removed = 0

label_counts = {}

print("=" * 60)
print("CICIDS2017 - DATA CLEANING")
print("=" * 60)

# ==========================================
# 4. PROCESS FILES IN CHUNKS
# ==========================================

for file in csv_files:

    print(f"\nProcessing: {file.name}")

    for chunk in pd.read_csv(
        file,
        chunksize=CHUNK_SIZE,
        encoding="utf-8-sig",
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        total_before += len(chunk)

        # Keep only target classes
        chunk["Label"] = (
            chunk["Label"]
            .astype(str)
            .str.strip()
        )

        chunk = chunk[
            chunk["Label"].isin(TARGET_CLASSES)
        ].copy()

        # Convert Infinity to NaN
        numeric_cols = chunk.select_dtypes(
            include=np.number
        ).columns

        chunk[numeric_cols] = chunk[
            numeric_cols
        ].replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Remove rows with invalid numeric values
        before_cleaning = len(chunk)

        chunk = chunk.dropna(
            subset=numeric_cols
        )

        total_removed += (
            before_cleaning - len(chunk)
        )

        total_kept += len(chunk)

        # Count labels
        counts = chunk["Label"].value_counts().to_dict()

        for label, count in counts.items():

            label_counts[label] = (
                label_counts.get(label, 0) + count
            )

        # Save compressed CSV
        if not chunk.empty:

            chunk.to_csv(
                CLEAN_FILE,
                mode="a",
                index=False,
                header=not CLEAN_FILE.exists(),
                encoding="utf-8",
                compression="gzip"
            )

    print(f"Finished: {file.name}")

# ==========================================
# 5. CLEANING SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("CLEANING SUMMARY")
print("=" * 60)

print("Original rows:", f"{total_before:,}")

print("Retained rows:", f"{total_kept:,}")

print("Removed invalid rows:", f"{total_removed:,}")

print("\nFinal Class Distribution:")

for label, count in sorted(
    label_counts.items(),
    key=lambda item: item[1],
    reverse=True
):

    print(f"{label}: {count:,}")

# ==========================================
# 6. SAVE SUMMARY REPORT
# ==========================================

summary = pd.DataFrame(
    list(label_counts.items()),
    columns=["Attack Type", "Samples"]
)

summary = summary.sort_values(
    "Samples",
    ascending=False
)

summary.to_csv(
    OUTPUT_PATH / "cleaning_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nClean dataset saved to:")

print(CLEAN_FILE.resolve())

print("\nCompressed file size:")

print(
    f"{CLEAN_FILE.stat().st_size / (1024 ** 2):.2f} MB"
)

print("\nDATA CLEANING COMPLETED!")
