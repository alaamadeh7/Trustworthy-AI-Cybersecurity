
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np

# Project paths
DATASET_PATH = Path("dl project dataset")
OUTPUT_PATH = Path("results")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000

csv_files = sorted(DATASET_PATH.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found in dataset folder!")

total_rows = 0
all_columns = set()
file_columns = {}
missing_counts = Counter()
infinity_counts = Counter()
label_counts = Counter()

print("=" * 65)
print("CICIDS2017 - DATA INSPECTION")
print("=" * 65)

for file in csv_files:
    print(f"\nInspecting: {file.name}")

    # Read column names only
    header = pd.read_csv(
        file,
        nrows=0,
        encoding="utf-8-sig"
    )

    columns = [col.strip() for col in header.columns]

    file_columns[file.name] = set(columns)
    all_columns.update(columns)

    file_rows = 0

    # Read data in chunks
    for chunk in pd.read_csv(
        file,
        chunksize=CHUNK_SIZE,
        encoding="utf-8-sig",
        low_memory=False
    ):
        chunk.columns = chunk.columns.str.strip()

        file_rows += len(chunk)

        # Count missing values
        missing_counts.update(
            chunk.isna().sum().to_dict()
        )

        # Count infinite values in numeric columns
        numeric_data = chunk.select_dtypes(include=np.number)

        infinity_counts.update(
            np.isinf(numeric_data).sum().to_dict()
        )

        # Count labels
        label_column = next(
            (col for col in chunk.columns
             if col.lower() == "label"),
            None
        )

        if label_column:
            labels = chunk[label_column].astype(str).str.strip()
            label_counts.update(labels.value_counts().to_dict())

    total_rows += file_rows
    print(f"Rows: {file_rows:,}")

# Compare columns across files
print("\n" + "=" * 65)
print("DATASET STRUCTURE")
print("=" * 65)

print("Total CSV files:", len(csv_files))
print("Total rows:", f"{total_rows:,}")
print("Total columns:", len(all_columns))
print("Total features:", len(all_columns) - 1)

reference_columns = file_columns[csv_files[0].name]

for filename, columns in file_columns.items():
    if columns != reference_columns:
        print(f"\nWARNING: Different columns in {filename}")
        print("Missing columns:", reference_columns - columns)
        print("Extra columns:", columns - reference_columns)

# Missing values report
missing_report = pd.DataFrame(
    [
        {"Column": col, "Missing Values": count}
        for col, count in missing_counts.items()
    ]
).sort_values("Missing Values", ascending=False)

missing_report.to_csv(
    OUTPUT_PATH / "missing_values_report.csv",
    index=False,
    encoding="utf-8-sig"
)

# Infinite values report
infinity_report = pd.DataFrame(
    [
        {"Column": col, "Infinite Values": count}
        for col, count in infinity_counts.items()
    ]
).sort_values("Infinite Values", ascending=False)

infinity_report.to_csv(
    OUTPUT_PATH / "infinity_values_report.csv",
    index=False,
    encoding="utf-8-sig"
)

# Label report
label_report = pd.DataFrame(
    list(label_counts.items()),
    columns=["Attack Type", "Samples"]
).sort_values("Samples", ascending=False)

label_report.to_csv(
    OUTPUT_PATH / "label_report.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("MISSING VALUES")
print("=" * 65)
print(missing_report.to_string(index=False))

print("\n" + "=" * 65)
print("INFINITE VALUES")
print("=" * 65)
print(infinity_report.to_string(index=False))

print("\n" + "=" * 65)
print("LABELS")
print("=" * 65)
print(label_report.to_string(index=False))

print("\nInspection reports saved in:", OUTPUT_PATH.resolve())
print("\nDATA INSPECTION COMPLETED!")
