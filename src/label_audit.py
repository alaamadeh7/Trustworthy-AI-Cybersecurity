
from pathlib import Path
from collections import Counter
import pandas as pd

DATASET_PATH = Path("dl project dataset")
OUTPUT_PATH = Path("results")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# The 10 classes shown in the original project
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

label_counts = Counter()

csv_files = sorted(DATASET_PATH.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found!")

for file in csv_files:
    print(f"Reading labels: {file.name}")

    for chunk in pd.read_csv(
        file,
        usecols=lambda col: col.strip().lower() == "label",
        chunksize=100_000,
        encoding="utf-8-sig"
    ):
        labels = chunk.iloc[:, 0].astype(str).str.strip()
        label_counts.update(labels.value_counts().to_dict())

# Build audit report
rows = []

for label, count in label_counts.items():
    if label in TARGET_CLASSES:
        status = "MATCHED"
    else:
        status = "NOT IN ORIGINAL 10 CLASSES - REVIEW"

    rows.append({
        "Original Label": label,
        "Samples": count,
        "Status": status
    })

report = pd.DataFrame(rows)
report = report.sort_values("Samples", ascending=False)

report.to_csv(
    OUTPUT_PATH / "label_mapping_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

matched = report[report["Status"] == "MATCHED"]
unmatched = report[report["Status"] != "MATCHED"]

print("\n" + "=" * 60)
print("LABEL MAPPING AUDIT")
print("=" * 60)

print("\nMATCHED LABELS:")
print(matched.to_string(index=False))

print("\nLABELS NEEDING REVIEW:")
print(unmatched.to_string(index=False))

print("\nTotal samples:", f"{report['Samples'].sum():,}")
print("Matched samples:", f"{matched['Samples'].sum():,}")
print("Samples needing review:", f"{unmatched['Samples'].sum():,}")

print("\nReport saved to:")
print((OUTPUT_PATH / "label_mapping_audit.csv").resolve())
