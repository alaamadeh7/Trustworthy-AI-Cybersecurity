
from pathlib import Path
from collections import Counter

import pandas as pd
import plotly.express as px


# 1. PROJECT PATHS

DATASET_PATH = Path("dl project dataset")
OUTPUT_PATH = Path("visualizations")

# Create output folder if it does not exist
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# 2. CHECK DATASET FILES


print("=" * 65)
print("TRUSTWORTHY AI FOR CYBERSECURITY")
print("CICIDS2017 DATASET ANALYSIS")
print("=" * 65)

csv_files = sorted(DATASET_PATH.glob("*.csv"))

if not csv_files:
    print("\nERROR: No CSV files found!")
    print("Check the dataset folder path.")
    raise SystemExit

print(f"\nTotal CSV files found: {len(csv_files)}")


# 3. READ LABELS FROM ALL FILES

label_counts = Counter()

for file in csv_files:

    print(f"\nReading: {file.name}")

    try:
        for chunk in pd.read_csv(
            file,
            usecols=lambda col: col.strip().lower() == "label",
            chunksize=200_000,
            encoding="utf-8-sig"
        ):

            labels = (
                chunk.iloc[:, 0]
                .astype(str)
                .str.strip()
            )

            label_counts.update(labels.value_counts().to_dict())

    except Exception as error:
        print(f"Error reading {file.name}: {error}")


# 4. CREATE LABEL SUMMARY

summary = pd.DataFrame(
    list(label_counts.items()),
    columns=["Attack Type", "Number of Samples"]
)

summary = summary.sort_values(
    by="Number of Samples",
    ascending=False
)

print("\n" + "=" * 65)
print("LABEL DISTRIBUTION")
print("=" * 65)

print(summary.to_string(index=False))

total_samples = summary["Number of Samples"].sum()

print("\nTotal Network Flows:", f"{total_samples:,}")
print("Distinct Labels:", len(summary))


# 5. SAVE SUMMARY


summary.to_csv(
    OUTPUT_PATH / "class_distribution.csv",
    index=False,
    encoding="utf-8-sig"
)



# 6. CREATE INTERACTIVE BAR CHART

fig = px.bar(
    summary,
    x="Attack Type",
    y="Number of Samples",
    color="Number of Samples",
    title="CICIDS2017 - Network Traffic Distribution",
    text_auto=".2s",
    template="plotly_dark"
)

fig.update_layout(
    xaxis_title="Traffic / Attack Category",
    yaxis_title="Number of Samples",
    xaxis_tickangle=-45,
    height=650,
    title_x=0.5
)

fig.update_traces(
    hovertemplate=(
        "Attack Type: %{x}<br>"
        "Samples: %{y:,}"
        "<extra></extra>"
    )
)


# 7. SAVE VISUALIZATION

chart_path = OUTPUT_PATH / "class_distribution.html"

fig.write_html(str(chart_path))

print("\nVisualization saved successfully!")
print("Chart location:", chart_path.resolve())


# 8. SHOW CHART

fig.show()

print("\n" + "=" * 65)
print("DATASET ANALYSIS COMPLETED!")
print("=" * 65)
