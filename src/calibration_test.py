
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from scipy.optimize import minimize_scalar
from scipy.special import softmax

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    f1_score
)


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = r"E:\Trustworthy_AI_Cybersecurity\processed"

MODEL_PATH = (
    r"E:\Trustworthy_AI_Cybersecurity\models\best_mlp_model.keras"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

X_VAL_PATH = os.path.join(DATA_DIR, "X_val.npy")
Y_VAL_PATH = os.path.join(DATA_DIR, "y_val.npy")

X_TEST_PATH = os.path.join(DATA_DIR, "X_test.npy")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test.npy")

MAPPING_PATH = os.path.join(DATA_DIR, "label_mapping.json")

NUM_BINS = 15
BATCH_SIZE = 8192

print("=" * 65)
print("TRUSTWORTHY AI - MODEL CALIBRATION")
print("=" * 65)


# ============================================================
# 2. LOAD LABEL MAPPING
# ============================================================

with open(MAPPING_PATH, "r") as file:
    label_mapping = json.load(file)

class_names = [
    name for name, index in sorted(
        label_mapping.items(),
        key=lambda item: int(item[1])
    )
]

print("\nClasses:")
for index, name in enumerate(class_names):
    print(index, ":", name)


# ============================================================
# 3. METRIC FUNCTIONS
# ============================================================

def calculate_ece(y_true, probabilities, num_bins=15):

    predictions = np.argmax(probabilities, axis=1)

    confidences = np.max(probabilities, axis=1)

    correctness = (
        predictions == y_true
    ).astype(float)

    bin_edges = np.linspace(0, 1, num_bins + 1)

    ece = 0.0

    for i in range(num_bins):

        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == num_bins - 1:
            mask = (
                (confidences >= lower) &
                (confidences <= upper)
            )
        else:
            mask = (
                (confidences >= lower) &
                (confidences < upper)
            )

        if np.any(mask):

            bin_accuracy = np.mean(correctness[mask])

            bin_confidence = np.mean(confidences[mask])

            weight = np.mean(mask)

            ece += weight * abs(
                bin_accuracy - bin_confidence
            )

    return float(ece)


def calculate_brier_score(y_true, probabilities):

    num_classes = probabilities.shape[1]

    y_one_hot = np.eye(
        num_classes,
        dtype=np.float32
    )[y_true]

    return float(
        np.mean(
            np.sum(
                (probabilities - y_one_hot) ** 2,
                axis=1
            )
        )
    )


def calculate_nll(y_true, probabilities):

    probabilities = np.clip(
        probabilities,
        1e-12,
        1.0
    )

    true_probabilities = probabilities[
        np.arange(len(y_true)),
        y_true
    ]

    return float(
        -np.mean(np.log(true_probabilities))
    )


def calculate_metrics(y_true, probabilities):

    predictions = np.argmax(probabilities, axis=1)

    return {
        "Accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "Macro F1": f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),

        "ECE": calculate_ece(
            y_true,
            probabilities,
            NUM_BINS
        ),

        "Brier Score": calculate_brier_score(
            y_true,
            probabilities
        ),

        "NLL": calculate_nll(
            y_true,
            probabilities
        )
    }


# ============================================================
# 4. RELIABILITY DATA
# ============================================================

def get_reliability_data(
    y_true,
    probabilities,
    num_bins=15
):

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    confidences = np.max(
        probabilities,
        axis=1
    )

    correctness = (
        predictions == y_true
    ).astype(float)

    edges = np.linspace(
        0,
        1,
        num_bins + 1
    )

    rows = []

    for i in range(num_bins):

        lower = edges[i]
        upper = edges[i + 1]

        if i == num_bins - 1:
            mask = (
                (confidences >= lower) &
                (confidences <= upper)
            )
        else:
            mask = (
                (confidences >= lower) &
                (confidences < upper)
            )

        count = int(np.sum(mask))

        if count > 0:

            mean_confidence = np.mean(
                confidences[mask]
            )

            accuracy = np.mean(
                correctness[mask]
            )

        else:

            mean_confidence = np.nan
            accuracy = np.nan

        rows.append({
            "Bin": i + 1,
            "Confidence Range": f"{lower:.2f}-{upper:.2f}",
            "Sample Count": count,
            "Mean Confidence": mean_confidence,
            "Accuracy": accuracy
        })

    return pd.DataFrame(rows)


# ============================================================
# 5. LOAD DATA
# ============================================================

print("\nLoading datasets...")

X_val = np.load(X_VAL_PATH)
y_val = np.load(Y_VAL_PATH)

X_test = np.load(X_TEST_PATH)
y_test = np.load(Y_TEST_PATH)

print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# ============================================================
# 6. LOAD MODEL
# ============================================================

print("\nLoading MLP model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ============================================================
# 7. GENERATE PROBABILITIES
# ============================================================

print("\nGenerating validation predictions...")

val_probabilities = model.predict(
    X_val,
    batch_size=BATCH_SIZE,
    verbose=1
)

print("\nGenerating test predictions...")

test_probabilities = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

print("Predictions completed.")


# ============================================================
# 8. TEMPERATURE OPTIMIZATION
# ============================================================

print("\nOptimizing Temperature using Validation Set...")

val_logits = np.log(
    np.clip(val_probabilities, 1e-12, 1.0)
)

test_logits = np.log(
    np.clip(test_probabilities, 1e-12, 1.0)
)


def validation_nll(log_temperature):

    temperature = np.exp(log_temperature)

    probabilities = softmax(
        val_logits / temperature,
        axis=1
    )

    return calculate_nll(
        y_val,
        probabilities
    )


optimization = minimize_scalar(
    validation_nll,
    bounds=(np.log(0.05), np.log(10)),
    method="bounded"
)

optimal_temperature = float(
    np.exp(optimization.x)
)

print("Optimal Temperature:", optimal_temperature)


# ============================================================
# 9. APPLY CALIBRATION
# ============================================================

calibrated_probabilities = softmax(
    test_logits / optimal_temperature,
    axis=1
)


# ============================================================
# 10. BEFORE AND AFTER METRICS
# ============================================================

print("\nCalculating metrics...")

before_metrics = calculate_metrics(
    y_test,
    test_probabilities
)

after_metrics = calculate_metrics(
    y_test,
    calibrated_probabilities
)

comparison_df = pd.DataFrame({
    "Before Calibration": before_metrics,
    "After Calibration": after_metrics
})

comparison_df["Improvement"] = (
    comparison_df["Before Calibration"] -
    comparison_df["After Calibration"]
)

# For accuracy and F1, an increase is an improvement.
# For ECE, Brier and NLL, a decrease is an improvement.

comparison_df["Improvement (%)"] = np.where(
    comparison_df["Before Calibration"] != 0,
    comparison_df["Improvement"] /
    comparison_df["Before Calibration"] * 100,
    0
)

comparison_path = os.path.join(
    RESULTS_DIR,
    "calibration_comparison.csv"
)

comparison_df.to_csv(comparison_path)

print("\n" + "=" * 65)
print("BEFORE VS AFTER CALIBRATION")
print("=" * 65)

print(comparison_df.round(6).to_string())


# ============================================================
# 11. PER-CLASS COMPARISON TABLE
# ============================================================

print("\nCalculating per-class results...")

pred_before = np.argmax(
    test_probabilities,
    axis=1
)

pred_after = np.argmax(
    calibrated_probabilities,
    axis=1
)

precision_before, recall_before, f1_before, support = (
    precision_recall_fscore_support(
        y_test,
        pred_before,
        labels=np.arange(len(class_names)),
        zero_division=0
    )
)

precision_after, recall_after, f1_after, _ = (
    precision_recall_fscore_support(
        y_test,
        pred_after,
        labels=np.arange(len(class_names)),
        zero_division=0
    )
)

per_class_rows = []

for i, class_name in enumerate(class_names):

    mask_before = pred_before == i
    mask_after = pred_after == i

    confidence_before = (
        np.mean(
            np.max(test_probabilities[mask_before], axis=1)
        )
        if np.any(mask_before) else np.nan
    )

    confidence_after = (
        np.mean(
            np.max(calibrated_probabilities[mask_after], axis=1)
        )
        if np.any(mask_after) else np.nan
    )

    per_class_rows.append({

        "Class": class_name,

        "Support": int(support[i]),

        "Precision Before": precision_before[i],
        "Precision After": precision_after[i],

        "Recall Before": recall_before[i],
        "Recall After": recall_after[i],

        "F1 Before": f1_before[i],
        "F1 After": f1_after[i],

        "Confidence Before": confidence_before,
        "Confidence After": confidence_after
    })


per_class_df = pd.DataFrame(
    per_class_rows
)

per_class_path = os.path.join(
    RESULTS_DIR,
    "calibration_per_class.csv"
)

per_class_df.to_csv(
    per_class_path,
    index=False
)

print("\nPER-CLASS COMPARISON")

print(
    per_class_df.round(4).to_string(index=False)
)


# ============================================================
# 12. CONFIDENCE BIN TABLE
# ============================================================

reliability_before = get_reliability_data(
    y_test,
    test_probabilities,
    NUM_BINS
)

reliability_after = get_reliability_data(
    y_test,
    calibrated_probabilities,
    NUM_BINS
)

reliability_before.to_csv(
    os.path.join(
        RESULTS_DIR,
        "reliability_bins_before.csv"
    ),
    index=False
)

reliability_after.to_csv(
    os.path.join(
        RESULTS_DIR,
        "reliability_bins_after.csv"
    ),
    index=False
)

print("\nReliability bin tables saved.")


# ============================================================
# 13. GRAPH 1 - RELIABILITY DIAGRAM
# ============================================================

print("\nGenerating Reliability Diagram...")

before_valid = reliability_before.dropna()
after_valid = reliability_after.dropna()

plt.figure(figsize=(9, 7))

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.plot(
    before_valid["Mean Confidence"],
    before_valid["Accuracy"],
    marker="o",
    label="Before Calibration"
)

plt.plot(
    after_valid["Mean Confidence"],
    after_valid["Accuracy"],
    marker="s",
    label="After Calibration"
)

plt.xlabel("Mean Predicted Confidence")
plt.ylabel("Actual Accuracy")

plt.title("Reliability Diagram")

plt.xlim(0, 1)
plt.ylim(0, 1)

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "calibration_reliability_diagram.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 14. GRAPH 2 - METRICS COMPARISON
# ============================================================

print("Generating Metrics Comparison Chart...")

metric_names = [
    "ECE",
    "Brier Score",
    "NLL"
]

before_values = [
    before_metrics[name]
    for name in metric_names
]

after_values = [
    after_metrics[name]
    for name in metric_names
]

x = np.arange(len(metric_names))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    before_values,
    width,
    label="Before Calibration"
)

plt.bar(
    x + width / 2,
    after_values,
    width,
    label="After Calibration"
)

plt.xticks(
    x,
    metric_names
)

plt.ylabel("Metric Value")

plt.title("Calibration Metrics Comparison")

plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "calibration_metrics_comparison.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 15. GRAPH 3 - CONFIDENCE DISTRIBUTION
# ============================================================

print("Generating Confidence Distribution...")

confidence_before = np.max(
    test_probabilities,
    axis=1
)

confidence_after = np.max(
    calibrated_probabilities,
    axis=1
)

plt.figure(figsize=(10, 6))

plt.hist(
    confidence_before,
    bins=50,
    alpha=0.5,
    density=True,
    label="Before Calibration"
)

plt.hist(
    confidence_after,
    bins=50,
    alpha=0.5,
    density=True,
    label="After Calibration"
)

plt.xlabel("Maximum Predicted Confidence")
plt.ylabel("Density")

plt.title("Confidence Distribution Before and After Calibration")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "calibration_confidence_distribution.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 16. GRAPH 4 - PER CLASS CONFIDENCE VS ACCURACY
# ============================================================

print("Generating Per-Class Calibration Chart...")

class_accuracy = []
class_confidence = []
valid_class_names = []

for i, class_name in enumerate(class_names):

    # Evaluate predictions assigned to this class
    mask = pred_after == i

    if np.any(mask):

        class_accuracy.append(
            np.mean(y_test[mask] == pred_after[mask])
        )

        class_confidence.append(
            np.mean(
                calibrated_probabilities[mask, i]
            )
        )

        valid_class_names.append(class_name)


x = np.arange(len(valid_class_names))

plt.figure(figsize=(13, 7))

plt.bar(
    x - 0.2,
    class_accuracy,
    width=0.4,
    label="Actual Accuracy"
)

plt.bar(
    x + 0.2,
    class_confidence,
    width=0.4,
    label="Mean Confidence"
)

plt.xticks(
    x,
    valid_class_names,
    rotation=35,
    ha="right"
)

plt.ylabel("Score")

plt.title("Per-Class Confidence vs Accuracy")

plt.ylim(0, 1.05)

plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "calibration_per_class_comparison.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 17. SAVE SUMMARY
# ============================================================

summary = {
    "optimal_temperature": optimal_temperature,
    "validation_nll": float(optimization.fun),
    "test_before_calibration": before_metrics,
    "test_after_calibration": after_metrics,
    "number_of_bins": NUM_BINS,
    "calibration_method": "Temperature Scaling",
    "temperature_fitted_on": "Validation Set",
    "final_evaluation_on": "Test Set"
}

with open(
    os.path.join(
        RESULTS_DIR,
        "calibration_summary.json"
    ),
    "w"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 18. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("CALIBRATION ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nOptimal Temperature:", round(
    optimal_temperature, 6
))

print("\nGenerated Files:")

files = [
    "calibration_comparison.csv",
    "calibration_per_class.csv",
    "reliability_bins_before.csv",
    "reliability_bins_after.csv",
    "calibration_reliability_diagram.png",
    "calibration_metrics_comparison.png",
    "calibration_confidence_distribution.png",
    "calibration_per_class_comparison.png",
    "calibration_summary.json"
]

for filename in files:
    print("-", filename)

print("\nResults Folder:")
print(RESULTS_DIR)

print("\nSUCCESS!")
