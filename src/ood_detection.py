
import os
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Dense

from scipy.special import softmax, logsumexp

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    accuracy_score
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

PROJECT_DIR = Path.cwd()

DATA_DIR = Path(r"E:\Trustworthy_AI_Cybersecurity\processed")

MODEL_PATH = Path(
    r"E:\Trustworthy_AI_Cybersecurity\models\best_mlp_model.keras"
)

RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NOISE_LEVELS = [1, 2, 3]

BATCH_SIZE = 4096
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ============================================================
# 2. LOAD DATA AND MODEL
# ============================================================

print("=" * 65)
print("TRUSTWORTHY AI - OOD DETECTION")
print("=" * 65)

print("\nLoading datasets...")

X_val = np.load(DATA_DIR / "X_val.npy")
X_test = np.load(DATA_DIR / "X_test.npy")

print("X_val shape:", X_val.shape)
print("X_test shape:", X_test.shape)

print("\nLoading trained MLP model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = load_model(MODEL_PATH)

print("Model loaded successfully.")

number_of_classes = model.output_shape[-1]

print("Number of classes:", number_of_classes)


# ============================================================
# 3. BUILD LOGITS MODEL
# ============================================================

print("\nBuilding logits model...")

if not isinstance(model.layers[-1], Dense):
    raise ValueError(
        "The final model layer must be a Dense layer."
    )

input_tensor = tf.keras.Input(
    shape=(X_val.shape[1],),
    dtype=tf.float32
)

x = input_tensor

# Pass data through all layers except the final Dense layer
for layer in model.layers[:-1]:
    x = layer(x, training=False)

# Extract raw logits before Softmax
last_layer = model.layers[-1]

logits = tf.keras.ops.matmul(
    x,
    last_layer.kernel
)

if last_layer.use_bias:
    logits = tf.keras.ops.add(
        logits,
        last_layer.bias
    )

logits_model = Model(
    inputs=input_tensor,
    outputs=logits
)

print("Logits model created successfully.")


# ============================================================
# 4. VERIFY LOGITS MODEL
# ============================================================

print("\nVerifying logits model...")

sample = np.asarray(X_val[:5], dtype=np.float32)

original_predictions = model.predict(
    sample,
    verbose=0
)

sample_logits = logits_model.predict(
    sample,
    verbose=0
)

logits_predictions = softmax(
    sample_logits,
    axis=1
)

difference = np.max(
    np.abs(original_predictions - logits_predictions)
)

print("Logits verification difference:", difference)

if difference > 1e-5:
    raise ValueError(
        "Logits verification failed. "
        "Check the model architecture."
    )

print("Logits verification passed.")


# ============================================================
# 5. BATCH PREDICTION FUNCTION
# ============================================================

def get_logits(data):

    data = np.asarray(data, dtype=np.float32)

    predictions = logits_model.predict(
        data,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    return predictions


# ============================================================
# 6. OOD SCORING METHODS
# ============================================================

def calculate_msp_score(logits):
    """
    Higher score means more likely to be OOD.
    """

    probabilities = softmax(logits, axis=1)

    maximum_probability = np.max(
        probabilities,
        axis=1
    )

    return 1.0 - maximum_probability


def calculate_entropy_score(logits):
    """
    Higher entropy means more uncertainty
    and potentially more likely to be OOD.
    """

    probabilities = softmax(logits, axis=1)

    entropy = -np.sum(
        probabilities * np.log(probabilities + 1e-12),
        axis=1
    )

    normalized_entropy = entropy / np.log(
        probabilities.shape[1]
    )

    return normalized_entropy


def calculate_energy_score(logits):
    """
    Higher energy means more likely to be OOD.
    """

    temperature = 1.0

    energy = -temperature * logsumexp(
        logits / temperature,
        axis=1
    )

    return energy


# ============================================================
# 7. CALCULATE VALIDATION ID SCORES
# ============================================================

print("\nCalculating validation scores...")

val_logits = get_logits(X_val)

scoring_methods = {
    "MSP": calculate_msp_score,
    "Predictive Entropy": calculate_entropy_score,
    "Energy": calculate_energy_score
}

validation_scores = {}
thresholds = {}

for method_name, scoring_function in scoring_methods.items():

    scores = scoring_function(val_logits)

    validation_scores[method_name] = scores

    # Threshold based on the 95th percentile of ID validation scores
    threshold = np.percentile(scores, 95)

    thresholds[method_name] = threshold

    print(
        f"{method_name} threshold: {threshold:.6f}"
    )

print("\nValidation thresholds calculated.")


# ============================================================
# 8. GENERATE SYNTHETIC OOD DATA
# ============================================================

def generate_noisy_data(data, noise_level):

    rng = np.random.default_rng(
        RANDOM_SEED + int(noise_level * 100)
    )

    noisy_data = np.empty_like(
        data,
        dtype=np.float32
    )

    for start in range(0, len(data), BATCH_SIZE):

        end = min(
            start + BATCH_SIZE,
            len(data)
        )

        batch = data[start:end]

        noise = rng.normal(
            loc=0.0,
            scale=noise_level,
            size=batch.shape
        ).astype(np.float32)

        noisy_data[start:end] = batch + noise

    return noisy_data


# ============================================================
# 9. EVALUATION FUNCTION
# ============================================================

def evaluate_ood(id_scores, ood_scores, threshold):

    y_true = np.concatenate([
        np.zeros(len(id_scores)),
        np.ones(len(ood_scores))
    ])

    all_scores = np.concatenate([
        id_scores,
        ood_scores
    ])

    y_pred = (
        all_scores >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    auroc = roc_auc_score(
        y_true,
        all_scores
    )

    aupr = average_precision_score(
        y_true,
        all_scores
    )

    fpr, tpr, _ = roc_curve(
        y_true,
        all_scores
    )

    indices = np.where(tpr >= 0.95)[0]

    if len(indices) > 0:
        fpr_at_95_tpr = fpr[indices[0]]
    else:
        fpr_at_95_tpr = 1.0

    detection_rate = np.mean(
        ood_scores >= threshold
    )

    id_false_positive_rate = np.mean(
        id_scores >= threshold
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "AUROC": auroc,
        "AUPR": aupr,
        "FPR@95TPR": fpr_at_95_tpr,
        "OOD Detection Rate": detection_rate,
        "ID False Positive Rate": id_false_positive_rate,
        "OOD Detection Accuracy": accuracy,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn)
    }


# ============================================================
# 10. RUN OOD EXPERIMENTS
# ============================================================

print("\n" + "=" * 65)
print("RUNNING OOD EXPERIMENTS")
print("=" * 65)

print("\nCalculating ID test scores...")

test_logits = get_logits(X_test)

id_scores_by_method = {}

for method_name, scoring_function in scoring_methods.items():

    id_scores_by_method[method_name] = scoring_function(
        test_logits
    )


all_results = []

roc_plot_data = {}
pr_plot_data = {}

confusion_matrices = {}

for noise_level in NOISE_LEVELS:

    print("\n" + "-" * 60)
    print(f"Testing Gaussian Noise Level: {noise_level}")
    print("-" * 60)

    noisy_data = generate_noisy_data(
        X_test,
        noise_level
    )

    ood_logits = get_logits(noisy_data)

    for method_name, scoring_function in scoring_methods.items():

        print(f"\nEvaluating {method_name}...")

        id_scores = id_scores_by_method[method_name]

        ood_scores = scoring_function(
            ood_logits
        )

        threshold = thresholds[method_name]

        metrics = evaluate_ood(
            id_scores,
            ood_scores,
            threshold
        )

        result = {
            "Method": method_name,
            "Noise Level": noise_level,
            "Threshold": threshold,
            **metrics
        }

        all_results.append(result)

        print(f"AUROC: {metrics['AUROC']:.4f}")
        print(f"AUPR: {metrics['AUPR']:.4f}")
        print(f"FPR@95TPR: {metrics['FPR@95TPR']:.4f}")

        print(
            f"OOD Detection Rate: "
            f"{metrics['OOD Detection Rate']:.4f}"
        )

        print(
            f"ID False Positive Rate: "
            f"{metrics['ID False Positive Rate']:.4f}"
        )

        y_true = np.concatenate([
            np.zeros(len(id_scores)),
            np.ones(len(ood_scores))
        ])

        all_scores = np.concatenate([
            id_scores,
            ood_scores
        ])

        fpr, tpr, _ = roc_curve(
            y_true,
            all_scores
        )

        precision, recall, _ = precision_recall_curve(
            y_true,
            all_scores
        )

        key = f"{method_name} - Noise {noise_level}"

        roc_plot_data[key] = (fpr, tpr)

        pr_plot_data[key] = (recall, precision)

        y_pred = (
            all_scores >= threshold
        ).astype(int)

        confusion_matrices[key] = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )

    del noisy_data
    del ood_logits


# ============================================================
# 11. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_path = RESULTS_DIR / "ood_detection_metrics.csv"

results_df.to_csv(
    results_path,
    index=False
)

print("\nResults saved:")
print(results_path)


threshold_df = pd.DataFrame([
    {
        "Method": method,
        "Validation ID 95th Percentile Threshold": threshold
    }
    for method, threshold in thresholds.items()
])

threshold_path = RESULTS_DIR / "ood_threshold_comparison.csv"

threshold_df.to_csv(
    threshold_path,
    index=False
)

print("Thresholds saved:")
print(threshold_path)


summary = {
    "OOD Methods": list(scoring_methods.keys()),
    "Noise Levels": NOISE_LEVELS,
    "Validation Thresholds": {
        method: float(value)
        for method, value in thresholds.items()
    },
    "Number of ID Test Samples": int(len(X_test)),
    "OOD Generation": (
        "Synthetic Gaussian noise added to "
        "preprocessed ID test samples"
    ),
    "Results": all_results
}

summary_path = RESULTS_DIR / "ood_detection_summary.json"

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(
        summary,
        file,
        indent=4,
        ensure_ascii=False,
        default=lambda obj: obj.item() if isinstance(obj, np.generic) else str(obj)
    )

print(f"\nOOD summary saved successfully:")
print(summary_path)

# ============================================================
# 12. ROC CURVES
# ============================================================

print("\nGenerating ROC curves...")

plt.figure(figsize=(12, 8))

for key, (fpr, tpr) in roc_plot_data.items():

    plt.plot(
        fpr,
        tpr,
        label=key
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("OOD Detection - ROC Curves")

plt.legend(
    loc="lower right",
    fontsize=8
)

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "ood_roc_curves.png",
    dpi=300
)

plt.close()


# ============================================================
# 13. PRECISION-RECALL CURVES
# ============================================================

print("Generating Precision-Recall curves...")

plt.figure(figsize=(12, 8))

for key, (recall, precision) in pr_plot_data.items():

    plt.plot(
        recall,
        precision,
        label=key
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("OOD Detection - Precision-Recall Curves")

plt.legend(
    loc="best",
    fontsize=8
)

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "ood_precision_recall_curves.png",
    dpi=300
)

plt.close()


# ============================================================
# 14. METRICS COMPARISON
# ============================================================

print("Generating metrics comparison...")

metrics_to_plot = [
    "AUROC",
    "AUPR",
    "FPR@95TPR",
    "OOD Detection Rate"
]

for metric in metrics_to_plot:

    plt.figure(figsize=(11, 6))

    for method_name in scoring_methods.keys():

        method_data = results_df[
            results_df["Method"] == method_name
        ]

        plt.plot(
            method_data["Noise Level"],
            method_data[metric],
            marker="o",
            label=method_name
        )

    plt.xlabel("Gaussian Noise Level")
    plt.ylabel(metric)

    plt.title(
        f"OOD Methods Comparison - {metric}"
    )

    plt.xticks(NOISE_LEVELS)

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = (
        "ood_comparison_"
        + metric.replace("@", "_").replace(" ", "_")
        + ".png"
    )

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300
    )

    plt.close()


# ============================================================
# 15. CONFUSION MATRICES
# ============================================================

print("Generating confusion matrices...")

number_of_plots = len(confusion_matrices)

fig, axes = plt.subplots(
    3,
    3,
    figsize=(13, 12)
)

axes = axes.flatten()

for index, (key, matrix) in enumerate(
    confusion_matrices.items()
):

    ax = axes[index]

    ax.imshow(matrix)

    ax.set_title(
        key,
        fontsize=9
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["ID", "OOD"])
    ax.set_yticklabels(["ID", "OOD"])

    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center"
            )

for index in range(number_of_plots, len(axes)):
    axes[index].axis("off")

plt.suptitle(
    "OOD Detection - Confusion Matrices",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "ood_confusion_matrices.png",
    dpi=300
)

plt.close()


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("OOD DETECTION COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nFinal Results:")

print(
    results_df[
        [
            "Method",
            "Noise Level",
            "AUROC",
            "AUPR",
            "FPR@95TPR",
            "OOD Detection Rate",
            "ID False Positive Rate"
        ]
    ].round(4).to_string(index=False)
)

print("\nGenerated files:")

for file in sorted(RESULTS_DIR.glob("ood_*")):
    print("-", file.name)

print("\nAll OOD experiments completed.")
