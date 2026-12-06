
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. PATHS
# ============================================================

DATA_DIR = r"E:\Trustworthy_AI_Cybersecurity\processed"

MODEL_PATH = r"E:\Trustworthy_AI_Cybersecurity\models\best_mlp_model.keras"

RESULTS_DIR = r"E:\Trustworthy_AI_Cybersecurity\results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 2. LOAD TEST DATA
# ============================================================

print("=" * 60)
print("MLP MODEL EVALUATION")
print("=" * 60)

print("\nLoading test dataset...")

X_test = np.load(
    os.path.join(DATA_DIR, "X_test.npy")
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_test.npy")
)

print("X_test Shape:", X_test.shape)
print("y_test Shape:", y_test.shape)


# ============================================================
# 3. LOAD LABEL MAPPING
# ============================================================

mapping_path = os.path.join(
    DATA_DIR,
    "label_mapping.json"
)

with open(mapping_path, "r", encoding="utf-8") as file:
    label_mapping = json.load(file)

class_names = [
    name for name, index in
    sorted(label_mapping.items(), key=lambda item: item[1])
]

class_ids = list(range(len(class_names)))

print("\nClasses:")
for index, name in enumerate(class_names):
    print(index, ":", name)


# ============================================================
# 4. LOAD BEST MODEL
# ============================================================

print("\nLoading best MLP model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# 5. PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

y_prob = model.predict(
    X_test,
    batch_size=1024,
    verbose=1
)

y_pred = np.argmax(y_prob, axis=1)

print("Predictions completed.")


# ============================================================
# 6. CALCULATE METRICS
# ============================================================

print("\nCalculating evaluation metrics...")

accuracy = accuracy_score(y_test, y_pred)

precision_macro = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall_macro = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

f1_macro = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

precision_weighted = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall_weighted = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1_weighted = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


# ============================================================
# 7. PRINT OVERALL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("OVERALL TEST RESULTS")
print("=" * 60)

print(f"Accuracy:          {accuracy:.4f}")
print(f"Macro Precision:   {precision_macro:.4f}")
print(f"Macro Recall:      {recall_macro:.4f}")
print(f"Macro F1-score:    {f1_macro:.4f}")

print("\nWeighted Metrics:")

print(f"Weighted Precision: {precision_weighted:.4f}")
print(f"Weighted Recall:    {recall_weighted:.4f}")
print(f"Weighted F1-score:  {f1_weighted:.4f}")


# ============================================================
# 8. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    y_test,
    y_pred,
    labels=class_ids,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

print(report_df.round(4).to_string())

report_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "mlp_classification_report.csv"
    )
)


# ============================================================
# 9. CONFUSION MATRIX
# ============================================================

print("\nGenerating Confusion Matrix...")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_ids
)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

cm_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "mlp_confusion_matrix.csv"
    )
)

plt.figure(figsize=(14, 11))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("MLP Confusion Matrix - Test Dataset")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "mlp_confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 10. SAVE OVERALL METRICS
# ============================================================

metrics = {
    "accuracy": float(accuracy),
    "macro_precision": float(precision_macro),
    "macro_recall": float(recall_macro),
    "macro_f1": float(f1_macro),
    "weighted_precision": float(precision_weighted),
    "weighted_recall": float(recall_weighted),
    "weighted_f1": float(f1_weighted)
}

with open(
    os.path.join(
        RESULTS_DIR,
        "mlp_test_metrics.json"
    ),
    "w"
) as file:
    json.dump(metrics, file, indent=4)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("MODEL EVALUATION COMPLETED")
print("=" * 60)

print("Test Accuracy:", round(accuracy, 4))
print("Macro F1-score:", round(f1_macro, 4))
print("Weighted F1-score:", round(f1_weighted, 4))

print("\nSaved Results:")
print("- mlp_classification_report.csv")
print("- mlp_confusion_matrix.csv")
print("- mlp_confusion_matrix.png")
print("- mlp_test_metrics.json")

print("\nSUCCESS!")
