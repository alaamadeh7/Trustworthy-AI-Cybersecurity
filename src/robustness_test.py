
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE_DIR = r"E:\Trustworthy_AI_Cybersecurity"

PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

X_TEST_PATH = os.path.join(PROCESSED_DIR, "X_test.npy")
Y_TEST_PATH = os.path.join(PROCESSED_DIR, "y_test.npy")
MODEL_PATH = os.path.join(MODEL_DIR, "best_mlp_model.keras")

os.makedirs(RESULTS_DIR, exist_ok=True)

# Gaussian noise standard deviations
NOISE_LEVELS = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]

BATCH_SIZE = 8192
RANDOM_SEED = 42

NUM_CLASSES = 10

np.random.seed(RANDOM_SEED)


# ============================================================
# 2. LOAD TEST DATA
# ============================================================

print("=" * 60)
print("GAUSSIAN NOISE ROBUSTNESS TEST")
print("=" * 60)

print("\nLoading test dataset...")

X_test = np.load(X_TEST_PATH)
y_test = np.load(Y_TEST_PATH)

print("X_test Shape:", X_test.shape)
print("y_test Shape:", y_test.shape)

print("\nLoading trained MLP model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# 3. ROBUSTNESS TESTING
# ============================================================

print("\nStarting Gaussian Noise Testing...")

rng = np.random.default_rng(RANDOM_SEED)

results = []

total_samples = len(X_test)

for noise_level in NOISE_LEVELS:

    print("\n" + "-" * 50)
    print(f"Testing Noise Level: {noise_level}")
    print("-" * 50)

    all_predictions = []

    # Process data in batches to reduce memory usage
    for start in range(0, total_samples, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total_samples)

        X_batch = X_test[start:end]

        # Add Gaussian noise without modifying original data
        if noise_level > 0:

            noise = rng.normal(
                loc=0.0,
                scale=noise_level,
                size=X_batch.shape
            ).astype(np.float32)

            X_batch_noisy = X_batch + noise

        else:
            X_batch_noisy = X_batch

        # Model prediction
        probabilities = model(
            X_batch_noisy,
            training=False
        ).numpy()

        predictions = np.argmax(probabilities, axis=1)

        all_predictions.append(predictions)

    # Combine batch predictions
    y_pred = np.concatenate(all_predictions)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)

    macro_precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Noise Level": noise_level,
        "Accuracy": accuracy,
        "Macro Precision": macro_precision,
        "Macro Recall": macro_recall,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1
    })

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro Precision:   {macro_precision:.4f}")
    print(f"Macro Recall:      {macro_recall:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Weighted F1:       {weighted_f1:.4f}")


# ============================================================
# 4. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

csv_path = os.path.join(
    RESULTS_DIR,
    "gaussian_noise_robustness.csv"
)

results_df.to_csv(csv_path, index=False)

print("\n" + "=" * 60)
print("ROBUSTNESS TEST RESULTS")
print("=" * 60)

print(results_df.to_string(index=False))


# ============================================================
# 5. CALCULATE PERFORMANCE DROP
# ============================================================

baseline_accuracy = results_df.loc[
    results_df["Noise Level"] == 0.0,
    "Accuracy"
].iloc[0]

baseline_f1 = results_df.loc[
    results_df["Noise Level"] == 0.0,
    "Macro F1"
].iloc[0]

results_df["Accuracy Drop"] = (
    baseline_accuracy - results_df["Accuracy"]
)

results_df["Macro F1 Drop"] = (
    baseline_f1 - results_df["Macro F1"]
)

drop_path = os.path.join(
    RESULTS_DIR,
    "gaussian_noise_performance_drop.csv"
)

results_df.to_csv(drop_path, index=False)


# ============================================================
# 6. VISUALIZE RESULTS
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["Noise Level"],
    results_df["Accuracy"],
    marker="o",
    label="Accuracy"
)

plt.plot(
    results_df["Noise Level"],
    results_df["Macro F1"],
    marker="s",
    label="Macro F1"
)

plt.xlabel("Gaussian Noise Level")
plt.ylabel("Performance Score")

plt.title("MLP Robustness Against Gaussian Noise")

plt.xticks(NOISE_LEVELS)
plt.ylim(0, 1.05)

plt.grid(True)
plt.legend()

plt.tight_layout()

plot_path = os.path.join(
    RESULTS_DIR,
    "gaussian_noise_robustness.png"
)

plt.savefig(plot_path, dpi=300)
plt.close()


# ============================================================
# 7. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("ROBUSTNESS TEST COMPLETED")
print("=" * 60)

print(f"Baseline Accuracy: {baseline_accuracy:.4f}")
print(f"Baseline Macro F1: {baseline_f1:.4f}")

print("\nSaved Files:")
print("- gaussian_noise_robustness.csv")
print("- gaussian_noise_performance_drop.csv")
print("- gaussian_noise_robustness.png")

print("\nSUCCESS!")
