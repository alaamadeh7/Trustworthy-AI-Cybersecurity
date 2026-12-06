
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

DATA_PATH = r"E:\Trustworthy_AI_Cybersecurity\results\feature_reduced_dataset.csv.gz"

OUTPUT_DIR = r"E:\Trustworthy_AI_Cybersecurity\processed"

RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

print("\nLoading reduced dataset...")

df = pd.read_csv(DATA_PATH, compression="gzip")

print("Dataset Shape:", df.shape)

# Separate features and target
X = df.drop(columns=["Label"])
y = df["Label"]

print("Number of Features:", X.shape[1])
print("Number of Classes:", y.nunique())


# ============================================================
# 3. ENCODE TARGET LABELS
# ============================================================

print("\nEncoding target labels...")

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

label_mapping = {
    str(label): int(index)
    for index, label in enumerate(label_encoder.classes_)
}

with open(
    os.path.join(OUTPUT_DIR, "label_mapping.json"),
    "w",
    encoding="utf-8"
) as file:
    json.dump(label_mapping, file, indent=4, ensure_ascii=False)

print("Label Mapping:")
for label, index in label_mapping.items():
    print(f"{label}: {index}")


# ============================================================
# 4. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\nSplitting dataset...")

# 70% Training, 30% Temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y_encoded,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y_encoded
)

# Split the remaining 30% equally:
# 15% Validation, 15% Testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Testing Samples:", len(X_test))


# ============================================================
# 5. LOG TRANSFORMATION
# ============================================================

print("\nChecking feature skewness...")

# Use a sample from training data only
sample_size = min(100_000, len(X_train))

X_sample = X_train.sample(
    n=sample_size,
    random_state=RANDOM_STATE
)

skewness = X_sample.skew()

# Transform only strongly skewed features
log_features = skewness[skewness.abs() > 1].index.tolist()

print("Features selected for Log Transformation:", len(log_features))

print("Applying Signed Log Transformation...")

def signed_log_transform(data, columns):
    data = data.copy()

    for column in columns:
        values = data[column].to_numpy(dtype=np.float64)

        data[column] = (
            np.sign(values) * np.log1p(np.abs(values))
        )

    return data


X_train = signed_log_transform(X_train, log_features)
X_val = signed_log_transform(X_val, log_features)
X_test = signed_log_transform(X_test, log_features)

# Save selected log features
with open(
    os.path.join(OUTPUT_DIR, "log_features.json"),
    "w",
    encoding="utf-8"
) as file:
    json.dump(log_features, file, indent=4)


# ============================================================
# 6. ROBUST SCALING
# ============================================================

print("\nApplying RobustScaler...")

scaler = RobustScaler()

# Fit ONLY on training data
X_train_scaled = scaler.fit_transform(X_train)

# Apply the same scaler to validation and test
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Convert to float32 to reduce memory usage
X_train_scaled = X_train_scaled.astype(np.float32)
X_val_scaled = X_val_scaled.astype(np.float32)
X_test_scaled = X_test_scaled.astype(np.float32)

# Save scaler
joblib.dump(
    scaler,
    os.path.join(OUTPUT_DIR, "robust_scaler.pkl")
)


# ============================================================
# 7. SAVE PROCESSED DATA
# ============================================================

print("\nSaving processed datasets...")

np.save(
    os.path.join(OUTPUT_DIR, "X_train.npy"),
    X_train_scaled
)

np.save(
    os.path.join(OUTPUT_DIR, "X_val.npy"),
    X_val_scaled
)

np.save(
    os.path.join(OUTPUT_DIR, "X_test.npy"),
    X_test_scaled
)

np.save(
    os.path.join(OUTPUT_DIR, "y_train.npy"),
    y_train.astype(np.int32)
)

np.save(
    os.path.join(OUTPUT_DIR, "y_val.npy"),
    y_val.astype(np.int32)
)

np.save(
    os.path.join(OUTPUT_DIR, "y_test.npy"),
    y_test.astype(np.int32)
)


# ============================================================
# 8. SAVE CLASS DISTRIBUTION REPORT
# ============================================================

print("\nCreating class distribution report...")

report = []

for split_name, labels in [
    ("Train", y_train),
    ("Validation", y_val),
    ("Test", y_test)
]:
    counts = pd.Series(labels).value_counts().sort_index()

    for class_index, class_name in enumerate(label_encoder.classes_):
        report.append({
            "Split": split_name,
            "Class": class_name,
            "Encoded Label": class_index,
            "Count": int(counts.get(class_index, 0))
        })

report_df = pd.DataFrame(report)

report_df.to_csv(
    os.path.join(OUTPUT_DIR, "class_distribution_report.csv"),
    index=False
)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("Training Shape:", X_train_scaled.shape)
print("Validation Shape:", X_val_scaled.shape)
print("Testing Shape:", X_test_scaled.shape)

print("\nFeatures:", X_train_scaled.shape[1])
print("Classes:", len(label_encoder.classes_))

print("\nOutput Directory:")
print(OUTPUT_DIR)

print("\nSaved Files:")
print("- X_train.npy / y_train.npy")
print("- X_val.npy / y_val.npy")
print("- X_test.npy / y_test.npy")
print("- robust_scaler.pkl")
print("- label_mapping.json")
print("- log_features.json")
print("- class_distribution_report.csv")

print("\nSUCCESS!")
