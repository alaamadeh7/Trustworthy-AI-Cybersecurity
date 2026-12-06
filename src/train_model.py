
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)


# ============================================================
# 1. SETTINGS
# ============================================================

DATA_DIR = r"E:\Trustworthy_AI_Cybersecurity\processed"

MODEL_DIR = r"E:\Trustworthy_AI_Cybersecurity\models"

RESULTS_DIR = r"E:\Trustworthy_AI_Cybersecurity\results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

RANDOM_STATE = 42

EPOCHS = 50
BATCH_SIZE = 1024
MAX_CLASS_WEIGHT = 20.0

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


# ============================================================
# 2. LOAD PROCESSED DATA
# ============================================================

print("=" * 60)
print("MLP MODEL TRAINING")
print("=" * 60)

print("\nLoading processed datasets...")

X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))

y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))

print("X_train:", X_train.shape)
print("X_val:", X_val.shape)

print("\nData loaded successfully.")


# ============================================================
# 3. CLASS WEIGHTS
# ============================================================

print("\nCalculating Class Weights...")

classes, counts = np.unique(
    y_train,
    return_counts=True
)

number_of_classes = len(classes)
total_samples = len(y_train)

class_weights = {}

for class_id, count in zip(classes, counts):

    weight = np.sqrt(
        total_samples / (number_of_classes * count)
    )

    weight = min(weight, MAX_CLASS_WEIGHT)

    class_weights[int(class_id)] = float(weight)

print("\nClass Weights:")

for class_id, weight in class_weights.items():
    print(f"Class {class_id}: {weight:.4f}")

with open(
    os.path.join(RESULTS_DIR, "class_weights.json"),
    "w"
) as file:
    json.dump(class_weights, file, indent=4)


# ============================================================
# 4. BUILD MLP MODEL
# ============================================================

print("\nBuilding MLP Model...")

model = Sequential([

    Input(shape=(X_train.shape[1],)),

    Dense(
        512,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),
    BatchNormalization(),
    Dropout(0.4),

    Dense(
        256,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),
    BatchNormalization(),
    Dropout(0.3),

    Dense(
        128,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),
    BatchNormalization(),
    Dropout(0.2),

    Dense(
        64,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),
    BatchNormalization(),
    Dropout(0.2),

    Dense(
        10,
        activation="softmax"
    )
])


# ============================================================
# 5. COMPILE MODEL
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)

print("\nModel Summary:")
model.summary()


# ============================================================
# 6. CALLBACKS
# ============================================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001,
        verbose=1
    ),

    ModelCheckpoint(
        filepath=os.path.join(
            MODEL_DIR,
            "best_mlp_model.keras"
        ),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]


# ============================================================
# 7. TRAIN MODEL
# ============================================================

print("\nStarting Model Training...")

history = model.fit(

    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# 8. SAVE FINAL MODEL
# ============================================================

print("\nSaving Final Model...")

model.save(
    os.path.join(
        MODEL_DIR,
        "final_mlp_model.keras"
    )
)


# ============================================================
# 9. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "mlp_training_history.csv"
    ),
    index=False
)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print("Best Validation Accuracy:",
      round(max(history.history["val_accuracy"]), 4))

print("Best Validation Loss:",
      round(min(history.history["val_loss"]), 4))

print("\nSaved Models:")
print("- best_mlp_model.keras")
print("- final_mlp_model.keras")

print("\nTraining History:")
print("- mlp_training_history.csv")

print("\nSUCCESS!")
