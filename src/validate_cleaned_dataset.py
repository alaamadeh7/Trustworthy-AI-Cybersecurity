from pathlib import Path
import pandas as pd
import numpy as np

# Dataset path
DATA_PATH = Path(
    r"E:\Trustworthy_AI_Cybersecurity\results\clean_dataset.csv.gz"
)

print("=" * 50)
print("CLEANED DATASET VALIDATION")
print("=" * 50)

# Read dataset
df = pd.read_csv(DATA_PATH, compression="gzip")

# Basic information
print("\nDataset Shape:")
print(df.shape)

print("\nNumber of Features:")
print(len(df.columns) - 1)

print("\nColumns:")
print(df.columns.tolist())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Infinite values
numeric_df = df.select_dtypes(include=np.number)

print("\nInfinite Values:")
print(np.isinf(numeric_df).sum().sum())

# Labels
print("\nClass Distribution:")
print(df["Label"].value_counts())

print("\nNumber of Classes:")
print(df["Label"].nunique())

print("\nValidation Completed!")