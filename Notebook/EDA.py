# ==========================================
# Heart Disease Dataset - Exploratory Data Analysis
# Author: Ashutosh Tripathi
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Display Settings
pd.set_option("display.max_columns", None)

# Better Graph Style
sns.set_style("whitegrid")

print("=" * 60)
print("Heart Disease Dataset - EDA")
print("=" * 60)

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("C:/Users\Dell\PycharmProjects\MLOPSAssignment\Data\heart_disease_dataset.csv")

print("\nDataset Loaded Successfully!\n")

# ---------------------------------------------------
# Display First Five Records
# ---------------------------------------------------

print("\nFirst 5 Records\n")
print(df.head())

# ---------------------------------------------------
# Shape
# ---------------------------------------------------

print("\nDataset Shape")
print(df.shape)

# ---------------------------------------------------
# Column Names
# ---------------------------------------------------

print("\nColumns")
print(df.columns)

# ---------------------------------------------------
# Dataset Information
# ---------------------------------------------------

print("\nDataset Information\n")
print(df.info())

# ---------------------------------------------------
# Statistical Summary
# ---------------------------------------------------

print("\nStatistical Summary\n")
print(df.describe())

# ---------------------------------------------------
# Missing Values
# ---------------------------------------------------

print("\nMissing Values\n")
print(df.isnull().sum())

# ---------------------------------------------------
# Duplicate Records
# ---------------------------------------------------

duplicates = df.duplicated().sum()

print("\nDuplicate Records :", duplicates)

if duplicates > 0:
    df = df.drop_duplicates()
    print("Duplicates Removed!")

# ---------------------------------------------------
# Class Distribution
# ---------------------------------------------------

print("\nTarget Distribution\n")
print(df["target"].value_counts())

plt.figure(figsize=(6,4))

sns.countplot(data=df, x="target")

plt.title("Heart Disease Class Distribution")

plt.savefig("C:/Users\Dell\PycharmProjects\MLOPSAssignment\Screenshot/class_distribution.png")

plt.show()

# ---------------------------------------------------
# Histograms
# ---------------------------------------------------

df.hist(figsize=(15,12))

plt.tight_layout()

plt.savefig("C:/Users\Dell\PycharmProjects\MLOPSAssignment\Screenshot/histograms.png")

plt.show()

# ---------------------------------------------------
# Correlation Heatmap
# ---------------------------------------------------

plt.figure(figsize=(12,10))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("C:/Users\Dell\PycharmProjects\MLOPSAssignment\Screenshot/correlation_heatmap.png")

plt.show()

# ---------------------------------------------------
# Boxplot
# ---------------------------------------------------

plt.figure(figsize=(8,5))

sns.boxplot(x=df["chol"])

plt.title("Cholesterol Distribution")

plt.savefig("C:/Users\Dell\PycharmProjects\MLOPSAssignment\Screenshot/chol_boxplot.png")

plt.show()

# ---------------------------------------------------
# Save Clean Dataset
# ---------------------------------------------------

df.to_csv("C:/Users\Dell\PycharmProjects\MLOPSAssignment\Data/heart_cleaned.csv", index=False)

print("\nClean Dataset Saved Successfully!")

print("\nEDA Completed Successfully!")