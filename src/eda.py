import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# ---------------------------------------------------------
# 1. LOAD DATASET
# ---------------------------------------------------------

project_root = Path(__file__).resolve().parent.parent

file_path = project_root / "data" / "manufacturing_data.csv"

df = pd.read_csv(file_path)


# ---------------------------------------------------------
# 2. BASIC INFORMATION
# ---------------------------------------------------------

print("=" * 60)
print("SMART FACTORY - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())


# ---------------------------------------------------------
# 3. MACHINE FAILURE ANALYSIS
# ---------------------------------------------------------

print("\nMachine Failure Distribution:")
print(df["Machine_Failure"].value_counts())

print("\nMachine Failure Percentage:")
print(
    df["Machine_Failure"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ---------------------------------------------------------
# 4. FAILURE TYPE ANALYSIS
# ---------------------------------------------------------

print("\nFailure Type Distribution:")
print(df["Failure_Type"].value_counts())


# ---------------------------------------------------------
# 5. MACHINE-WISE ANALYSIS
# ---------------------------------------------------------

print("\nMachine-wise Failure Count:")

machine_failures = (
    df.groupby("Machine_ID")["Machine_Failure"]
    .sum()
    .sort_values(ascending=False)
)

print(machine_failures)


# ---------------------------------------------------------
# 6. CORRELATION ANALYSIS
# ---------------------------------------------------------

numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()

print("\nCorrelation with Machine Failure:")

print(
    correlation["Machine_Failure"]
    .sort_values(ascending=False)
)


# ---------------------------------------------------------
# 7. CREATE VISUALIZATIONS
# ---------------------------------------------------------

plots_folder = project_root / "data" / "plots"

plots_folder.mkdir(
    parents=True,
    exist_ok=True
)


# ---------------------------------------------------------
# PLOT 1 - MACHINE FAILURE
# ---------------------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Machine_Failure"
)

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig(
    plots_folder / "machine_failure_distribution.png"
)

plt.close()


# ---------------------------------------------------------
# PLOT 2 - FAILURE TYPES
# ---------------------------------------------------------

plt.figure(figsize=(9, 5))

failure_data = (
    df[df["Failure_Type"] != "No Failure"]
    ["Failure_Type"]
    .value_counts()
)

failure_data.plot(
    kind="bar"
)

plt.title("Failure Type Distribution")
plt.xlabel("Failure Type")
plt.ylabel("Number of Failures")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    plots_folder / "failure_types.png"
)

plt.close()


# ---------------------------------------------------------
# PLOT 3 - TEMPERATURE VS FAILURE
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Machine_Failure",
    y="Machine_Temperature_C"
)

plt.title(
    "Machine Temperature vs Machine Failure"
)

plt.xlabel("Machine Failure")
plt.ylabel("Machine Temperature (°C)")

plt.tight_layout()

plt.savefig(
    plots_folder / "temperature_vs_failure.png"
)

plt.close()


# ---------------------------------------------------------
# PLOT 4 - VIBRATION VS FAILURE
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Machine_Failure",
    y="Vibration_mm_s"
)

plt.title(
    "Machine Vibration vs Machine Failure"
)

plt.xlabel("Machine Failure")
plt.ylabel("Vibration (mm/s)")

plt.tight_layout()

plt.savefig(
    plots_folder / "vibration_vs_failure.png"
)

plt.close()


# ---------------------------------------------------------
# PLOT 5 - CORRELATION HEATMAP
# ---------------------------------------------------------

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    plots_folder / "correlation_heatmap.png"
)

plt.close()


print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nPlots saved inside:")

print(plots_folder)