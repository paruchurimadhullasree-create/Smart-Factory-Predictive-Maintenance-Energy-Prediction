import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


# =========================================================
# 1. LOAD DATASET
# =========================================================

project_root = Path(__file__).resolve().parent.parent

data_path = (
    project_root
    / "data"
    / "manufacturing_data.csv"
)

df = pd.read_csv(data_path)


print("=" * 60)
print("PREDICTIVE MAINTENANCE - MODEL TRAINING")
print("=" * 60)

print("\nDataset loaded successfully.")

print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")


# =========================================================
# 2. SELECT FEATURES
# =========================================================

# IMPORTANT:
# We intentionally DO NOT use:
#
# - Machine_Failure -> target variable
# - Failure_Type -> known only after failure
# - Downtime_Minutes -> post-failure information
# - Bottleneck -> derived partly from downtime
# - Machine_ID -> identifier, not a physical feature

features = [
    "Air_Temperature_C",
    "Process_Temperature_C",
    "Machine_Temperature_C",
    "Rotational_Speed_RPM",
    "Torque_Nm",
    "Tool_Wear_Min",
    "Pressure_Bar",
    "Vibration_mm_s",
    "Energy_Consumption_kWh",
    "Production_Rate_units_hr"
]

target = "Machine_Failure"


X = df[features]

y = df[target]


print("\nFeatures used for prediction:")

for feature in features:
    print("-", feature)


print("\nTarget:")
print("-", target)


# =========================================================
# 3. TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining records:", len(X_train))
print("Testing records :", len(X_test))


# =========================================================
# 4. CREATE RANDOM FOREST MODEL
# =========================================================

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    random_state=42,
    class_weight="balanced"
)


# =========================================================
# 5. TRAIN MODEL
# =========================================================

print("\nTraining Random Forest model...")

model.fit(
    X_train,
    y_train
)

print("Model training completed.")


# =========================================================
# 6. MAKE PREDICTIONS
# =========================================================

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]


# =========================================================
# 7. MODEL EVALUATION
# =========================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

print("\n" + "=" * 60)

print("MODEL PERFORMANCE")

print("=" * 60)

print(f"\nAccuracy : {accuracy:.4f}")

print(f"ROC-AUC  : {roc_auc:.4f}")


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "No Failure",
            "Failure"
        ]
    )
)


print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)


# =========================================================
# 8. FEATURE IMPORTANCE
# =========================================================

importance = pd.DataFrame({

    "Feature": features,

    "Importance": model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)


print("\nFeature Importance:")

print(importance.to_string(index=False))


# =========================================================
# 9. SAVE MODEL
# =========================================================

models_folder = (
    project_root
    / "models"
)

models_folder.mkdir(
    parents=True,
    exist_ok=True
)

model_path = (
    models_folder
    / "machine_failure_model.pkl"
)


joblib.dump(
    model,
    model_path
)


# Save feature names too

feature_path = (
    models_folder
    / "feature_names.pkl"
)

joblib.dump(
    features,
    feature_path
)


print("\n" + "=" * 60)

print("MODEL SAVED SUCCESSFULLY")

print("=" * 60)

print("\nModel:")
print(model_path)

print("\nFeature list:")
print(feature_path)