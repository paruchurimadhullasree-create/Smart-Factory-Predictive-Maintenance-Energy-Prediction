import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import numpy as np


# =========================================================
# 1. PROJECT PATHS
# =========================================================

project_root = Path(__file__).resolve().parent.parent

data_path = (
    project_root
    / "data"
    / "manufacturing_data.csv"
)


# =========================================================
# 2. LOAD DATA
# =========================================================

df = pd.read_csv(data_path)

print("=" * 60)
print("ENERGY CONSUMPTION PREDICTION")
print("=" * 60)

print("\nDataset loaded successfully.")

print("Rows:", len(df))


# =========================================================
# 3. SELECT FEATURES
# =========================================================

# IMPORTANT:
# Energy_Consumption_kWh is the target.
# We do NOT include it as an input feature.

features = [
    "Air_Temperature_C",
    "Process_Temperature_C",
    "Machine_Temperature_C",
    "Rotational_Speed_RPM",
    "Torque_Nm",
    "Tool_Wear_Min",
    "Pressure_Bar",
    "Vibration_mm_s",
    "Production_Rate_units_hr"
]

target = "Energy_Consumption_kWh"


X = df[features]

y = df[target]


print("\nFeatures:")

for feature in features:
    print("-", feature)

print("\nTarget:")
print("-", target)


# =========================================================
# 4. TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


print("\nTraining records:", len(X_train))
print("Testing records :", len(X_test))


# =========================================================
# 5. CREATE REGRESSION MODEL
# =========================================================

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)


# =========================================================
# 6. TRAIN MODEL
# =========================================================

print("\nTraining Random Forest Regressor...")

model.fit(
    X_train,
    y_train
)

print("Training completed.")


# =========================================================
# 7. PREDICTION
# =========================================================

y_pred = model.predict(X_test)


# =========================================================
# 8. EVALUATION
# =========================================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

r2 = r2_score(
    y_test,
    y_pred
)


print("\n" + "=" * 60)
print("ENERGY MODEL PERFORMANCE")
print("=" * 60)

print(f"\nMAE  : {mae:.4f} kWh")
print(f"RMSE : {rmse:.4f} kWh")
print(f"R²   : {r2:.4f}")


# =========================================================
# 9. FEATURE IMPORTANCE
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

print(
    importance.to_string(
        index=False
    )
)


# =========================================================
# 10. SAVE MODEL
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
    / "energy_consumption_model.pkl"
)


feature_path = (
    models_folder
    / "energy_feature_names.pkl"
)


joblib.dump(
    model,
    model_path
)

joblib.dump(
    features,
    feature_path
)


print("\n" + "=" * 60)
print("ENERGY MODEL SAVED SUCCESSFULLY")
print("=" * 60)

print("\nModel:")
print(model_path)

print("\nFeature list:")
print(feature_path)