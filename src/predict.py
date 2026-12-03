import pandas as pd
import joblib
from pathlib import Path


# =========================================================
# 1. FIND PROJECT PATHS
# =========================================================

project_root = Path(__file__).resolve().parent.parent

model_path = (
    project_root
    / "models"
    / "machine_failure_model.pkl"
)

feature_path = (
    project_root
    / "models"
    / "feature_names.pkl"
)


# =========================================================
# 2. LOAD MODEL
# =========================================================

model = joblib.load(model_path)

features = joblib.load(feature_path)


print("=" * 60)
print("SMART FACTORY - MACHINE FAILURE PREDICTION")
print("=" * 60)


# =========================================================
# 3. GET MACHINE INPUT
# =========================================================

print("\nEnter the current machine measurements.\n")


air_temperature = float(
    input("Air Temperature (°C): ")
)

process_temperature = float(
    input("Process Temperature (°C): ")
)

machine_temperature = float(
    input("Machine Temperature (°C): ")
)

rotational_speed = float(
    input("Rotational Speed (RPM): ")
)

torque = float(
    input("Torque (Nm): ")
)

tool_wear = float(
    input("Tool Wear (minutes): ")
)

pressure = float(
    input("Pressure (bar): ")
)

vibration = float(
    input("Vibration (mm/s): ")
)

energy = float(
    input("Energy Consumption (kWh): ")
)

production_rate = float(
    input("Production Rate (units/hour): ")
)


# =========================================================
# 4. CREATE INPUT DATAFRAME
# =========================================================

input_data = pd.DataFrame([{

    "Air_Temperature_C":
        air_temperature,

    "Process_Temperature_C":
        process_temperature,

    "Machine_Temperature_C":
        machine_temperature,

    "Rotational_Speed_RPM":
        rotational_speed,

    "Torque_Nm":
        torque,

    "Tool_Wear_Min":
        tool_wear,

    "Pressure_Bar":
        pressure,

    "Vibration_mm_s":
        vibration,

    "Energy_Consumption_kWh":
        energy,

    "Production_Rate_units_hr":
        production_rate

}])


# =========================================================
# 5. MAKE PREDICTION
# =========================================================

prediction = model.predict(
    input_data[features]
)[0]


probability = model.predict_proba(
    input_data[features]
)[0][1]


failure_percentage = probability * 100


# =========================================================
# 6. DISPLAY RESULT
# =========================================================

print("\n" + "=" * 60)

print("PREDICTION RESULT")

print("=" * 60)


print(
    f"\nFailure Probability: "
    f"{failure_percentage:.2f}%"
)


if prediction == 1:

    print("\n⚠️ MACHINE FAILURE RISK DETECTED")

    print(
        "Recommended Action: "
        "Inspect the machine and schedule maintenance."
    )

else:

    print("\n✅ MACHINE CONDITION: NORMAL")

    print(
        "Recommended Action: "
        "Continue normal monitoring."
    )


print("\n" + "=" * 60)