import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------
# 1. SETTINGS
# ---------------------------------------------------------

np.random.seed(42)

NUMBER_OF_ROWS = 10000

# ---------------------------------------------------------
# 2. GENERATE BASIC MACHINE DATA
# ---------------------------------------------------------

machine_ids = np.random.randint(1, 11, NUMBER_OF_ROWS)

temperature = np.random.normal(70, 8, NUMBER_OF_ROWS)
temperature = np.clip(temperature, 45, 110)

air_temperature = np.random.normal(25, 4, NUMBER_OF_ROWS)
air_temperature = np.clip(air_temperature, 15, 40)

process_temperature = (
    air_temperature
    + 45
    + np.random.normal(0, 3, NUMBER_OF_ROWS)
)

rotational_speed = np.random.normal(1500, 150, NUMBER_OF_ROWS)
rotational_speed = np.clip(rotational_speed, 800, 2200)

torque = np.random.normal(40, 8, NUMBER_OF_ROWS)
torque = np.clip(torque, 10, 70)

tool_wear = np.random.uniform(0, 250, NUMBER_OF_ROWS)

pressure = np.random.normal(5, 0.7, NUMBER_OF_ROWS)
pressure = np.clip(pressure, 2, 8)

vibration = np.random.normal(4, 1.2, NUMBER_OF_ROWS)
vibration = np.clip(vibration, 0.5, 9)

# ---------------------------------------------------------
# 3. ENERGY CONSUMPTION
# ---------------------------------------------------------

energy_consumption = (
    2
    + (rotational_speed / 1000) * 1.5
    + (torque * 0.08)
    + (temperature * 0.015)
    + np.random.normal(0, 0.5, NUMBER_OF_ROWS)
)

energy_consumption = np.clip(
    energy_consumption,
    2,
    15
)

# ---------------------------------------------------------
# 4. PRODUCTION RATE
# ---------------------------------------------------------

production_rate = (
    100
    + (rotational_speed - 1500) * 0.03
    - (temperature - 70) * 0.4
    - vibration * 2
    - tool_wear * 0.03
    + np.random.normal(0, 5, NUMBER_OF_ROWS)
)

production_rate = np.clip(
    production_rate,
    20,
    150
)

# ---------------------------------------------------------
# 5. MACHINE FAILURE LOGIC
# ---------------------------------------------------------

# Normalize important machine-condition variables.
# Higher values indicate greater machine stress.

temperature_risk = (
    temperature - 70
) / 8

vibration_risk = (
    vibration - 4
) / 1.2

tool_wear_risk = (
    tool_wear - 125
) / 72

pressure_risk = (
    pressure - 5
) / 0.7

torque_risk = (
    torque - 40
) / 8


# Combine the risk factors.

failure_score = (
    -1.7
    + 0.9 * temperature_risk
    + 1.1 * vibration_risk
    + 0.9 * tool_wear_risk
    + 0.6 * pressure_risk
    + 0.5 * torque_risk
    + np.random.normal(0, 0.3, NUMBER_OF_ROWS)
)


# Convert score into probability using
# the logistic/sigmoid function.

failure_probability = (
    1 / (1 + np.exp(-failure_score))
)


# Generate final failure label.

machine_failure = (
    np.random.random(NUMBER_OF_ROWS)
    < failure_probability
).astype(int)

# ---------------------------------------------------------
# 6. FAILURE TYPES
# ---------------------------------------------------------

failure_types = []

for failure in machine_failure:

    if failure == 0:
        failure_types.append("No Failure")

    else:
        failure_types.append(
            np.random.choice(
                [
                    "Overheating",
                    "Excessive Vibration",
                    "High Pressure",
                    "Tool Wear",
                    "Mechanical Failure"
                ]
            )
        )

# ---------------------------------------------------------
# 7. DOWNTIME
# ---------------------------------------------------------

downtime_minutes = np.where(
    machine_failure == 1,
    np.random.randint(15, 180, NUMBER_OF_ROWS),
    np.random.randint(0, 10, NUMBER_OF_ROWS)
)

# ---------------------------------------------------------
# 8. BOTTLENECK INDICATOR
# ---------------------------------------------------------

bottleneck_score = (
    vibration * 2
    + tool_wear * 0.02
    + downtime_minutes * 0.05
    + (energy_consumption * 0.5)
)

bottleneck = np.where(
    bottleneck_score > 15,
    1,
    0
)

# ---------------------------------------------------------
# 9. CREATE DATAFRAME
# ---------------------------------------------------------

data = pd.DataFrame({

    "Machine_ID": machine_ids,

    "Air_Temperature_C": air_temperature,

    "Process_Temperature_C": process_temperature,

    "Machine_Temperature_C": temperature,

    "Rotational_Speed_RPM": rotational_speed,

    "Torque_Nm": torque,

    "Tool_Wear_Min": tool_wear,

    "Pressure_Bar": pressure,

    "Vibration_mm_s": vibration,

    "Energy_Consumption_kWh": energy_consumption,

    "Production_Rate_units_hr": production_rate,

    "Downtime_Minutes": downtime_minutes,

    "Machine_Failure": machine_failure,

    "Failure_Type": failure_types,

    "Bottleneck": bottleneck
})

# ---------------------------------------------------------
# 10. ROUND NUMERICAL VALUES
# ---------------------------------------------------------

numeric_columns = data.select_dtypes(
    include=[np.number]
).columns

data[numeric_columns] = data[numeric_columns].round(2)

# ---------------------------------------------------------
# 11. SAVE DATASET
# ---------------------------------------------------------

project_root = Path(__file__).resolve().parent.parent

data_folder = project_root / "data"

data_folder.mkdir(
    parents=True,
    exist_ok=True
)

file_path = data_folder / "manufacturing_data.csv"

data.to_csv(
    file_path,
    index=False
)

# ---------------------------------------------------------
# 12. DISPLAY INFORMATION
# ---------------------------------------------------------

print("=" * 60)

print("SMART FACTORY DATASET GENERATED SUCCESSFULLY")

print("=" * 60)

print(f"\nNumber of records : {len(data)}")

print(f"Number of columns : {len(data.columns)}")

print(f"\nSaved to:")

print(file_path)

print("\nDataset preview:")

print(data.head())

print("\nMachine failure distribution:")

print(data["Machine_Failure"].value_counts())

print("\nFailure percentage:")

print(
    round(
        data["Machine_Failure"].mean() * 100,
        2
    ),
    "%"
)

print("\nDataset information:")

print(data.info())