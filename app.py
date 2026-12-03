import streamlit as st
import pandas as pd
import joblib
import io

from pathlib import Path


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Smart Factory Analytics",
    page_icon="🏭",
    layout="wide"
)


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "manufacturing_data.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "machine_failure_model.pkl"
)

FEATURE_PATH = (
    PROJECT_ROOT
    / "models"
    / "feature_names.pkl"
)
ENERGY_MODEL_PATH = (
    PROJECT_ROOT 
    / "models" 
    / "energy_consumption_model.pkl"
)
ENERGY_FEATURE_PATH = (
    PROJECT_ROOT
    / "models"
    / "energy_feature_names.pkl"
)


# =========================================================
# LOAD DATA AND MODEL
# =========================================================

@st.cache_data
def load_data():

    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURE_PATH)
    return model, features

@st.cache_resource
def load_energy_model():
    energy_model = joblib.load(ENERGY_MODEL_PATH)
    energy_features = joblib.load(ENERGY_FEATURE_PATH)
    return energy_model, energy_features


df = load_data()

model, features = load_model()
energy_model, energy_features = load_energy_model()


# =========================================================
# TITLE
# =========================================================

st.title("🏭 Smart Factory Analytics System")

st.markdown(
    """
    **AI-powered predictive maintenance and manufacturing
    analytics using Machine Learning**
    """
)


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Failure Prediction",
        "Energy Prediction",
        "Production & Bottleneck Analysis",
        "Smart Factory Insights",
        "Machine Analysis"
    ]
)


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.header("📊 Factory Overview")


    # -----------------------------------------------------
    # KPI CALCULATIONS
    # -----------------------------------------------------

    total_records = len(df)

    total_failures = int(
        df["Machine_Failure"].sum()
    )

    failure_rate = (
        total_failures
        / total_records
        * 100
    )

    avg_energy = (
        df["Energy_Consumption_kWh"]
        .mean()
    )

    avg_production = (
        df["Production_Rate_units_hr"]
        .mean()
    )


    # -----------------------------------------------------
    # KPI DISPLAY
    # -----------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)


    col1.metric(
        "Total Records",
        f"{total_records:,}"
    )


    col2.metric(
        "Machine Failures",
        f"{total_failures:,}"
    )


    col3.metric(
        "Failure Rate",
        f"{failure_rate:.2f}%"
    )


    col4.metric(
        "Avg Energy",
        f"{avg_energy:.2f} kWh"
    )


    st.divider()
    # -----------------------------------------------------
    # FACTORY HEALTH SCORE
    # -----------------------------------------------------

    st.subheader("🏥 Factory Health Score")

    # Failure component
    failure_score = max(
        0,
        100 - failure_rate * 2
    )

    # Downtime component
    average_downtime = df[
        "Downtime_Minutes"
    ].mean()

    downtime_score = max(
        0,
        100 - average_downtime * 2
    )

    # Bottleneck component
    bottleneck_rate = (
        df["Bottleneck"].mean() * 100
    )

    bottleneck_score = max(
        0,
        100 - bottleneck_rate
    )

    # Production component
    average_production = df[
        "Production_Rate_units_hr"
    ].mean()

    production_score = min(
        100,
        average_production
    )

    # Overall health score
    factory_health_score = (
        failure_score * 0.30
        + downtime_score * 0.25
        + bottleneck_score * 0.20
        + production_score * 0.25
    )

    st.metric(
        "Overall Factory Health Score",
        f"{factory_health_score:.1f} / 100"
    )

    st.progress(
        int(factory_health_score)
    )

    if factory_health_score >= 80:

        st.success(
            "🟢 Factory condition: Healthy"
        )

    elif factory_health_score >= 60:

        st.warning(
            "🟡 Factory condition: Needs Attention"
        )

    else:

        st.error(
            "🔴 Factory condition: Critical"
        )


    # -----------------------------------------------------
    # FAILURE DISTRIBUTION
    # -----------------------------------------------------

    st.subheader("Machine Failure Distribution")

    failure_counts = (
        df["Machine_Failure"]
        .value_counts()
        .rename(
            {
                0: "No Failure",
                1: "Failure"
            }
        )
    )

    st.bar_chart(
        failure_counts
    )


    # -----------------------------------------------------
    # PRODUCTION ANALYSIS
    # -----------------------------------------------------

    st.subheader("Production Rate")

    st.line_chart(
        df[
            "Production_Rate_units_hr"
        ].head(200)
    )


    # -----------------------------------------------------
    # ENERGY ANALYSIS
    # -----------------------------------------------------

    st.subheader("Energy Consumption")

    st.line_chart(
        df[
            "Energy_Consumption_kWh"
        ].head(200)
    )
    # -----------------------------------------------------
    # DOWNLOAD FACTORY REPORT
    # -----------------------------------------------------

    st.divider()

    st.subheader("📥 Download Factory Report")

    report = df[
        [
            "Machine_ID",
            "Air_Temperature_C",
            "Process_Temperature_C",
            "Machine_Temperature_C",
            "Rotational_Speed_RPM",
            "Torque_Nm",
            "Tool_Wear_Min",
            "Pressure_Bar",
            "Vibration_mm_s",
            "Energy_Consumption_kWh",
            "Production_Rate_units_hr",
            "Downtime_Minutes",
            "Machine_Failure",
            "Failure_Type",
            "Bottleneck"
        ]
    ]

    csv_data = report.to_csv(index=False)

    st.download_button(
        label="📥 Download Factory Data (CSV)",
        data=csv_data,
        file_name="smart_factory_report.csv",
        mime="text/csv"
    )
# =========================================================
# FAILURE PREDICTION
# =========================================================

elif page == "Failure Prediction":

    st.header("🤖 Machine Failure Prediction")

    st.write(
        "Enter current machine sensor values "
        "to estimate failure probability."
    )


    # -----------------------------------------------------
    # INPUTS
    # -----------------------------------------------------

    col1, col2 = st.columns(2)


    with col1:

        air_temperature = st.number_input(
            "Air Temperature (°C)",
            min_value=15.0,
            max_value=40.0,
            value=25.0
        )


        process_temperature = st.number_input(
            "Process Temperature (°C)",
            min_value=55.0,
            max_value=90.0,
            value=70.0
        )


        machine_temperature = st.number_input(
            "Machine Temperature (°C)",
            min_value=45.0,
            max_value=110.0,
            value=70.0
        )


        rotational_speed = st.number_input(
            "Rotational Speed (RPM)",
            min_value=800.0,
            max_value=2200.0,
            value=1500.0
        )


        torque = st.number_input(
            "Torque (Nm)",
            min_value=10.0,
            max_value=70.0,
            value=40.0
        )


    with col2:

        tool_wear = st.number_input(
            "Tool Wear (minutes)",
            min_value=0.0,
            max_value=250.0,
            value=50.0
        )


        pressure = st.number_input(
            "Pressure (bar)",
            min_value=2.0,
            max_value=8.0,
            value=5.0
        )


        vibration = st.number_input(
            "Vibration (mm/s)",
            min_value=0.5,
            max_value=9.0,
            value=4.0
        )


        energy = st.number_input(
            "Energy Consumption (kWh)",
            min_value=2.0,
            max_value=15.0,
            value=7.0
        )


        production_rate = st.number_input(
            "Production Rate (units/hour)",
            min_value=20.0,
            max_value=150.0,
            value=100.0
        )


    # -----------------------------------------------------
    # PREDICTION BUTTON
    # -----------------------------------------------------

    if st.button(
        "🔍 Predict Machine Failure",
        type="primary"
    ):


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


        probability = (
            model.predict_proba(
                input_data[features]
            )[0][1]
        )


        prediction = model.predict(
            input_data[features]
        )[0]


        probability_percentage = (
            probability * 100
        )


        st.divider()


        # -------------------------------------------------
        # RESULT
        # -------------------------------------------------

        st.subheader(
            "Prediction Result"
        )


        st.metric(
            "Failure Probability",
            f"{probability_percentage:.2f}%"
        )


        if prediction == 1:

            st.error(
                "⚠️ MACHINE FAILURE RISK DETECTED"
            )

            st.warning(
                "Recommended Action: "
                "Inspect the machine and "
                "schedule preventive maintenance."
            )

        else:

            st.success(
                "✅ MACHINE CONDITION: NORMAL"
            )

            st.info(
                "Recommended Action: "
                "Continue normal monitoring."
            )


# =========================================================
# ENERGY PREDICTION
# =========================================================

elif page == "Energy Prediction":

    st.header("⚡ Energy Consumption Prediction")

    st.write(
        "Enter machine operating conditions "
        "to predict energy consumption."
    )

    # -----------------------------------------------------
    # INPUTS
    # -----------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        air_temp = st.number_input(
            "Air Temperature (°C)",
            min_value=20.0,
            max_value=45.0,
            value=30.0
        )

        process_temp = st.number_input(
            "Process Temperature (°C)",
            min_value=60.0,
            max_value=90.0,
            value=75.0
        )

        machine_temp = st.number_input(
            "Machine Temperature (°C)",
            min_value=50.0,
            max_value=100.0,
            value=72.0
        )

        rpm = st.number_input(
            "Rotational Speed (RPM)",
            min_value=1000.0,
            max_value=2000.0,
            value=1500.0
        )

        torque = st.number_input(
            "Torque (Nm)",
            min_value=20.0,
            max_value=60.0,
            value=40.0
        )

    with col2:

        tool_wear = st.number_input(
            "Tool Wear (minutes)",
            min_value=0.0,
            max_value=250.0,
            value=50.0
        )

        pressure = st.number_input(
            "Pressure (bar)",
            min_value=3.0,
            max_value=8.0,
            value=5.0
        )

        vibration = st.number_input(
            "Vibration (mm/s)",
            min_value=1.0,
            max_value=8.0,
            value=3.0
        )

        production_rate = st.number_input(
            "Production Rate (units/hour)",
            min_value=50.0,
            max_value=150.0,
            value=100.0
        )

    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    if st.button(
        "⚡ Predict Energy Consumption",
        type="primary"
    ):

        input_data = pd.DataFrame([{

            "Air_Temperature_C":
                air_temp,

            "Process_Temperature_C":
                process_temp,

            "Machine_Temperature_C":
                machine_temp,

            "Rotational_Speed_RPM":
                rpm,

            "Torque_Nm":
                torque,

            "Tool_Wear_Min":
                tool_wear,

            "Pressure_Bar":
                pressure,

            "Vibration_mm_s":
                vibration,

            "Production_Rate_units_hr":
                production_rate

        }])

        input_data = input_data[
            energy_features
        ]

        prediction = energy_model.predict(
            input_data
        )[0]

        st.divider()

        st.subheader(
            "Energy Prediction Result"
        )

        st.metric(
            "Predicted Energy Consumption",
            f"{prediction:.2f} kWh"
        )

        st.success(
            "✅ Energy consumption prediction completed."
        )
# =========================================================
# PRODUCTION & BOTTLENECK ANALYSIS
# =========================================================

elif page == "Production & Bottleneck Analysis":

    st.header("🏭 Production & Bottleneck Analysis")

    st.write(
        "Analyze machine production performance, "
        "downtime, and identify potential bottlenecks."
    )

    # -----------------------------------------------------
    # OVERALL PRODUCTION KPIs
    # -----------------------------------------------------

    total_production = df[
        "Production_Rate_units_hr"
    ].mean()

    average_downtime = df[
        "Downtime_Minutes"
    ].mean()

    bottleneck_count = (
        df["Bottleneck"] == 1
    ).sum()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Production Rate",
        f"{total_production:.2f} units/hr"
    )

    col2.metric(
        "Average Downtime",
        f"{average_downtime:.2f} min"
    )

    col3.metric(
        "Bottleneck Records",
        f"{bottleneck_count:,}"
    )

    st.divider()

    # -----------------------------------------------------
    # MACHINE-WISE PRODUCTION
    # -----------------------------------------------------

    st.subheader("📊 Machine-wise Production Rate")

    machine_production = (
        df.groupby("Machine_ID")[
            "Production_Rate_units_hr"
        ]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(machine_production)

    # -----------------------------------------------------
    # MACHINE-WISE DOWNTIME
    # -----------------------------------------------------

    st.subheader("⏱️ Machine-wise Downtime")

    machine_downtime = (
        df.groupby("Machine_ID")[
            "Downtime_Minutes"
        ]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(machine_downtime)

    # -----------------------------------------------------
    # BOTTLENECK ANALYSIS
    # -----------------------------------------------------

    st.subheader("⚠️ Bottleneck Analysis")

    bottleneck_data = (
        df.groupby("Machine_ID")[
            "Bottleneck"
        ]
        .sum()
        .sort_values(ascending=False)
    )

    st.bar_chart(bottleneck_data)

    # -----------------------------------------------------
    # TOP BOTTLENECK MACHINES
    # -----------------------------------------------------

    st.subheader("🚨 Top Bottleneck Machines")

    top_bottlenecks = (
        bottleneck_data
        .head(10)
        .reset_index()
    )

    top_bottlenecks.columns = [
        "Machine ID",
        "Bottleneck Count"
    ]

    st.dataframe(
        top_bottlenecks,
        use_container_width=True
    )
# =========================================================
# SMART FACTORY INSIGHTS
# =========================================================

elif page == "Smart Factory Insights":

    st.header("🧠 Smart Factory Insights")

    st.write(
        "Automatically identify machines that require "
        "attention based on production, downtime, failures, "
        "energy consumption, and bottlenecks."
    )

    # -----------------------------------------------------
    # MACHINE SUMMARY
    # -----------------------------------------------------

    machine_summary = (
        df.groupby("Machine_ID")
        .agg(
            Average_Production=(
                "Production_Rate_units_hr",
                "mean"
            ),
            Average_Downtime=(
                "Downtime_Minutes",
                "mean"
            ),
            Failure_Count=(
                "Machine_Failure",
                "sum"
            ),
            Average_Energy=(
                "Energy_Consumption_kWh",
                "mean"
            ),
            Bottleneck_Count=(
                "Bottleneck",
                "sum"
            )
        )
        .reset_index()
    )

    # -----------------------------------------------------
    # FACTORY KPIs
    # -----------------------------------------------------

    high_failure_machine = machine_summary.loc[
        machine_summary["Failure_Count"].idxmax()
    ]

    high_energy_machine = machine_summary.loc[
        machine_summary["Average_Energy"].idxmax()
    ]

    high_downtime_machine = machine_summary.loc[
        machine_summary["Average_Downtime"].idxmax()
    ]

    low_production_machine = machine_summary.loc[
        machine_summary["Average_Production"].idxmin()
    ]

    high_bottleneck_machine = machine_summary.loc[
        machine_summary["Bottleneck_Count"].idxmax()
    ]

    # -----------------------------------------------------
    # INSIGHT CARDS
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "⚠️ Highest Failure Machine",
        high_failure_machine["Machine_ID"]
    )

    col2.metric(
        "⚡ Highest Energy Machine",
        high_energy_machine["Machine_ID"]
    )

    col3.metric(
        "⏱️ Highest Downtime Machine",
        high_downtime_machine["Machine_ID"]
    )

    col4, col5 = st.columns(2)

    col4.metric(
        "📉 Lowest Production Machine",
        low_production_machine["Machine_ID"]
    )

    col5.metric(
        "🚨 Highest Bottleneck Machine",
        high_bottleneck_machine["Machine_ID"]
    )

    st.divider()

    # -----------------------------------------------------
    # DETAILED INSIGHTS
    # -----------------------------------------------------

    st.subheader("📌 Factory Insights")

    st.info(
        f"⚠️ Machine {high_failure_machine['Machine_ID']} "
        f"has the highest number of recorded failures "
        f"({int(high_failure_machine['Failure_Count'])})."
    )

    st.warning(
        f"⚡ Machine {high_energy_machine['Machine_ID']} "
        f"has the highest average energy consumption "
        f"({high_energy_machine['Average_Energy']:.2f} kWh)."
    )

    st.warning(
        f"⏱️ Machine {high_downtime_machine['Machine_ID']} "
        f"has the highest average downtime "
        f"({high_downtime_machine['Average_Downtime']:.2f} minutes)."
    )

    st.info(
        f"📉 Machine {low_production_machine['Machine_ID']} "
        f"has the lowest average production rate "
        f"({low_production_machine['Average_Production']:.2f} units/hr)."
    )

    st.error(
        f"🚨 Machine {high_bottleneck_machine['Machine_ID']} "
        f"has the highest number of bottleneck records "
        f"({int(high_bottleneck_machine['Bottleneck_Count'])})."
    )

    st.divider()

    # -----------------------------------------------------
    # MACHINE PERFORMANCE TABLE
    # -----------------------------------------------------

    st.subheader("📊 Machine Performance Summary")

    display_summary = machine_summary.copy()

    display_summary.columns = [
        "Machine ID",
        "Avg Production (units/hr)",
        "Avg Downtime (min)",
        "Failures",
        "Avg Energy (kWh)",
        "Bottlenecks"
    ]

    st.dataframe(
        display_summary,
        use_container_width=True
    )
# =========================================================
# MACHINE ANALYSIS
# =========================================================
elif page == "Machine Analysis":

    st.header("🔧 Machine Analysis")


    # -----------------------------------------------------
    # MACHINE SELECTOR
    # -----------------------------------------------------

    machine_id = st.selectbox(
        "Select Machine",
        sorted(
            df["Machine_ID"]
            .unique()
        )
    )


    machine_data = df[
        df["Machine_ID"] == machine_id
    ]


    # -----------------------------------------------------
    # MACHINE KPIs
    # -----------------------------------------------------

    total_failures = int(
        machine_data[
            "Machine_Failure"
        ].sum()
    )


    average_vibration = (
        machine_data[
            "Vibration_mm_s"
        ].mean()
    )


    average_temperature = (
        machine_data[
            "Machine_Temperature_C"
        ].mean()
    )


    average_energy = (
        machine_data[
            "Energy_Consumption_kWh"
        ].mean()
    )


    col1, col2, col3, col4 = st.columns(4)


    col1.metric(
        "Failures",
        total_failures
    )


    col2.metric(
        "Avg Vibration",
        f"{average_vibration:.2f}"
    )


    col3.metric(
        "Avg Temperature",
        f"{average_temperature:.2f} °C"
    )


    col4.metric(
        "Avg Energy",
        f"{average_energy:.2f} kWh"
    )


    # -----------------------------------------------------
    # SENSOR CHARTS
    # -----------------------------------------------------

    st.subheader(
        "Machine Temperature"
    )

    st.line_chart(
        machine_data[
            "Machine_Temperature_C"
        ]
    )


    st.subheader(
        "Machine Vibration"
    )

    st.line_chart(
        machine_data[
            "Vibration_mm_s"
        ]
    )


    st.subheader(
        "Energy Consumption"
    )

    st.line_chart(
        machine_data[
            "Energy_Consumption_kWh"
        ]
    )
    