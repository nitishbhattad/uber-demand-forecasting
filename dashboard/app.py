import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# ------------------------------------------------------------
# Page Configuration
# ------------------------------------------------------------

st.set_page_config(
    page_title="NYC Taxi Demand Insights",
    page_icon="🚕",
    layout="wide"
)

# ------------------------------------------------------------
# Title & Introduction
# ------------------------------------------------------------

st.title("🚕 NYC Taxi Demand Insights Dashboard")

st.markdown("""
This dashboard shows how taxi demand behaved in a selected NYC area  
and how accurately we were able to predict it.

Use the filters on the left to explore different areas and time periods.
""")

# ------------------------------------------------------------
# Load Data
# ------------------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_parquet("../data/test_predictions.parquet")
    zones = pd.read_csv("../data/taxi_zone_lookup.csv")
    return df, zones

df, zones_lookup = load_data()

df["date"] = pd.to_datetime(df["date"])

# ------------------------------------------------------------
# Merge Zone Names
# ------------------------------------------------------------

zones_lookup = zones_lookup.rename(columns={"LocationID": "PULocationID"})

df = df.merge(
    zones_lookup[["PULocationID", "Zone", "Borough"]],
    on="PULocationID",
    how="left"
)

# ------------------------------------------------------------
# Sidebar Filters
# ------------------------------------------------------------

st.sidebar.header("Filters")

# ------------------------------------------------------------
# Clean Zone Options (Create Zone Dropdown Properly)
# ------------------------------------------------------------

zone_options = df[["PULocationID", "Zone", "Borough"]].drop_duplicates()
zone_options = zone_options.dropna(subset=["Zone", "Borough"])

zone_options["Zone"] = zone_options["Zone"].astype(str)
zone_options["Borough"] = zone_options["Borough"].astype(str)

zone_options["DisplayName"] = (
    zone_options["Zone"] + " (" + zone_options["Borough"] + ")"
)

zone_options = zone_options.sort_values("DisplayName")

# Create mapping
zone_dict = dict(zip(zone_options["DisplayName"], zone_options["PULocationID"]))

# Dropdown
selected_display_name = st.sidebar.selectbox(
    "Choose Area",
    zone_options["DisplayName"]
)

selected_zone_id = zone_dict[selected_display_name]

# Create zone-specific dataframe
zone_df = df[df["PULocationID"] == selected_zone_id]

# ------------------------------------------------------------
# Date Range Filter
# ------------------------------------------------------------

min_date = zone_df["date"].min().date()
max_date = zone_df["date"].max().date()

date_range = st.sidebar.date_input(
    "Choose Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(date_range) == 2:
    start_date, end_date = date_range

    zone_df = zone_df[
        (zone_df["date"] >= pd.to_datetime(start_date)) &
        (zone_df["date"] <= pd.to_datetime(end_date))
    ]
else:
    st.warning("Please select both start and end dates.")
    st.stop()

if zone_df.empty:
    st.error("No data available for selected filters.")
    st.stop()

# ------------------------------------------------------------
# Area Title Section
# ------------------------------------------------------------

st.markdown(f"## 📍 {selected_display_name}")

# ------------------------------------------------------------
# Key Metrics
# ------------------------------------------------------------

st.markdown("## 📊 Area Performance Overview")

total_rides = int(zone_df["ride_count"].sum())
avg_hourly = round(zone_df["ride_count"].mean(), 1)
mae = mean_absolute_error(zone_df["ride_count"], zone_df["prediction"])
rmse = np.sqrt(mean_squared_error(zone_df["ride_count"], zone_df["prediction"]))

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Rides", total_rides)

with col2:
    st.metric("Average Hourly Demand", avg_hourly)

with col3:
    st.metric("Average Prediction Error", round(mae, 2))

with col4:
    st.metric("Forecast Stability Score", round(rmse, 2))

# ------------------------------------------------------------
# Accuracy Explanation
# ------------------------------------------------------------

st.markdown("### 📈 How Accurate Were the Predictions?")

if mae < 5:
    st.success("The forecast was highly accurate. Predicted demand closely matched actual ride activity.")
elif mae < 10:
    st.info("The forecast was reasonably accurate with moderate variation from actual demand.")
else:
    st.warning("There were noticeable differences between predicted and actual demand.")

# ------------------------------------------------------------
# Demand Trend Chart
# ------------------------------------------------------------

st.markdown("## 📉 Actual Ride Demand vs Forecast")

st.markdown("""
- **Blue Line** → Actual number of rides  
- **Orange Line** → Forecasted number of rides  
""")

fig = px.line(zone_df, x="date", y="ride_count",
              labels={"ride_count": "Actual Ride Demand"},
              color_discrete_sequence=["blue"])

fig.add_scatter(
    x=zone_df["date"],
    y=zone_df["prediction"],
    mode="lines",
    name="Forecasted Demand",
    line=dict(color="orange", width=3)
)

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Number of Rides",
    legend_title="",
    hovermode="x unified"
)

st.plotly_chart(fig, use_container_width=True)




# ------------------------------------------------------------
# Demand Distribution
# ------------------------------------------------------------

st.markdown("## 📊 Demand Distribution")

hist_fig = px.histogram(
    zone_df,
    x="ride_count",
    nbins=20,
    labels={"ride_count": "Number of Rides"},
)

st.plotly_chart(hist_fig, use_container_width=True)

# ------------------------------------------------------------
# Operational Insight
# ------------------------------------------------------------

st.markdown("## 💡 Key Operational Insight")

if "hour" in zone_df.columns:
    peak_hour = zone_df.groupby("hour")["ride_count"].mean().idxmax()
    st.write(
        f"In **{selected_display_name}**, ride demand is typically highest around "
        f"**{peak_hour}:00 hours**. This insight can help improve driver allocation "
        "and reduce passenger wait times."
    )
else:
    st.write("Hourly data not available for peak hour analysis.")

# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------

st.markdown("---")
st.markdown(
    "Developed by Nitish Bhattad | NYC Taxi Demand Forecasting Project | 2026"
)
