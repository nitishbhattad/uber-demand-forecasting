# 🚕 NYC Taxi Demand Forecasting & Mobility Analytics

A zone-level taxi demand forecasting system built using real NYC Taxi & Limousine Commission (TLC) trip data.

This project analyzes historical ride demand patterns and builds a machine learning model to forecast hourly taxi demand at the zone level. A business-friendly dashboard is deployed using Streamlit for interactive evaluation.

---

## 📌 Project Overview

Urban mobility platforms must understand:

- Which areas experience peak ride demand?
- When does demand spike (hourly, daily patterns)?
- How accurately can we forecast short-term demand?
- How can this insight improve driver allocation?

This project simulates a real-world operations analytics scenario using NYC taxi data.

---

## 🗂 Dataset

Source: NYC Taxi & Limousine Commission (TLC) Open Data  
Data Used: Yellow Taxi Trip Records (January 2023)

Key fields:
- Pickup datetime
- Pickup location ID
- Trip distance
- Passenger count
- Fare amount

Data was aggregated to:

> Zone-level hourly ride demand

---

## ⚙️ Methodology

### 1️⃣ Data Engineering
- Parsed timestamps
- Extracted hour, weekday, month
- Removed invalid trips
- Aggregated ride count per zone per hour

### 2️⃣ Feature Engineering
Created time-series features:
- Lag 1 hour
- Lag 24 hours
- Lag 168 hours (previous week same hour)
- Rolling 3-hour average
- Rolling 24-hour average
- Weekend indicator

### 3️⃣ Modeling
Model: XGBoost Regressor  
Train/Test Split: Time-based split (final week held out for testing)

Evaluation Metrics:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

### 4️⃣ Deployment
Streamlit dashboard for:
- Zone selection
- Date range filtering
- Actual vs Forecast visualization
- Business-friendly performance interpretation

---

## 📊 Dashboard Preview

### Area Performance Overview
![Performance Overview](reports/performance_overview.png)

### Demand Forecast Comparison
![Forecast Chart](reports/forecast_chart.png)

---

## 📈 Example Insight

In selected Manhattan zones:

- Average hourly demand: 6–7 rides
- Forecast error: ~3–4 rides per hour
- Peak demand observed in late afternoon / early evening

This insight can support:
- Driver allocation optimization
- Surge pricing planning
- Operational efficiency decisions

---

## 🛠 Tech Stack

- Python
- Pandas
- NumPy
- XGBoost
- Plotly
- Streamlit
- GeoPandas (EDA phase)

---

## 🚀 How to Run

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/uber-demand-forecasting.git
cd uber-demand-forecasting
