# Pakistan Air Quality Monitoring & Prediction

An interactive air-quality analytics and monitoring system for 10 major cities in Pakistan, combining historical pollution analysis, weather exploration, and machine learning to predict next-day PM2.5 concentrations.

## Overview

This project analyzes urban air pollution patterns across 10 Pakistani cities using historical air-quality and meteorological data collected through the [Open-Meteo API](https://open-meteo.com/).

It includes a data extraction pipeline, exploratory data analysis, interactive visualizations, and a Streamlit dashboard for monitoring pollution indicators and generating one-day-ahead PM2.5 predictions.

The objective is to make historical air-quality patterns easier to explore and provide a data-driven indication of potential pollution levels for the following day.

## Key Features

- **Multi-City Monitoring:** Explore air-quality patterns across 10 major Pakistani cities.
- **Interactive Geographical Map:** Compare pollution levels and city-level indicators geographically.
- **Historical Analysis:** Examine daily PM2.5 trends, seasonal patterns, and pollution distributions.
- **Weather Exploration:** Investigate relationships between meteorological variables and air pollution.
- **Next-Day Prediction:** Estimate PM2.5 concentrations one day ahead using machine learning.
- **Model Evaluation:** Compare forecasting performance using MAE, RMSE, and R².
- **Pollution Priority Watchlist:** Identify cities that may require closer air-quality monitoring.

## Cities Covered

Faisalabad, Gujranwala, Hyderabad, Islamabad, Karachi, Lahore, Multan, Peshawar, Quetta, and Sialkot.

## Dataset

The project uses historical air-quality and weather data obtained through Open-Meteo APIs, including CAMS model-derived air-quality estimates.

- **Coverage:** 10 cities in Pakistan
- **Time period:** 5 August 2022 – 18 February 2026
- **Records:** 12,940 city-day observations
- **Base attributes:** 15
- **Engineered attributes:** 34

The dataset includes PM2.5, other air pollutants, and meteorological variables used for analysis and forecasting.

**Data limitation:** Air-quality values are model-derived estimates rather than direct measurements from regulatory ground-monitoring stations. Results should therefore be interpreted as estimates, not verified local sensor readings.

## Machine Learning

The forecasting component uses historical pollution and weather features to estimate PM2.5 concentrations for the next calendar day (D+1).

Models evaluated include:

- Persistence Baseline
- Ridge Regression
- Random Forest
- HistGradientBoosting

A chronological train-test split is used to evaluate performance on later observations. Model performance is assessed using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

The forecasting results indicate that machine learning models improve upon the persistence baseline, although the performance differences between the leading models are relatively small.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Interactive Analysis | Jupyter Notebook |
| Dashboard | Streamlit |
| Data Source | Open-Meteo API |

## Project Structure

```text
pakistan-air-quality-monitoring-and-prediction/
│
├── data/
│   └── processed/
│       └── pakistan_10cities_engineered.csv
│
├── scripts/
│   └── dataset_api.py
│
├── notebooks/
│   └── pakistan_air_quality_analysis.ipynb
│
├── src/
│   └── aq_core.py
│
├── dashboard/
│   └── app.py
│
├── reports/
│   └── Pakistan_Air_Quality_Project_Documentation.docx
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/pakistan-air-quality-monitoring-and-prediction.git

cd pakistan-air-quality-monitoring-and-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the analysis notebook

```bash
jupyter notebook
```

Open the notebook inside the `notebooks/` directory.

### 4. Launch the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

Ensure the processed dataset and Python modules are available at the paths expected by the application.

## Limitations

- The dataset covers 10 selected cities and does not represent all of Pakistan.
- PM2.5 values are model-derived estimates, not direct regulatory monitoring measurements.
- Forecasting is limited to a one-day-ahead horizon.
- Historical weather data is not equivalent to archived operational weather forecasts.
- Predictions require validation against independent ground-monitoring observations before operational use.

## Future Improvements

- Integrate independent ground-monitoring observations.
- Incorporate archived numerical weather forecasts into model evaluation.
- Expand geographical coverage to additional Pakistani cities.
- Improve forecasting reliability through additional features and model experimentation.

## License

This project is licensed under the MIT License.
