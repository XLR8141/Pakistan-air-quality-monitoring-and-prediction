"""Interactive Streamlit dashboard for the processed air-quality dataset."""

import streamlit as st

from src.aq_core import DEFAULT_DATASET, POLLUTANT_COLUMNS, load_dataset


st.set_page_config(page_title="Pakistan Air Quality", layout="wide")
st.title("Pakistan Air Quality Monitoring")
st.caption("Explore the processed measurements by city and pollutant.")

try:
    dataset = load_dataset(DEFAULT_DATASET)
except (OSError, ValueError) as error:
    st.error(f"Could not load the dataset: {error}")
    st.stop()

if dataset.empty:
    st.info("The dataset has no measurements yet. Add rows to the processed CSV.")
    st.stop()

available_pollutants = [
    column for column in POLLUTANT_COLUMNS if column in dataset.columns
]
if not available_pollutants:
    st.warning("No supported pollutant columns are present in the dataset.")
    st.stop()

city = st.selectbox("City", ["All cities", *sorted(dataset["city"].unique())])
pollutant = st.selectbox("Pollutant", available_pollutants)

filtered = dataset if city == "All cities" else dataset[dataset["city"] == city]
measurements = filtered.dropna(subset=[pollutant])
if measurements.empty:
    st.info("No measurements are available for this selection.")
    st.stop()

mean_value = measurements[pollutant].mean()
st.metric(f"Average {pollutant}", f"{mean_value:.2f}")

chart_data = (
    measurements.groupby("date", as_index=True)[pollutant]
    .mean()
    .sort_index()
)
st.line_chart(chart_data)
st.dataframe(measurements.sort_values("date", ascending=False), use_container_width=True)
