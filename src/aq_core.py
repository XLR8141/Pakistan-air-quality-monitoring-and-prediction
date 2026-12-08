"""Shared utilities for Pakistan air-quality data."""

from pathlib import Path

import pandas as pd


DEFAULT_DATASET = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "pakistan_10cities_engineered.csv"
)
REQUIRED_COLUMNS = {"date", "city"}
POLLUTANT_COLUMNS = ("pm2_5", "pm10", "no2", "so2", "co", "o3")


def load_dataset(path: str | Path = DEFAULT_DATASET) -> pd.DataFrame:
    """Load and normalize the air-quality CSV, validating its required fields."""
    dataset = pd.read_csv(path)
    missing_columns = REQUIRED_COLUMNS - set(dataset.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    dataset["date"] = pd.to_datetime(dataset["date"], errors="coerce")
    dataset["city"] = dataset["city"].astype("string").str.strip()
    dataset = dataset.dropna(subset=["date", "city"])
    dataset = dataset[dataset["city"] != ""].copy()

    for column in POLLUTANT_COLUMNS:
        if column in dataset.columns:
            dataset[column] = pd.to_numeric(dataset[column], errors="coerce")
    return dataset
