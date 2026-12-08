"""
aq_core.py - data cleaning, feature engineering and forecasting logic.

This is the SAME pipeline as the notebook (Sections C, C1 and F), moved into a
module so the Streamlit app stays small and every number can be traced back.
No Streamlit / Plotly imports here on purpose: it can be imported from the
notebook too.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
WHO_PM25_24H = 15.0
PROJECT_ALERT = 90.0

# City-centre coordinates (public, approximate). The source CSV has none, so these
# are added manually and must be disclosed as a limitation.
CITY_COORDS = {
    "Islamabad": (33.6844, 73.0479),
    "Lahore": (31.5204, 74.3587),
    "Karachi": (24.8607, 67.0011),
    "Faisalabad": (31.4504, 73.1350),
    "Gujranwala": (32.1877, 74.1945),
    "Hyderabad": (25.3960, 68.3578),
    "Multan": (30.1575, 71.5249),
    "Peshawar": (34.0151, 71.5249),
    "Quetta": (30.1798, 66.9750),
    "Sialkot": (32.4945, 74.5229),
}

BASE_COLUMNS = [
    "date", "city", "pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide",
    "sulphur_dioxide", "ozone", "dust", "us_aqi", "temperature_2m_mean",
    "relative_humidity_2m_mean", "precipitation_sum", "wind_speed_10m_max",
    "surface_pressure_mean",
]

AQI_LABELS = ["Good", "Moderate", "Unhealthy for Sensitive Groups",
              "Unhealthy", "Very Unhealthy", "Hazardous"]

SEASON_MAP = {
    12: "Winter (Dec-Feb)", 1: "Winter (Dec-Feb)", 2: "Winter (Dec-Feb)",
    3: "Spring / Pre-Monsoon", 4: "Spring / Pre-Monsoon", 5: "Spring / Pre-Monsoon",
    6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
    10: "Post-Monsoon", 11: "Post-Monsoon",
}
SEASON_ORDER = ["Winter (Dec-Feb)", "Post-Monsoon", "Spring / Pre-Monsoon", "Monsoon"]

FEATURE_COLUMNS = [
    "pm2_5", "pm2_5_lag_1d", "pm2_5_lag_2d", "pm2_5_lag_3d",
    "pm2_5_roll7_lag1", "pm2_5_roll14_lag1",
    "co_lag_1d", "no2_lag_1d", "pm10_lag_1d", "wind_lag_1d",
    "temperature_2m_mean", "relative_humidity_2m_mean",
    "precipitation_sum", "wind_speed_10m_max",
    "surface_pressure_mean", "target_month",
    "target_day_of_week", "target_is_weekend",
]


# --------------------------------------------------------------------------- #
# 1. Cleaning (notebook Section C)
# --------------------------------------------------------------------------- #
def clean(raw: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(BASE_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"The CSV is missing required columns: {missing}")

    df = raw[BASE_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["city"] = (df["city"].astype("string").str.strip()
                  .str.replace(r"\s+", " ", regex=True))
    df = df.dropna(subset=["date", "city"])
    df["city"] = df["city"].astype(str)

    for col in BASE_COLUMNS:
        if col not in ("date", "city"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop_duplicates()
    df = df.drop_duplicates(["city", "date"], keep="first")

    for col in ["pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide",
                "sulphur_dioxide", "ozone", "dust", "us_aqi",
                "precipitation_sum", "wind_speed_10m_max"]:
        df.loc[df[col] < 0, col] = np.nan

    bad_h = ~df["relative_humidity_2m_mean"].between(0, 100)
    df.loc[bad_h, "relative_humidity_2m_mean"] = np.nan
    for col, (lo, hi) in {"temperature_2m_mean": (-30, 60),
                          "surface_pressure_mean": (500, 1100)}.items():
        bad = df[col].notna() & ~df[col].between(lo, hi)
        df.loc[bad, col] = np.nan

    df = df.dropna(subset=["pm2_5"])            # target is never imputed
    return df.sort_values(["city", "date"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2. Feature engineering (notebook Section C1)
# --------------------------------------------------------------------------- #
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["city", "date"]).reset_index(drop=True).copy()

    df["who_exceedance_ratio"] = df["pm2_5"] / WHO_PM25_24H
    df["aqi_category"] = pd.cut(
        df["us_aqi"], bins=[-np.inf, 50, 100, 150, 200, 300, np.inf],
        labels=AQI_LABELS, right=True, ordered=True)
    df["high_smog_alert"] = (df["pm2_5"] >= PROJECT_ALERT).astype("int8")

    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["year"] = df["date"].dt.year
    df["season"] = df["month"].map(SEASON_MAP)

    g = df.groupby("city", sort=False)["pm2_5"]
    for lag in (1, 2, 3):
        df[f"pm2_5_lag_{lag}d"] = g.shift(lag)
    df["pm2_5_roll7_lag1"] = g.transform(lambda s: s.shift(1).rolling(7, min_periods=7).mean())
    df["pm2_5_roll14_lag1"] = g.transform(lambda s: s.shift(1).rolling(14, min_periods=14).mean())

    for src, dst in {"carbon_monoxide": "co_lag_1d", "nitrogen_dioxide": "no2_lag_1d",
                     "pm10": "pm10_lag_1d", "wind_speed_10m_max": "wind_lag_1d"}.items():
        df[dst] = df.groupby("city", sort=False)[src].shift(1)
    return df


# --------------------------------------------------------------------------- #
# 3. Supervised frames for horizon h (h=1 is exactly the notebook target)
# --------------------------------------------------------------------------- #
def _calendar_for(dates: pd.Series) -> pd.DataFrame:
    dow = dates.dt.dayofweek
    return pd.DataFrame({
        "target_month": dates.dt.month,
        "target_day_of_week": dow,
        "target_is_weekend": (dow >= 5).astype(float),
    }, index=dates.index)


def build_supervised(df: pd.DataFrame, h: int) -> pd.DataFrame:
    g = df.groupby("city", sort=False)
    tgt = g["pm2_5"].shift(-h)
    tdate = g["date"].shift(-h)
    ok = tdate == df["date"] + pd.Timedelta(days=h)      # no gaps allowed

    f = df.copy()
    f["target"] = tgt.where(ok)
    f["target_date"] = tdate.where(ok)
    f = f.dropna(subset=["pm2_5_roll14_lag1", "target", "target_date"])
    f = pd.concat([f, _calendar_for(f["target_date"])], axis=1)
    return f.sort_values(["target_date", "city"])


def design(frame: pd.DataFrame, cities: list[str]) -> pd.DataFrame:
    X = frame[FEATURE_COLUMNS].copy()
    for c in cities:
        X[f"city_{c}"] = (frame["city"] == c).astype(float)
    return X.replace([np.inf, -np.inf], np.nan)


def _models(n_trees: int):
    return {
        "Ridge Regression": Pipeline([("imp", SimpleImputer(strategy="median")),
                                      ("sc", StandardScaler()),
                                      ("model", Ridge(alpha=10.0))]),
        "Random Forest": Pipeline([("imp", SimpleImputer(strategy="median")),
                                   ("model", RandomForestRegressor(
                                       n_estimators=n_trees, min_samples_leaf=2,
                                       max_features=0.8, random_state=RANDOM_STATE,
                                       n_jobs=-1))]),
        "HistGradientBoosting": Pipeline([("imp", SimpleImputer(strategy="median")),
                                          ("model", HistGradientBoostingRegressor(
                                              max_iter=180, learning_rate=0.06,
                                              max_leaf_nodes=20, l2_regularization=1.0,
                                              random_state=RANDOM_STATE))]),
    }


def _metrics(y, p):
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": mean_squared_error(y, p) ** 0.5,
            "R2": r2_score(y, p)}


# --------------------------------------------------------------------------- #
# 4. Full forecasting run: chronological split, baseline, final forecast
# --------------------------------------------------------------------------- #
def run_forecasting(df: pd.DataFrame, horizons=(1, 2, 3)) -> dict:
    cities = sorted(df["city"].unique())
    out: dict = {"horizons": {}}
    last_date = df["date"].max()

    for h in horizons:
        sup = build_supervised(df, h)
        X = design(sup, cities)
        y = sup["target"].astype(float)

        # chronological split by TARGET date, 75 % train (same rule as notebook)
        uniq = np.sort(sup["target_date"].unique())
        ci = int(np.floor(len(uniq) * 0.75)) - 1
        ci = max(0, min(ci, len(uniq) - 2))
        cutoff = pd.Timestamp(uniq[ci])
        tr = (sup["target_date"] <= cutoff).to_numpy()
        te = ~tr

        persistence = sup.loc[te, "pm2_5"].to_numpy(float)
        rows = [{"Model": "Persistence baseline", **_metrics(y[te], persistence)}]

        models = _models(250 if h == 1 else 150)
        names = list(models) if h == 1 else ["Random Forest"]
        preds = {}
        for name in names:
            models[name].fit(X[tr], y[tr])
            preds[name] = models[name].predict(X[te])
            rows.append({"Model": name, **_metrics(y[te], preds[name])})

        metrics = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
        ml = metrics[metrics["Model"] != "Persistence baseline"]
        best = ml.sort_values("MAE").iloc[0]["Model"]
        best_pred = preds[best]

        test = sup.loc[te, ["city", "date", "target_date"]].copy()
        test["actual"] = y[te].to_numpy()
        test["pred"] = best_pred
        test["persist"] = persistence
        resid = test["actual"] - test["pred"]

        # ---- final model on ALL labelled rows -> forecast from last origin ----
        final = clone(models[best]).fit(X, y)
        origin = (df.sort_values("date").groupby("city", as_index=False).tail(1).copy())
        tdate = origin["date"] + pd.Timedelta(days=h)
        origin = pd.concat([origin, _calendar_for(tdate)], axis=1)
        origin["forecast"] = final.predict(design(origin, cities))
        fc = pd.DataFrame({
            "city": origin["city"].to_numpy(),
            "origin_date": origin["date"].to_numpy(),
            "target_date": tdate.to_numpy(),
            "last_obs": origin["pm2_5"].to_numpy(),
            "forecast": origin["forecast"].clip(lower=0).to_numpy(),
        })

        out["horizons"][h] = {
            "metrics": metrics, "best": best, "test": test,
            "forecast": fc, "cutoff": cutoff,
            "q10": float(np.quantile(resid, 0.10)),
            "q90": float(np.quantile(resid, 0.90)),
            "mae": float(metrics.loc[metrics.Model == best, "MAE"].iloc[0]),
            "mae_persist": float(metrics.loc[metrics.Model == "Persistence baseline", "MAE"].iloc[0]),
        }

        if h == 1:
            rf = models["Random Forest"].named_steps["model"]
            out["importance"] = pd.Series(rf.feature_importances_, index=X.columns
                                          ).sort_values(ascending=False)
            a = (test["actual"].to_numpy() >= PROJECT_ALERT).astype(int)
            p = (best_pred >= PROJECT_ALERT).astype(int)
            out["alert"] = {
                "cm": confusion_matrix(a, p, labels=[0, 1]),
                "accuracy": accuracy_score(a, p),
                "precision": precision_score(a, p, zero_division=0),
                "recall": recall_score(a, p, zero_division=0),
                "f1": f1_score(a, p, zero_division=0),
                "n_alert": int(a.sum()),
            }
            rows_c = []
            for city, t in test.groupby("city"):
                rows_c.append({"city": city, "test_days": len(t),
                               "MAE_model": mean_absolute_error(t["actual"], t["pred"]),
                               "MAE_persistence": mean_absolute_error(t["actual"], t["persist"])})
            out["city_metrics"] = pd.DataFrame(rows_c).sort_values("MAE_model")

    out["last_date"] = last_date
    return out
