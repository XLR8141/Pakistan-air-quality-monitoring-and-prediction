import time
import requests
import pandas as pd

CITIES = {
    "Lahore": (31.5204, 74.3587),
    "Faisalabad": (31.4504, 73.1350),
    "Multan": (30.1575, 71.5249),
    "Sialkot": (32.4945, 74.5229),
    "Gujranwala": (32.1877, 74.1945),
    "Islamabad": (33.6844, 73.0479),
    "Peshawar": (34.0151, 71.5249),
    "Karachi": (24.8607, 67.0011),
    "Hyderabad": (25.3960, 68.3578),
    "Quetta": (30.1798, 66.9750),
}

START_DATE = "2022-08-05"
END_DATE = "2026-02-18"
all_dfs = []

for city, (lat, lon) in CITIES.items():
    aq_url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality?"
        f"latitude={lat}&longitude={lon}&start_date={START_DATE}&end_date={END_DATE}"
        f"&hourly=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,dust,us_aqi"
        f"&timezone=Asia%2FKarachi"
    )
    wx_url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}&start_date={START_DATE}&end_date={END_DATE}"
        f"&daily=temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max,surface_pressure_mean"
        f"&timezone=Asia%2FKarachi"
    )
    aq_json = requests.get(aq_url, timeout=30).json()["hourly"]
    wx_json = requests.get(wx_url, timeout=30).json()["daily"]

    df_aq = pd.DataFrame(aq_json)
    df_aq["date"] = pd.to_datetime(df_aq["time"]).dt.strftime("%Y-%m-%d")
    df_aq_daily = df_aq.groupby("date", as_index=False).mean(numeric_only=True)

    df_wx = pd.DataFrame(wx_json).rename(columns={"time": "date"})
    merged = pd.merge(df_aq_daily, df_wx, on="date", how="inner")
    merged.insert(1, "city", city)
    all_dfs.append(merged)
    print(f"Fetched {city}: {len(merged)} days")
    time.sleep(0.5)

df_10 = pd.concat(all_dfs, ignore_index=True)
df_10.to_csv("pakistan_10cities_openmeteo_2022_2026.csv", index=False)
print("Saved final shape:", df_10.shape)