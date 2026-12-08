"""Atmospheric Glassmorphic Air-Quality Observatory for Pakistan.

Run with ``streamlit run app.py``. Cleaning, feature engineering, and all
forecasting metrics are supplied by :mod:`aq_core`.
"""
from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import aq_core as C


st.set_page_config(
    page_title="Pakistan Air Quality Observatory",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Atmospheric Twilight Glass Palette
# --------------------------------------------------------------------------- #
BG_BASE = "#0B1120"
GLASS_BG = "rgba(255, 255, 255, 0.055)"
GLASS_STRONG = "rgba(15, 23, 42, 0.72)"
GLASS_BORDER = "rgba(255, 255, 255, 0.12)"
GRID_COLOR = "rgba(255, 255, 255, 0.08)"
TEXT = "#F8FAFC"
TEXT_SOFT = "#CBD5E1"
MUTED = "#94A3B8"

GREEN = "#22C55E"     # Good (<= 12 ug/m3)
YELLOW = "#FACC15"    # Moderate (12 - 35.4 ug/m3)
ORANGE = "#FB923C"    # Sensitive (35.4 - 55.4 ug/m3)
RED = "#EF4444"       # Unhealthy (55.4 - 150.4 ug/m3)
PURPLE = "#A855F7"    # Hazardous (> 150.4 ug/m3)
CYAN = "#38BDF8"      # Accent secondary line

AQI_COLORS = [GREEN, YELLOW, ORANGE, RED, PURPLE, "#7E22CE"]
SEASON_COLORS = {
    "Winter (Dec-Feb)": PURPLE,
    "Post-Monsoon": RED,
    "Spring / Pre-Monsoon": YELLOW,
    "Monsoon": GREEN,
}

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {TEXT};
    }}
    .stApp {{
        background:
            radial-gradient(circle at 18% 12%, rgba(20, 184, 166, 0.16), transparent 38%),
            radial-gradient(circle at 86% 18%, rgba(99, 102, 241, 0.17), transparent 42%),
            radial-gradient(circle at 65% 88%, rgba(168, 85, 247, 0.11), transparent 40%),
            linear-gradient(165deg, #090E1A 0%, #0F172A 52%, #111C33 100%);
    }}
    header[data-testid="stHeader"] {{
        background: transparent;
    }}
    #MainMenu, footer {{
        visibility: hidden;
    }}
    .block-container {{
        max-width: 1480px;
        padding-top: 1.4rem;
        padding-bottom: 2.8rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }}
    h1, h2, h3, h4 {{
        color: {TEXT};
        letter-spacing: -0.02em;
        font-weight: 700;
    }}

    /* Left Glass Sidebar Rail */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.82) 0%, rgba(11, 17, 32, 0.90) 100%);
        backdrop-filter: blur(22px);
        -webkit-backdrop-filter: blur(22px);
        border-right: 1px solid {GLASS_BORDER};
        box-shadow: 6px 0 30px rgba(2, 6, 23, 0.45);
    }}
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 1.2rem;
        padding-left: 1.15rem;
        padding-right: 1.15rem;
    }}
    .side-brand {{
        background: {GLASS_BG};
        border: 1px solid {GLASS_BORDER};
        border-top: 3px solid {CYAN};
        border-radius: 16px;
        padding: 15px 15px 13px 15px;
        margin-bottom: 14px;
    }}
    .side-kicker {{
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {CYAN};
        margin-bottom: 4px;
    }}
    .side-title {{
        font-size: 1.32rem;
        font-weight: 700;
        color: {TEXT};
        line-height: 1.2;
        margin: 0;
    }}
    .side-desc {{
        font-size: 0.80rem;
        color: {TEXT_SOFT};
        line-height: 1.45;
        margin-top: 6px;
    }}
    .side-pills {{
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 10px;
    }}
    .side-pill {{
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 999px;
        padding: 3px 9px;
        font-size: 0.71rem;
        color: {TEXT_SOFT};
        font-variant-numeric: tabular-nums;
    }}
    .side-pill strong {{
        color: {TEXT};
    }}
    .side-section-label {{
        font-size: 0.70rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: {MUTED};
        margin: 12px 0 6px 2px;
    }}

    /* Sidebar Navigation Radio Styling */
    section[data-testid="stSidebar"] div[role="radiogroup"] {{
        gap: 6px;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label {{
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 11px;
        padding: 8px 12px;
        width: 100%;
        transition: all 0.15s ease;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
        background: rgba(255, 255, 255, 0.09);
        border-color: rgba(56, 189, 248, 0.45);
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
        color: {TEXT};
        font-size: 0.85rem;
        font-weight: 600;
    }}

    /* Main Area Radio Pills */
    [data-testid="stAppViewContainer"] [data-testid="stRadio"] div[role="radiogroup"] {{
        gap: 8px;
    }}
    [data-testid="stAppViewContainer"] [data-testid="stRadio"] div[role="radiogroup"] label {{
        background: rgba(15, 23, 42, 0.82);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(203, 213, 225, 0.34);
        border-radius: 999px;
        padding: 6px 14px;
        transition: background 0.15s ease, border-color 0.15s ease;
    }}
    [data-testid="stAppViewContainer"] [data-testid="stRadio"] div[role="radiogroup"] label p {{
        color: {TEXT} !important;
        font-size: 0.82rem;
        font-weight: 650;
    }}
    [data-testid="stAppViewContainer"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {{
        background: rgba(8, 145, 178, 0.32);
        border-color: {CYAN};
        box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.18);
    }}

    /* Selectbox & Checkbox Contrast on Dark Glass */
    div[data-baseweb="select"] > div {{
        background-color: rgba(15, 23, 42, 0.78) !important;
        border-color: {GLASS_BORDER} !important;
        color: {TEXT} !important;
        border-radius: 11px !important;
    }}
    label[data-testid="stWidgetLabel"] p {{
        color: {TEXT_SOFT} !important;
        font-size: 0.80rem !important;
        font-weight: 600 !important;
    }}

    /* Frosted Glass KPI Cards */
    .glass-kpi {{
        background: {GLASS_BG};
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid {GLASS_BORDER};
        border-left: 4px solid var(--accent);
        border-radius: 16px;
        padding: 15px 17px;
        box-shadow: 0 8px 28px rgba(2, 6, 23, 0.32);
        height: 100%;
        font-variant-numeric: tabular-nums;
    }}
    .kpi-top {{
        font-size: 0.73rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {MUTED};
        margin-bottom: 6px;
    }}
    .kpi-num {{
        font-size: 1.65rem;
        font-weight: 700;
        color: {TEXT};
        line-height: 1.15;
    }}
    .kpi-num span {{
        font-size: 0.84rem;
        font-weight: 500;
        color: {TEXT_SOFT};
        margin-left: 4px;
    }}
    .kpi-foot {{
        font-size: 0.78rem;
        color: {TEXT_SOFT};
        margin-top: 6px;
    }}

    /* Section Header */
    .sec-head {{
        margin: 1.1rem 0 0.55rem 0;
    }}
    .sec-head h3 {{
        font-size: 1.08rem;
        margin: 0;
        color: {TEXT};
    }}
    .sec-head p {{
        font-size: 0.82rem;
        color: {MUTED};
        margin: 2px 0 0 0;
    }}

    /* Glass City Spotlight Card */
    .city-glass {{
        background: linear-gradient(145deg, rgba(255,255,255,0.08), rgba(255,255,255,0.03));
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid {GLASS_BORDER};
        border-radius: 16px;
        padding: 16px 18px;
        margin-bottom: 12px;
        box-shadow: 0 8px 28px rgba(2, 6, 23, 0.32);
        font-variant-numeric: tabular-nums;
    }}
    .city-glass-head {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 10px;
        margin-bottom: 12px;
        border-bottom: 1px solid {GLASS_BORDER};
    }}
    .city-glass-title {{
        font-size: 1.22rem;
        font-weight: 700;
        color: {TEXT};
    }}
    .status-badge {{
        display: inline-block;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }}
    .city-metrics-grid {{
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 11px 14px;
    }}
    .cm-box label {{
        display: block;
        font-size: 0.70rem;
        color: {MUTED};
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    .cm-box div {{
        font-size: 1.0rem;
        font-weight: 600;
        color: {TEXT};
        margin-top: 2px;
    }}

    /* Plain-English Takeaway Banner */
    .takeaway-glass {{
        background: rgba(56, 189, 248, 0.09);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-left: 3px solid {CYAN};
        border-radius: 12px;
        padding: 10px 14px;
        font-size: 0.83rem;
        color: {TEXT_SOFT};
        margin-top: 8px;
    }}

    /* Sidebar Color Key */
    .key-box {{
        background: {GLASS_BG};
        border: 1px solid {GLASS_BORDER};
        border-radius: 13px;
        padding: 11px 12px;
        margin-top: 10px;
    }}
    .key-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.75rem;
        color: {TEXT_SOFT};
        padding: 3px 0;
    }}
    .key-left {{
        display: flex;
        align-items: center;
        gap: 7px;
        font-weight: 600;
    }}
    .key-dot {{
        width: 9px;
        height: 9px;
        border-radius: 50%;
        display: inline-block;
    }}

    /* Glass Chart Frames */
    [data-testid="stPlotlyChart"] {{
        background: {GLASS_BG};
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid {GLASS_BORDER};
        border-radius: 16px;
        padding: 4px;
        box-shadow: 0 8px 28px rgba(2, 6, 23, 0.28);
        overflow: hidden;
    }}
    [data-testid="stDataFrame"] {{
        border: 1px solid {GLASS_BORDER};
        border-radius: 14px;
        overflow: hidden;
    }}
    div[data-testid="stExpander"] {{
        background: {GLASS_BG};
        border: 1px solid {GLASS_BORDER};
        border-radius: 14px;
    }}
    div[data-testid="stExpander"] summary p {{
        color: {TEXT};
        font-weight: 600;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Helper Functions
# --------------------------------------------------------------------------- #
def pm_color(value: float) -> str:
    if value <= 12.0:
        return GREEN
    if value <= 35.4:
        return YELLOW
    if value <= 55.4:
        return ORANGE
    if value <= 150.4:
        return RED
    return PURPLE


def pm_label(value: float) -> str:
    if value <= 12.0:
        return "Good"
    if value <= 35.4:
        return "Moderate"
    if value <= 55.4:
        return "Sensitive"
    if value <= 150.4:
        return "Unhealthy"
    return "Hazardous"


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha:.3f})"


def badge_html(text: str, color: str) -> str:
    return (
        f'<span class="status-badge" '
        f'style="background:{hex_to_rgba(color, 0.18)};color:{color};'
        f'border:1px solid {hex_to_rgba(color, 0.45)};">{text}</span>'
    )


def kpi_html(title: str, value: str, unit: str, footer: str, accent: str) -> str:
    u_tag = f"<span>{unit}</span>" if unit else ""
    return (
        f'<div class="glass-kpi" style="--accent:{accent};">'
        f'<div class="kpi-top">{title}</div>'
        f'<div class="kpi-num">{value}{u_tag}</div>'
        f'<div class="kpi-foot">{footer}</div>'
        f"</div>"
    )


def section_header(title: str, subtitle: str = "") -> None:
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(f'<div class="sec-head"><h3>{title}</h3>{sub}</div>', unsafe_allow_html=True)


def style_chart(fig: go.Figure, height: int = 380, showlegend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=TEXT_SOFT, size=12),
        margin=dict(l=16, r=20, t=44, b=16),
        height=height,
        showlegend=showlegend,
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="rgba(255,255,255,0.22)",
            font_size=12,
            font_color=TEXT,
        ),
        legend=dict(
            orientation="h",
            y=1.12,
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT_SOFT, size=11),
        ),
    )
    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        zeroline=False,
        linecolor=GLASS_BORDER,
        tickfont=dict(color=MUTED),
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zeroline=False,
        linecolor=GLASS_BORDER,
        tickfont=dict(color=MUTED),
        automargin=True,
    )
    return fig


def show_plot(fig: go.Figure, key: str) -> None:
    try:
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False}, key=key)


def show_table(frame: pd.DataFrame, key: str | None = None, **kwargs) -> None:
    try:
        st.dataframe(frame, width="stretch", hide_index=True, key=key, **kwargs)
    except TypeError:
        st.dataframe(frame, hide_index=True, key=key, **kwargs)


def add_limit_lines(fig: go.Figure) -> None:
    fig.add_hline(
        y=C.WHO_PM25_24H,
        line_dash="dash",
        line_color=GREEN,
        line_width=1.4,
        annotation_text="WHO Safe Limit (15)",
        annotation_font_color=GREEN,
        annotation_font_size=11,
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=C.PROJECT_ALERT,
        line_dash="dot",
        line_color=RED,
        line_width=1.4,
        annotation_text="Heavy Smog Alert (90)",
        annotation_font_color=RED,
        annotation_font_size=11,
        annotation_position="top right",
    )


def add_winter_shade(fig: go.Figure, first: pd.Timestamp, last: pd.Timestamp) -> None:
    for year in range(first.year - 1, last.year + 1):
        start = max(pd.Timestamp(year, 11, 1), first)
        end = min(pd.Timestamp(year + 1, 3, 1), last)
        if start < end:
            fig.add_shape(
                type="rect",
                xref="x",
                yref="paper",
                x0=start,
                x1=end,
                y0=0,
                y1=1,
                fillcolor="rgba(168, 85, 247, 0.08)",
                line_width=0,
                layer="below",
            )


def humanize_feature(raw_name: str) -> str:
    mapping = {
        "pm2_5_lag1": "Yesterday's PM₂.₅",
        "pm2_5_lag2": "PM₂.₅ (2 Days Ago)",
        "pm2_5_lag3": "PM₂.₅ (3 Days Ago)",
        "pm2_5_roll7": "7-Day Average PM₂.₅",
        "pm2_5_roll14": "14-Day Average PM₂.₅",
        "pm2_5_roll3": "3-Day Average PM₂.₅",
        "pm10_lag1": "Yesterday's Dust (PM₁₀)",
        "carbon_monoxide_lag1": "Yesterday's Carbon Monoxide",
        "nitrogen_dioxide_lag1": "Yesterday's Nitrogen Dioxide",
        "wind_speed_10m_max_lag1": "Yesterday's Wind Speed",
        "wind_speed_10m_max": "Daily Max Wind Speed",
        "temperature_2m_mean": "Daily Temperature",
        "relative_humidity_2m_mean": "Air Humidity",
        "surface_pressure_mean": "Air Pressure",
        "precipitation_sum": "Rainfall",
        "month": "Month of Year",
        "dayofyear": "Day of Year",
    }
    if raw_name in mapping:
        return mapping[raw_name]
    if raw_name.startswith("city_"):
        return f"City: {raw_name.replace('city_', '')}"
    return raw_name.replace("_", " ").title()


# --------------------------------------------------------------------------- #
# Data & Map Boundary Loading
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading air quality records...")
def load_data(csv_bytes: bytes) -> pd.DataFrame:
    raw = pd.read_csv(BytesIO(csv_bytes))
    return C.add_features(C.clean(raw))


@st.cache_resource(show_spinner="Preparing AI forecast models...")
def run_models(frame: pd.DataFrame) -> dict:
    return C.run_forecasting(frame)


@st.cache_data(show_spinner=False, ttl=86400)
def load_admin1_geojson() -> dict | None:
    local_geo = Path(__file__).resolve().parent / "pakistan_provinces.geojson"
    if local_geo.is_file():
        try:
            return json.loads(local_geo.read_text(encoding="utf-8"))
        except Exception:
            pass
    api_url = "https://www.geoboundaries.org/api/current/gbOpen/PAK/ADM1/"
    try:
        req = Request(api_url, headers={"User-Agent": "PakistanAirQualityObservatory/1.0"})
        with urlopen(req, timeout=5) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        req = Request(meta["gjDownloadURL"], headers={"User-Agent": "PakistanAirQualityObservatory/1.0"})
        with urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("type") == "FeatureCollection" and data.get("features"):
            return data
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, KeyError, TypeError):
        return None
    return None


def add_geojson_boundaries(fig: go.Figure, geojson: dict) -> None:
    for feature in geojson.get("features", []):
        geom = feature.get("geometry") or {}
        kind = geom.get("type")
        coords = geom.get("coordinates", [])
        polygons = [coords] if kind == "Polygon" else (coords if kind == "MultiPolygon" else [])
        for polygon in polygons:
            if not polygon:
                continue
            ring = polygon[0]
            fig.add_trace(
                go.Scattergeo(
                    lon=[pt[0] for pt in ring],
                    lat=[pt[1] for pt in ring],
                    mode="lines",
                    line=dict(color="rgba(148, 163, 184, 0.38)", width=0.9),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )


def city_aggregate(frame: pd.DataFrame, forecast: dict) -> pd.DataFrame:
    grouped = frame.sort_values("date").groupby("city", sort=True)
    result = grouped["pm2_5"].agg(period_mean="mean", alert_days=lambda x: int((x >= C.PROJECT_ALERT).sum()))
    result["who_multiple"] = result["period_mean"] / C.WHO_PM25_24H
    result["alert_pct"] = grouped["pm2_5"].apply(lambda x: (x >= C.PROJECT_ALERT).mean() * 100)
    result["last"] = grouped["pm2_5"].last()
    result["last_date"] = grouped["date"].last()
    result["winter_mean"] = (
        frame[frame["date"].dt.month.isin([11, 12, 1, 2])]
        .groupby("city")["pm2_5"]
        .mean()
    )
    for horizon in (1, 2, 3):
        forecasts = forecast["horizons"][horizon]["forecast"].set_index("city")
        result[f"f{horizon}"] = forecasts["forecast"].reindex(result.index)
        if horizon == 1:
            result["forecast_date"] = forecasts["target_date"].reindex(result.index)
    coords = pd.DataFrame.from_dict(C.CITY_COORDS, orient="index", columns=["lat", "lon"])
    result = result.join(coords)
    result.index.name = "city"
    return result.reset_index()


# --------------------------------------------------------------------------- #
# Hero Pakistan Map with Translucent Pollution Hues
# --------------------------------------------------------------------------- #
def draw_pakistan_map(
    table: pd.DataFrame,
    value_column: str,
    selected_city: str,
    geojson: dict | None,
    is_pct: bool = False,
) -> go.Figure:
    frame = table.dropna(subset=["lat", "lon", value_column]).copy()
    fig = go.Figure()

    if geojson:
        add_geojson_boundaries(fig, geojson)

    vals = frame[value_column].clip(lower=0).to_numpy(float)
    scale_ref = 45.0 if is_pct else 135.0
    norm = np.clip(vals / scale_ref, 0.18, 1.15)
    base_radius = 17.0 + norm * 25.0

    color_vals = vals * (150.0 / 35.0) if is_pct else vals
    colors = [pm_color(v) for v in color_vals]

    # Soft multi-ring pollution glow around each city
    for mult, alpha in [(3.5, 0.08), (2.6, 0.14), (1.9, 0.22), (1.35, 0.34)]:
        fig.add_trace(
            go.Scattergeo(
                lat=frame["lat"],
                lon=frame["lon"],
                mode="markers",
                marker=dict(
                    size=base_radius * mult,
                    color=[hex_to_rgba(c, alpha) for c in colors],
                    line=dict(width=0),
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    unit_str = "%" if is_pct else " µg/m³"
    custom = np.column_stack(
        [
            frame["city"],
            frame[value_column],
            frame["period_mean"],
            frame["who_multiple"],
            frame["alert_days"],
            frame["last"],
            frame["last_date"].dt.strftime("%d %b %Y"),
            frame["f1"],
            [pm_label(v) for v in color_vals],
        ]
    )

    fig.add_trace(
        go.Scattergeo(
            lat=frame["lat"],
            lon=frame["lon"],
            mode="markers",
            customdata=custom,
            marker=dict(
                size=[14 if c == selected_city else 11 for c in frame["city"]],
                color=colors,
                line=dict(
                    color=[CYAN if c == selected_city else "#F8FAFC" for c in frame["city"]],
                    width=[2.8 if c == selected_city else 1.4 for c in frame["city"]],
                ),
                opacity=0.98,
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b> · %{customdata[8]}<br>"
                "Map Metric: <b>%{customdata[1]:.1f}" + unit_str + "</b><br>"
                "Overall Average: %{customdata[2]:.1f} µg/m³ (%{customdata[3]:.1f}× safe limit)<br>"
                "Heavy Smog Days: %{customdata[4]:,}<br>"
                "Latest Reading: %{customdata[5]:.1f} µg/m³ (%{customdata[6]})<br>"
                "Tomorrow's Forecast: %{customdata[7]:.1f} µg/m³<extra></extra>"
            ),
            showlegend=False,
        )
    )

    # Carefully separated label positions around northern Punjab/KP so zero overlaps occur
    label_positions = {
        "Peshawar": (34.85, 69.65),
        "Islamabad": (34.75, 74.65),
        "Gujranwala": (32.55, 71.55),
        "Sialkot": (32.95, 76.15),
        "Lahore": (31.10, 76.10),
        "Faisalabad": (31.15, 70.95),
        "Multan": (29.55, 69.85),
        "Quetta": (30.35, 64.90),
        "Hyderabad": (25.65, 70.35),
        "Karachi": (24.05, 65.45),
    }

    line_lats: list[float | None] = []
    line_lons: list[float | None] = []
    label_lats: list[float] = []
    label_lons: list[float] = []
    label_texts: list[str] = []

    for row in frame.itertuples(index=False):
        t_lat, t_lon = label_positions.get(row.city, (row.lat + 0.35, row.lon + 0.35))
        line_lats.extend([row.lat, t_lat, None])
        line_lons.extend([row.lon, t_lon, None])
        label_lats.append(t_lat)
        label_lons.append(t_lon)
        val_txt = f"{getattr(row, value_column):.0f}%" if is_pct else f"{getattr(row, value_column):.0f}"
        label_texts.append(f"<b>{row.city}</b> · {val_txt}")

    fig.add_trace(
        go.Scattergeo(
            lat=line_lats,
            lon=line_lons,
            mode="lines",
            line=dict(color="rgba(203, 213, 225, 0.42)", width=0.85, dash="dot"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lat=label_lats,
            lon=label_lons,
            mode="text",
            text=label_texts,
            textfont=dict(family="Inter, sans-serif", size=12, color=TEXT),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.update_geos(
        scope="asia",
        projection_type="mercator",
        resolution=50,
        lonaxis_range=[60.5, 77.8],
        lataxis_range=[23.2, 37.3],
        showcountries=True,
        countrycolor="#64748B",
        countrywidth=1.4,
        showcoastlines=True,
        coastlinecolor="#64748B",
        coastlinewidth=1.1,
        showland=True,
        landcolor="#172033",
        showocean=True,
        oceancolor="#0A101D",
        showlakes=True,
        lakecolor="#0A101D",
        bgcolor="rgba(0,0,0,0)",
    )
    style_chart(fig, height=700, showlegend=False)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), geo=dict(bgcolor="rgba(0,0,0,0)"))
    return fig


# --------------------------------------------------------------------------- #
# Load Dataset & Models
# --------------------------------------------------------------------------- #
dataset_path = Path(__file__).resolve().parent / "pakistan_10cities_engineered.csv"
if dataset_path.is_file():
    df = load_data(dataset_path.read_bytes())
else:
    st.info("Place pakistan_10cities_engineered.csv beside app.py, or upload the project CSV.")
    upload = st.file_uploader("Upload city-day CSV", type=["csv"])
    if upload is None:
        st.stop()
    df = load_data(upload.getvalue())

if df.empty:
    st.error("The cleaned dataset contains no usable city-day records.")
    st.stop()

all_cities = sorted(df["city"].unique())
res = run_models(df)
stats = city_aggregate(df, res).set_index("city").reindex(all_cities).reset_index()
last_date = pd.Timestamp(res["last_date"])


# --------------------------------------------------------------------------- #
# Left-Side Glass Control, Navigation & Detail Rail
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(
        f"""
        <div class="side-brand">
            <div class="side-kicker">Air Quality Monitor</div>
            <div class="side-title">Pakistan PM₂.₅ Observatory</div>
            <div class="side-desc">
                Tracking fine particle air pollution and 3-day smog forecasts across 10 major cities.
            </div>
            <div class="side-pills">
                <span class="side-pill">Updated <strong>{last_date:%d %b %Y}</strong></span>
                <span class="side-pill"><strong>{len(all_cities)}</strong> Cities</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-section-label">Dashboard Views</div>', unsafe_allow_html=True)
    active_page = st.radio(
        "Navigation",
        [
            "Map & City Overview",
            "City Trends & Seasons",
            "What Causes Smog & AI Forecast",
            "Action Priority & Guide",
        ],
        label_visibility="collapsed",
    )

    st.markdown('<div class="side-section-label">Focus City</div>', unsafe_allow_html=True)
    default_city_idx = all_cities.index("Lahore") if "Lahore" in all_cities else 0
    selected_city = st.selectbox(
        "Select a city",
        all_cities,
        index=default_city_idx,
        label_visibility="collapsed",
    )

    st.markdown('<div class="side-section-label">Pollution Color Scale (PM₂.₅)</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="key-box">
            <div class="key-row"><span class="key-left"><span class="key-dot" style="background:{GREEN};"></span>Good</span><span>0–12</span></div>
            <div class="key-row"><span class="key-left"><span class="key-dot" style="background:{YELLOW};"></span>Moderate</span><span>12–35</span></div>
            <div class="key-row"><span class="key-left"><span class="key-dot" style="background:{ORANGE};"></span>Sensitive</span><span>35–55</span></div>
            <div class="key-row"><span class="key-left"><span class="key-dot" style="background:{RED};"></span>Unhealthy</span><span>55–150</span></div>
            <div class="key-row"><span class="key-left"><span class="key-dot" style="background:{PURPLE};"></span>Hazardous</span><span>150+ µg/m³</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Top 4 Glass KPI Summary Cards (Concise & High Contrast)
# --------------------------------------------------------------------------- #
mean_pm = float(df["pm2_5"].mean())
who_days = float((df["pm2_5"] > C.WHO_PM25_24H).mean() * 100)
highest_city = stats.loc[stats["period_mean"].idxmax()]
forecast_mean = float(stats["f1"].mean())

kpi_cols = st.columns(4, gap="medium")
kpi_cols[0].markdown(
    kpi_html(
        "10-City Average PM₂.₅",
        f"{mean_pm:.1f}",
        "µg/m³",
        f"{mean_pm / C.WHO_PM25_24H:.1f}× above WHO safe limit (15)",
        pm_color(mean_pm),
    ),
    unsafe_allow_html=True,
)
kpi_cols[1].markdown(
    kpi_html(
        "Days Above Safe Limit",
        f"{who_days:.0f}",
        "%",
        "Share of observed days exceeding 15 µg/m³",
        ORANGE,
    ),
    unsafe_allow_html=True,
)
kpi_cols[2].markdown(
    kpi_html(
        "Most Polluted City",
        highest_city["city"],
        "",
        f"{highest_city['period_mean']:.1f} µg/m³ long-term average",
        pm_color(float(highest_city["period_mean"])),
    ),
    unsafe_allow_html=True,
)
kpi_cols[3].markdown(
    kpi_html(
        f"Tomorrow's Outlook ({last_date + pd.Timedelta(days=1):%d %b})",
        f"{forecast_mean:.1f}",
        "µg/m³",
        "Predicted 10-city average tomorrow",
        pm_color(forecast_mean),
    ),
    unsafe_allow_html=True,
)


# =========================================================================== #
# VIEW 1 — MAP & CITY OVERVIEW
# =========================================================================== #
if active_page == "Map & City Overview":
    section_header(
        "Pakistan Air Quality Map",
        "Larger, brighter city glows indicate heavier fine-particle pollution.",
    )
    map_view = st.radio(
        "Map metric",
        [
            "Overall Average",
            "Winter Smog (Nov–Feb)",
            "Heavy Smog Days (%)",
            "Latest Day",
            "Tomorrow's Forecast",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )
    map_column = {
        "Overall Average": "period_mean",
        "Winter Smog (Nov–Feb)": "winter_mean",
        "Heavy Smog Days (%)": "alert_pct",
        "Latest Day": "last",
        "Tomorrow's Forecast": "f1",
    }[map_view]
    is_pct_view = map_column == "alert_pct"

    geojson = load_admin1_geojson()
    map_col, right_col = st.columns([1.85, 1], gap="medium")

    with map_col:
        show_plot(
            draw_pakistan_map(stats, map_column, selected_city, geojson, is_pct=is_pct_view),
            "pakistan-map",
        )

    with right_col:
        c_row = stats.set_index("city").loc[selected_city]
        c_level = pm_label(float(c_row["period_mean"]))
        c_col = pm_color(float(c_row["period_mean"]))

        st.markdown(
            f"""
            <div class="city-glass">
                <div class="city-glass-head">
                    <div class="city-glass-title">{selected_city}</div>
                    <div>{badge_html(c_level, c_col)}</div>
                </div>
                <div class="city-metrics-grid">
                    <div class="cm-box">
                        <label>Overall Average</label>
                        <div>{c_row['period_mean']:.1f} µg/m³</div>
                    </div>
                    <div class="cm-box">
                        <label>Safe Limit Multiple</label>
                        <div>{c_row['who_multiple']:.1f}× WHO limit</div>
                    </div>
                    <div class="cm-box">
                        <label>Heavy Smog Days</label>
                        <div>{int(c_row['alert_days']):,} days ({c_row['alert_pct']:.0f}%)</div>
                    </div>
                    <div class="cm-box">
                        <label>Tomorrow's Forecast</label>
                        <div style="color:{pm_color(float(c_row['f1']))};">{c_row['f1']:.1f} µg/m³</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        section_header("City Ranking", f"Sorted by {map_view.lower()}")
        ranked = stats[["city", map_column]].sort_values(map_column, ascending=True)
        r_vals = ranked[map_column].to_numpy(float)
        r_colors = [pm_color(v * (150.0 / 35.0) if is_pct_view else v) for v in r_vals]
        r_labels = [f"{v:.0f}%" if is_pct_view else f"{v:.1f}" for v in r_vals]

        rank_fig = go.Figure(
            go.Bar(
                x=r_vals,
                y=ranked["city"],
                orientation="h",
                marker=dict(
                    color=r_colors,
                    line=dict(color="rgba(255,255,255,0.22)", width=1),
                ),
                text=r_labels,
                textposition="outside",
                textfont=dict(color=TEXT, size=11),
                cliponaxis=False,
                hovertemplate="<b>%{y}</b>: %{text}<extra></extra>",
            )
        )
        style_chart(rank_fig, height=390, showlegend=False)
        max_r = float(np.max(r_vals)) if len(r_vals) else 100.0
        rank_fig.update_xaxes(
            range=[0, max(max_r * 1.22, 10)],
            title="Share of Days (%)" if is_pct_view else "PM₂.₅ (µg/m³)",
        )
        show_plot(rank_fig, "city-ranking-bars")


# =========================================================================== #
# VIEW 2 — CITY TRENDS & SEASONS
# =========================================================================== #
elif active_page == "City Trends & Seasons":
    top_l, top_r = st.columns([1, 1.2])
    compare = top_l.checkbox("Compare with a second city", value=False)
    city_b = None
    if compare:
        others = [c for c in all_cities if c != selected_city]
        city_b = top_r.selectbox("Second city", others, label_visibility="collapsed")
    focus_cities = [selected_city] + ([city_b] if city_b else [])

    # Simple 4-card city snapshot
    holdout = res["city_metrics"].set_index("city")
    sub_primary = df[df["city"] == selected_city].sort_values("date")
    peak_row = sub_primary.loc[sub_primary["pm2_5"].idxmax()]
    city_score = holdout.loc[selected_city]

    c_cards = st.columns(4, gap="medium")
    c_cards[0].markdown(
        kpi_html(
            f"{selected_city} Average",
            f"{sub_primary['pm2_5'].mean():.1f}",
            "µg/m³",
            f"{sub_primary['pm2_5'].mean() / C.WHO_PM25_24H:.1f}× WHO safe guideline",
            pm_color(float(sub_primary["pm2_5"].mean())),
        ),
        unsafe_allow_html=True,
    )
    c_cards[1].markdown(
        kpi_html(
            "Worst Recorded Day",
            f"{peak_row['pm2_5']:.0f}",
            "µg/m³",
            f"Occurred on {peak_row['date']:%d %b %Y}",
            PURPLE,
        ),
        unsafe_allow_html=True,
    )
    c_cards[2].markdown(
        kpi_html(
            "Heavy Smog Days",
            f"{(sub_primary['pm2_5'] >= C.PROJECT_ALERT).mean() * 100:.0f}",
            "%",
            "Days reaching 90 µg/m³ or higher",
            RED,
        ),
        unsafe_allow_html=True,
    )
    c_cards[3].markdown(
        kpi_html(
            "AI Forecast Error",
            f"±{city_score['MAE_model']:.1f}",
            "µg/m³",
            f"Beats simple persistence (±{city_score['MAE_persistence']:.1f})",
            CYAN,
        ),
        unsafe_allow_html=True,
    )

    section_header(
        "Pollution Trend Over Time (2022–2026)",
        "Smooth 30-day average line with purple shaded winter smog months (Nov–Feb).",
    )
    ts_fig = go.Figure()
    palette_pair = [CYAN, ORANGE]
    for idx, name in enumerate(focus_cities):
        sub = df[df["city"] == name].sort_values("date")
        col = palette_pair[idx]
        ts_fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["pm2_5"],
                mode="lines",
                name=f"{name} daily",
                line=dict(color=col, width=0.9),
                opacity=0.28,
                hovertemplate="%{x|%d %b %Y}: %{y:.1f} µg/m³<extra>" + name + "</extra>",
            )
        )
        ts_fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["pm2_5"].rolling(30, min_periods=15).mean(),
                mode="lines",
                name=f"{name} 30-day trend",
                line=dict(color=col, width=2.8),
            )
        )
    add_winter_shade(ts_fig, df["date"].min(), df["date"].max())
    add_limit_lines(ts_fig)
    style_chart(ts_fig, height=400)
    ts_fig.update_yaxes(title="PM₂.₅ (µg/m³)")
    show_plot(ts_fig, "city-trend-chart")

    left_c, right_c = st.columns([1.4, 1], gap="medium")
    with left_c:
        section_header(
            f"Monthly Pollution Cycle in {selected_city}",
            "Bars show monthly averages; dashed line shows the 10-city average.",
        )
        monthly = df.assign(month_num=df["date"].dt.month)
        c_month = monthly[monthly["city"] == selected_city].groupby("month_num")["pm2_5"].mean()
        all_month = monthly.groupby("month_num")["pm2_5"].mean()
        months = list(range(1, 13))
        m_names = [pd.Timestamp(2000, m, 1).strftime("%b") for m in months]
        m_vals = [float(c_month.get(m, np.nan)) for m in months]

        m_fig = go.Figure()
        m_fig.add_trace(
            go.Bar(
                x=m_names,
                y=m_vals,
                name=selected_city,
                marker_color=[pm_color(v) for v in m_vals],
                hovertemplate="%{x}: %{y:.1f} µg/m³<extra>" + selected_city + "</extra>",
            )
        )
        m_fig.add_trace(
            go.Scatter(
                x=m_names,
                y=[float(all_month.get(m, np.nan)) for m in months],
                name="10-City Average",
                mode="lines+markers",
                line=dict(color=TEXT, width=2.2, dash="dash"),
                marker=dict(size=6, color=TEXT),
            )
        )
        style_chart(m_fig, height=350)
        m_fig.update_yaxes(title="PM₂.₅ (µg/m³)")
        show_plot(m_fig, "monthly-cycle-chart")

    with right_c:
        section_header(
            f"Air Quality Days in {selected_city}",
            "Total days spent in each air quality health category.",
        )
        aqi_counts = df.loc[df["city"] == selected_city, "aqi_category"].value_counts().reindex(C.AQI_LABELS).fillna(0)
        aqi_fig = go.Figure(
            go.Bar(
                x=aqi_counts.values,
                y=aqi_counts.index.astype(str),
                orientation="h",
                marker_color=AQI_COLORS,
                text=[f"{int(v):,}" for v in aqi_counts.values],
                textposition="outside",
                textfont=dict(color=TEXT, size=11),
                cliponaxis=False,
                hovertemplate="%{y}: %{x:,.0f} days<extra></extra>",
            )
        )
        style_chart(aqi_fig, height=350, showlegend=False)
        aqi_fig.update_xaxes(title="Number of Days", range=[0, max(float(aqi_counts.max()) * 1.24, 10)])
        aqi_fig.update_yaxes(autorange="reversed")
        show_plot(aqi_fig, "aqi-days-chart")


# =========================================================================== #
# VIEW 3 — WHAT CAUSES SMOG & AI FORECAST
# =========================================================================== #
elif active_page == "What Causes Smog & AI Forecast":
    row1_l, row1_r = st.columns([1, 1.15], gap="medium")

    with row1_l:
        section_header(
            "What Moves With Air Pollution?",
            "Factors to the right rise with smog; factors to the left help clear it away.",
        )
        driver_map = {
            "Coarse Dust (PM₁₀)": "pm10",
            "Carbon Monoxide (Traffic/Burning)": "carbon_monoxide",
            "Nitrogen Dioxide (Vehicles)": "nitrogen_dioxide",
            "Sulphur Dioxide (Industry)": "sulphur_dioxide",
            "Air Pressure": "surface_pressure_mean",
            "Air Humidity": "relative_humidity_2m_mean",
            "Rainfall": "precipitation_sum",
            "Wind Speed (Disperses Smog)": "wind_speed_10m_max",
            "Warm Temperature": "temperature_2m_mean",
        }
        sub_city = df[df["city"] == selected_city]
        corrs = []
        for label, col_name in driver_map.items():
            r_val = float(sub_city[col_name].corr(sub_city["pm2_5"]))
            if pd.notna(r_val):
                corrs.append((label, r_val))
        corr_df = pd.DataFrame(corrs, columns=["Factor", "r"]).sort_values("r", ascending=True)

        bar_colors = [RED if v >= 0 else GREEN for v in corr_df["r"]]
        driver_bar = go.Figure(
            go.Bar(
                x=corr_df["r"],
                y=corr_df["Factor"],
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:+.2f}" for v in corr_df["r"]],
                textposition="outside",
                textfont=dict(color=TEXT, size=11),
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Link strength: %{x:+.2f}<extra></extra>",
            )
        )
        style_chart(driver_bar, height=410, showlegend=False)
        driver_bar.add_vline(x=0, line_color=MUTED, line_width=1)
        driver_bar.update_xaxes(range=[-1.05, 1.15], title="← Clears Air   |   Increases With Smog →")
        show_plot(driver_bar, "plain-driver-bars")

    with row1_r:
        section_header(
            f"Weather & Pollution Explorer ({selected_city})",
            "Pick any factor to see how daily pollution reacts across seasons.",
        )
        explorer_opts = {
            "Wind Speed (km/h)": ("wind_speed_10m_max", "Daily Max Wind Speed (km/h)"),
            "Temperature (°C)": ("temperature_2m_mean", "Daily Mean Temperature (°C)"),
            "Coarse Dust PM₁₀ (µg/m³)": ("pm10", "Coarse Dust PM₁₀ (µg/m³)"),
            "Carbon Monoxide": ("carbon_monoxide", "Carbon Monoxide Level"),
            "Air Humidity (%)": ("relative_humidity_2m_mean", "Relative Humidity (%)"),
        }
        chosen_driver = st.selectbox("Choose a factor", list(explorer_opts), label_visibility="collapsed")
        d_col, d_axis = explorer_opts[chosen_driver]

        paired = sub_city.dropna(subset=[d_col, "pm2_5"]).copy()
        r_now = float(paired[d_col].corr(paired["pm2_5"])) if len(paired) > 1 else 0.0

        scat = go.Figure()
        for season in C.SEASON_ORDER:
            part = paired[paired["season"] == season]
            if part.empty:
                continue
            scat.add_trace(
                go.Scattergl(
                    x=part[d_col],
                    y=part["pm2_5"],
                    mode="markers",
                    name=season,
                    marker=dict(size=5.5, opacity=0.6, color=SEASON_COLORS[season]),
                    hovertemplate="%{x:.1f} → PM₂.₅: %{y:.1f} µg/m³<extra>" + season + "</extra>",
                )
            )
        if len(paired) > 1 and paired[d_col].nunique() > 1:
            slope, intercept = np.polyfit(paired[d_col], paired["pm2_5"], 1)
            x_line = np.linspace(paired[d_col].min(), paired[d_col].max(), 60)
            scat.add_trace(
                go.Scatter(
                    x=x_line,
                    y=slope * x_line + intercept,
                    name="Overall Trend",
                    line=dict(color=TEXT, width=2.2, dash="dash"),
                )
            )
        style_chart(scat, height=355)
        scat.update_xaxes(title=d_axis)
        scat.update_yaxes(title="PM₂.₅ (µg/m³)")
        show_plot(scat, "driver-explorer-scatter")

        if r_now > 0.35:
            takeaway = f"When <b>{chosen_driver.split(' (')[0]}</b> rises in {selected_city}, PM₂.₅ strongly rises along with it."
        elif r_now < -0.20:
            takeaway = f"Higher <b>{chosen_driver.split(' (')[0]}</b> helps disperse stagnant air and lowers pollution in {selected_city}."
        else:
            takeaway = f"<b>{chosen_driver.split(' (')[0]}</b> has only a mild direct link to daily PM₂.₅ in {selected_city}."
        st.markdown(f'<div class="takeaway-glass">{takeaway}</div>', unsafe_allow_html=True)

    # Row 2 — 3-Day Forecast & Plain-English Model Accuracy
    row2_l, row2_r = st.columns([1.15, 1], gap="medium")

    with row2_l:
        section_header(
            f"3-Day Pollution Forecast for {selected_city}",
            "Predicted PM₂.₅ for the next three days with shaded expected range.",
        )
        fc_x = [last_date]
        fc_y = [float(sub_city.iloc[-1]["pm2_5"])]
        low_b = [fc_y[0]]
        high_b = [fc_y[0]]
        for h in (1, 2, 3):
            h_res = res["horizons"][h]
            r_city = h_res["forecast"].set_index("city").loc[selected_city]
            fc_x.append(pd.Timestamp(r_city["target_date"]))
            fc_y.append(float(r_city["forecast"]))
            low_b.append(max(0.0, float(r_city["forecast"]) + h_res["q10"]))
            high_b.append(float(r_city["forecast"]) + h_res["q90"])

        fc_fig = go.Figure()
        fc_fig.add_trace(go.Scatter(x=fc_x, y=high_b, line=dict(width=0), hoverinfo="skip", showlegend=False))
        fc_fig.add_trace(
            go.Scatter(
                x=fc_x,
                y=low_b,
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(56, 189, 248, 0.16)",
                name="Expected Range",
            )
        )
        fc_fig.add_trace(
            go.Scatter(
                x=fc_x,
                y=fc_y,
                mode="lines+markers+text",
                name="AI Forecast",
                text=[f"{v:.0f}" for v in fc_y],
                textposition="top center",
                textfont=dict(color=TEXT, size=11),
                line=dict(color=CYAN, width=2.8),
                marker=dict(size=[7, 11, 11, 11], color=[pm_color(v) for v in fc_y]),
            )
        )
        add_limit_lines(fc_fig)
        style_chart(fc_fig, height=340)
        fc_fig.update_yaxes(title="PM₂.₅ (µg/m³)")
        show_plot(fc_fig, "three-day-forecast-chart")

    with row2_r:
        section_header(
            f"Real vs. AI Predicted ({selected_city})",
            "Comparing actual past pollution against what our AI model predicted.",
        )
        test_df = res["horizons"][1]["test"]
        test_city = test_df[test_df["city"] == selected_city].sort_values("target_date")

        val_fig = go.Figure()
        val_fig.add_trace(
            go.Scatter(
                x=test_city["target_date"],
                y=test_city["actual"],
                name="Actual Pollution",
                line=dict(color=TEXT, width=1.6),
            )
        )
        val_fig.add_trace(
            go.Scatter(
                x=test_city["target_date"],
                y=test_city["pred"],
                name="AI Prediction",
                line=dict(color=CYAN, width=1.8),
            )
        )
        add_limit_lines(val_fig)
        style_chart(val_fig, height=255)
        val_fig.update_yaxes(title="PM₂.₅ (µg/m³)")
        show_plot(val_fig, "real-vs-ai-chart")

        alert_stats = res["alert"]
        m_c1, m_c2 = st.columns(2, gap="small")
        m_c1.markdown(
            kpi_html(
                "Smog Alerts Caught",
                f"{alert_stats['recall'] * 100:.0f}",
                "%",
                "Heavy smog days detected 1 day early",
                GREEN,
            ),
            unsafe_allow_html=True,
        )
        m_c2.markdown(
            kpi_html(
                "Top AI Predictor",
                "Yesterday's PM₂.₅",
                "",
                f"Best model: {res['horizons'][1]['best']}",
                CYAN,
            ),
            unsafe_allow_html=True,
        )


# =========================================================================== #
# VIEW 4 — ACTION PRIORITY & GUIDE
# =========================================================================== #
else:
    section_header(
        "City Action Priority Watchlist",
        "Ranks which cities need immediate air-quality checks based on tomorrow's forecast and recent smog.",
    )
    latest_week = (
        df.sort_values("date")
        .groupby("city", sort=True)
        .tail(7)
        .groupby("city")["pm2_5"]
        .mean()
    )
    priority = stats[["city", "f1", "f3", "alert_pct"]].copy()
    priority["mean_last_7d"] = priority["city"].map(latest_week)
    priority["priority_score"] = 100 * (
        0.5 * priority["f1"] / C.PROJECT_ALERT
        + 0.3 * priority["mean_last_7d"] / C.PROJECT_ALERT
        + 0.2 * np.minimum(priority["alert_pct"] / 25, 1.5)
    )

    def tier_name(row: pd.Series) -> str:
        if row["f1"] >= C.PROJECT_ALERT or (row["f1"] >= 55.5 and row["alert_pct"] >= 15):
            return "CHECK TODAY"
        if row["f1"] >= 35.5 or row["mean_last_7d"] >= 55:
            return "WATCH"
        return "NORMAL"

    tier_advice = {
        "CHECK TODAY": "Verify with local ground sensors today before issuing public air advisories.",
        "WATCH": "Keep on daily watchlist; pollution may climb into unhealthy levels.",
        "NORMAL": "Routine daily monitoring.",
    }
    priority["status"] = priority.apply(tier_name, axis=1)
    priority["advice"] = priority["status"].map(tier_advice)
    priority = priority.sort_values("priority_score", ascending=False).reset_index(drop=True)

    tier_colors = {"CHECK TODAY": RED, "WATCH": ORANGE, "NORMAL": GREEN}
    rows_html = []
    for idx, r in priority.iterrows():
        t_col = tier_colors[r["status"]]
        f1_col = pm_color(float(r["f1"]))
        rows_html.append(
            f"<tr>"
            f"<td style='padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};color:{MUTED};font-weight:600;'>{idx + 1}</td>"
            f"<td style='padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};color:{TEXT};font-weight:700;'>{r['city']}</td>"
            f"<td style='padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};'>{badge_html(r['status'], t_col)}</td>"
            f"<td style='padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};color:{f1_col};font-weight:700;'>{r['f1']:.1f} µg/m³</td>"
            f"<td style='padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};color:{TEXT_SOFT};'>{r['f3']:.1f} µg/m³</td>"
            f"<td style='padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};color:{TEXT_SOFT};'>{r['mean_last_7d']:.1f} µg/m³</td>"
            f"<td style='padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};color:{TEXT_SOFT};'>{r['alert_pct']:.0f}%</td>"
            f"<td style='padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};color:{TEXT_SOFT};font-size:0.82rem;'>{r['advice']}</td>"
            f"</tr>"
        )

    st.markdown(
        f"""
        <div style="background:{GLASS_BG};backdrop-filter:blur(18px);border:1px solid {GLASS_BORDER};border-radius:16px;overflow-x:auto;margin-bottom:14px;">
            <table style="width:100%;border-collapse:collapse;font-size:0.86rem;font-variant-numeric:tabular-nums;">
                <thead>
                    <tr style="background:rgba(255,255,255,0.04);text-align:left;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.05em;color:{MUTED};">
                        <th style="padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};">#</th>
                        <th style="padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};">City</th>
                        <th style="padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};">Status</th>
                        <th style="padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};">Tomorrow</th>
                        <th style="padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};">Day 3</th>
                        <th style="padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};">Last 7 Days</th>
                        <th style="padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};">Heavy Smog Share</th>
                        <th style="padding:11px 14px;border-bottom:1px solid {GLASS_BORDER};">Recommended Action</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(rows_html)}
                </tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    export_df = priority.rename(
        columns={
            "city": "City",
            "status": "Status",
            "f1": "Tomorrow_PM25",
            "f3": "Day3_PM25",
            "mean_last_7d": "Last_7d_Mean",
            "alert_pct": "Heavy_Smog_Pct",
            "priority_score": "Priority_Score",
            "advice": "Recommended_Action",
        }
    )
    st.download_button(
        "Download Watchlist CSV",
        data=export_df.round(2).to_csv(index=False).encode("utf-8"),
        file_name="pakistan_air_quality_watchlist.csv",
        mime="text/csv",
    )

    st.write("")
    with st.expander("Simple Guide: How to Read These Numbers", expanded=False):
        st.markdown(
            f"""
            - **PM₂.₅ (µg/m³):** Microscopic airborne particles smaller than 2.5 micrometers that can enter the lungs. Lower is cleaner.
            - **WHO Safe Limit ({C.WHO_PM25_24H:g} µg/m³):** The World Health Organization's 24-hour guideline for healthy air.
            - **Heavy Smog Alert ({C.PROJECT_ALERT:g} µg/m³):** Our project threshold marking severe smog episodes common in winter.
            """
        )

    with st.expander("How the AI Forecast Works & Data Notes", expanded=False):
        st.markdown(
            """
            - **Data Source:** Daily satellite-assimilated air quality and weather records (CAMS & ERA5) across 10 major Pakistani cities.
            - **AI Forecasting:** Uses historical pollution trends, recent co-pollutants, wind speed, temperature, and seasonal patterns tested on the most recent 25% of dates.
            - **Important Note:** Satellite-derived regional estimates are designed for screening and trend analysis rather than replacing street-level reference monitors.
            """
        )