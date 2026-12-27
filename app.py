"""Streamlit dashboard for the first AeroLink planning milestone."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import folium
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from aerolink.data import (
    DataUnavailableError,
    Site,
    fetch_forecast,
    fetch_terrain_profiles,
    terrain_candidates,
)
from aerolink.model import (
    COVERAGE_GAP_PLACEHOLDER,
    classify_resilience,
    rain_attenuation_db,
    rain_weather_risk,
    resilience_score,
    terrain_risk_score,
)
from aerolink.map_utils import clicked_coordinates
from aerolink.orbital import fetch_starlink_tle, predict_starlink_visibility
from aerolink.reporting import generate_site_report


st.set_page_config(page_title="AeroLink", layout="wide")
st.title("AeroLink")
st.caption("Terrain- and weather-aware LEO connectivity planning")

DEMOS = {
    "Addis Ababa, Ethiopia": (8.9806, 38.7578),
    "Bahir Dar, Ethiopia": (11.5942, 37.3907),
    "Gondar, Ethiopia": (12.6030, 37.4521),
    "Mekelle, Ethiopia": (13.4967, 39.4753),
    "Hawassa, Ethiopia": (7.0621, 38.4762),
    "Dire Dawa, Ethiopia": (9.6009, 41.8501),
    "Custom coordinates": (8.9806, 38.7578),
}


def set_demo_coordinates() -> None:
    if st.session_state.demo_location == "Custom coordinates":
        return
    latitude, longitude = DEMOS[st.session_state.demo_location]
    st.session_state.latitude = latitude
    st.session_state.longitude = longitude


if "latitude" not in st.session_state:
    st.session_state.latitude, st.session_state.longitude = DEMOS[
        "Addis Ababa, Ethiopia"
    ]
if "demo_location" not in st.session_state:
    st.session_state.demo_location = "Addis Ababa, Ethiopia"
if "last_applied_map_click" not in st.session_state:
    st.session_state.last_applied_map_click = None

st.sidebar.header("Site")
picker_map = folium.Map(
    location=[st.session_state.latitude, st.session_state.longitude],
    zoom_start=6,
    control_scale=True,
)
folium.Marker(
    [st.session_state.latitude, st.session_state.longitude],
    tooltip="Current analysis site",
).add_to(picker_map)
map_result = st_folium(
    picker_map,
    height=260,
    key="site_location_picker",
    returned_objects=["last_clicked"],
)
selected_coordinates = clicked_coordinates(
    map_result.get("last_clicked") if map_result else None
)
if (
    selected_coordinates is not None
    and selected_coordinates != st.session_state.last_applied_map_click
):
    st.session_state.latitude, st.session_state.longitude = selected_coordinates
    st.session_state.demo_location = "Custom coordinates"
    st.session_state.last_applied_map_click = selected_coordinates
st.sidebar.caption("Click the map to choose a site, or enter coordinates below.")
st.sidebar.selectbox(
    "Example location",
    list(DEMOS),
    key="demo_location",
    on_change=set_demo_coordinates,
)
latitude = st.sidebar.number_input(
    "Latitude", min_value=-90.0, max_value=90.0, step=0.0001, format="%.4f", key="latitude"
)
longitude = st.sidebar.number_input(
    "Longitude",
    min_value=-180.0,
    max_value=180.0,
    step=0.0001,
    format="%.4f",
    key="longitude",
)
site_name = st.sidebar.text_input("Site name", value="Planning site")
band = st.sidebar.selectbox("Radio band assumption", ["Ka (20 GHz)", "Ku (12 GHz)"])


@st.cache_data(ttl=1800, show_spinner=False)
def cached_forecast(lat: float, lon: float) -> dict:
    return fetch_forecast(lat, lon)


@st.cache_data(ttl=86400, show_spinner=False)
def cached_terrain(lat: float, lon: float, name: str) -> dict:
    return fetch_terrain_profiles(terrain_candidates(Site(name, lat, lon)))


@st.cache_data(ttl=7200, show_spinner=False)
def cached_tle_catalog() -> dict:
    return fetch_starlink_tle()


@st.cache_data(ttl=3600, show_spinner=False)
def cached_orbital_visibility(
    lat: float,
    lon: float,
    elevation_m: float,
    azimuths: list[float],
    horizons: list[float],
    tle_text: str,
    start_utc: str,
) -> dict:
    return predict_starlink_visibility(
        lat,
        lon,
        elevation_m,
        azimuths,
        horizons,
        tle_text=tle_text,
        start_time=datetime.fromisoformat(start_utc),
    )


site = Site(site_name.strip() or "Planning site", latitude, longitude)
try:
    with st.spinner("Loading live weather and terrain data..."):
        forecast = cached_forecast(site.latitude, site.longitude)
        profiles = cached_terrain(site.latitude, site.longitude, site.name)
except DataUnavailableError as exc:
    st.error(str(exc))
    st.info("Check your internet connection and try again. The public data sources may be temporarily unavailable.")
    st.stop()

center_profile = profiles["Center"]
orbital = None
orbital_error = None
now_utc = datetime.now(timezone.utc)
orbital_start = now_utc.replace(
    minute=(now_utc.minute // 5) * 5,
    second=0,
    microsecond=0,
)
try:
    with st.spinner("Propagating Starlink orbits and masking terrain..."):
        tle_catalog = cached_tle_catalog()
        orbital = cached_orbital_visibility(
            site.latitude,
            site.longitude,
            float(center_profile["site_elevation_m"]),
            center_profile["azimuths"],
            center_profile["horizon_angles_deg"],
            tle_catalog["text"],
            orbital_start.isoformat(),
        )
except DataUnavailableError as exc:
    orbital_error = str(exc)

terrain_risk = terrain_risk_score(center_profile["horizon_angles_deg"])
hourly = forecast["hourly"]
generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
rows = []
for index, forecast_time in enumerate(hourly["time"]):
    weather_risk = rain_weather_risk(
        float(hourly["precipitation"][index] or 0.0),
        float(hourly["cloud_cover"][index] or 0.0),
        band=band,
    )
    forecast_hour = pd.to_datetime(forecast_time, utc=True).floor("h")
    orbit_hour = None
    if orbital:
        orbit_hour = next(
            (
                item
                for item in orbital["hourly"]
                if pd.Timestamp(item["time_utc"]) == forecast_hour
            ),
            None,
        )
    coverage_gap_risk = (
        orbit_hour["coverage_gap_risk"]
        if orbit_hour
        else COVERAGE_GAP_PLACEHOLDER
    )
    score = resilience_score(terrain_risk, weather_risk, coverage_gap_risk)
    rows.append(
        {
            "time_utc": forecast_time,
            "precipitation_mm": float(hourly["precipitation"][index] or 0.0),
            "cloud_cover_pct": float(hourly["cloud_cover"][index] or 0.0),
            "terrain_risk": terrain_risk,
            "weather_risk": weather_risk,
            "coverage_gap_risk": coverage_gap_risk,
            "visible_satellites_mean": (
                orbit_hour["mean_visible_satellites"] if orbit_hour else None
            ),
            "resilience_score": score,
            "risk_level": classify_resilience(score),
        }
    )
predictions = pd.DataFrame(rows)
predictions["time_utc"] = pd.to_datetime(predictions["time_utc"], utc=True)
now = pd.Timestamp.now(tz="UTC")
next_24h = predictions[
    (predictions["time_utc"] >= now)
    & (predictions["time_utc"] < now + pd.Timedelta(hours=24))
]
if next_24h.empty:
    st.error("The weather source returned no forecast hours in the next 24 hours.")
    st.stop()
current = next_24h.iloc[0]

st.warning(
    "Planning estimate only—not a guarantee of satellite availability. "
    "Passes use current two-line elements, five-minute samples, a 25° minimum "
    "elevation and the sampled terrain horizon."
)
if orbital_error:
    st.warning(
        f"Orbital prediction is unavailable, so the coverage-gap component "
        f"uses the neutral 50/100 placeholder: {orbital_error}"
    )
elif orbital:
    st.caption(
        f"Propagated {orbital['catalog_satellite_count']:,} Starlink TLEs · "
        f"TLE {tle_catalog['cache_status']} from {tle_catalog['source']} · "
        f"catalog fetched {tle_catalog['fetched_at_utc']} · "
        f"{orbital['sample_interval_minutes']}-minute sampling."
    )
    if tle_catalog["cache_status"] == "stale":
        st.warning(
            "Neither the Hugging Face mirror nor CelesTrak could refresh the catalog. "
            "AeroLink is using the "
            f"last valid cached TLE (up to five days old): {tle_catalog['refresh_error']}"
        )

metric_columns = st.columns(4)
metric_columns[0].metric(
    "Resilience score",
    f"{current['resilience_score']:.0f}/100",
    f"{current['risk_level']} risk",
)
metric_columns[1].metric("Terrain risk", f"{terrain_risk:.0f}/100")
metric_columns[2].metric("Weather risk now", f"{current['weather_risk']:.0f}/100")
metric_columns[3].metric(
    "Coverage-gap risk",
    f"{current['coverage_gap_risk']:.0f}/100",
    (
        f"{current['visible_satellites_mean']:.2f} mean visible"
        if current["visible_satellites_mean"] is not None
        else "neutral placeholder"
    ),
)
current_attenuation = rain_attenuation_db(
    float(current["precipitation_mm"]),
    band=band,
)
st.caption(
    f"Weather proxy: {current_attenuation:.2f} dB estimated rain attenuation "
    f"at the 25° reference elevation ({band}); not a calibrated link budget."
)

st.subheader("Site overview")
overview_col, radar_col = st.columns([1, 1])
with overview_col:
    overview_map = folium.Map(location=[latitude, longitude], zoom_start=11)
    folium.Marker([latitude, longitude], tooltip=site.name).add_to(overview_map)
    st_folium(
        overview_map,
        height=350,
        key="site_overview_map",
        returned_objects=[],
    )
    st.caption(f"{site.name} · {latitude:.4f}, {longitude:.4f} · {generated_at}")
with radar_col:
    radar = go.Figure()
    radar.add_trace(
        go.Scatterpolar(
            r=center_profile["horizon_angles_deg"],
            theta=center_profile["azimuths"],
            fill="toself",
            name="Terrain horizon",
            line_color="#45b8ac",
        )
    )
    radar.update_layout(
        title="Terrain obstruction horizon",
        polar={
            "radialaxis": {"range": [0, 60], "title": "Elevation angle (°)"},
            "angularaxis": {"direction": "clockwise", "rotation": 90},
        },
        height=390,
        margin={"l": 35, "r": 35, "t": 55, "b": 35},
        showlegend=False,
    )
    st.plotly_chart(radar, use_container_width=True)
    st.caption("Elevation samples: 12 azimuths × 3 distances (250 m, 750 m, 1.5 km).")

st.subheader("Connectivity-risk timeline")
window_columns = st.columns(2)
lowest_window = next_24h.loc[next_24h["resilience_score"].idxmin()]
highest_window = next_24h.loc[next_24h["resilience_score"].idxmax()]
window_columns[0].metric(
    "Highest-risk hour",
    lowest_window["time_utc"].strftime("%H:%M UTC"),
    f"{lowest_window['risk_level']} · resilience {lowest_window['resilience_score']:.0f}",
)
window_columns[1].metric(
    "Lowest-risk hour",
    highest_window["time_utc"].strftime("%H:%M UTC"),
    f"{highest_window['risk_level']} · resilience {highest_window['resilience_score']:.0f}",
)
severe_hours = next_24h[next_24h["risk_level"] == "Severe"]
if not severe_hours.empty:
    severe_times = ", ".join(
        timestamp.strftime("%H:%M UTC") for timestamp in severe_hours["time_utc"]
    )
    st.warning(f"Severe-risk forecast hours: {severe_times}")
if orbital:
    st.caption(
        "The next 24 hours use terrain-masked orbital samples. Beyond the "
        "orbital window, coverage-gap risk remains at the neutral placeholder."
    )

timeline_col, week_col = st.columns([1, 1])
with timeline_col:
    st.markdown("**Next 24 hours**")
    chart_24h = go.Figure()
    chart_24h.add_trace(
        go.Scatter(
            x=next_24h["time_utc"],
            y=next_24h["resilience_score"],
            mode="lines",
            fill="tozeroy",
            line={"color": "#45b8ac"},
            name="Resilience",
            hovertemplate="%{x|%H:%M UTC}<br>Resilience %{y:.0f}/100<extra></extra>",
        )
    )
    chart_24h.update_yaxes(range=[0, 100], title="Resilience (higher is better)")
    chart_24h.update_layout(height=300, margin={"l": 20, "r": 20, "t": 20, "b": 20})
    st.plotly_chart(chart_24h, use_container_width=True)
with week_col:
    st.markdown("**Seven-day view**")
    daily = predictions.assign(
        day=predictions["time_utc"].dt.strftime("%a %d"),
    ).groupby("day", sort=False)["resilience_score"].mean()
    daily_chart = go.Figure(
        go.Bar(x=daily.index, y=daily.values, marker_color="#45b8ac")
    )
    daily_chart.update_yaxes(range=[0, 100], title="Average resilience (0-100)")
    daily_chart.update_layout(height=300, margin={"l": 20, "r": 20, "t": 20, "b": 20})
    st.plotly_chart(daily_chart, use_container_width=True)
    st.caption("Forecast weather is live; terrain and coverage-gap assumptions are held constant.")

st.subheader("Placement comparison")
placement_rows = []
for candidate in terrain_candidates(site):
    profile = profiles[candidate.name]
    risk = terrain_risk_score(profile["horizon_angles_deg"])
    candidate_score = resilience_score(
        risk,
        float(current["weather_risk"]),
        float(current["coverage_gap_risk"]),
    )
    placement_rows.append(
        {
            "Placement": candidate.name,
            "Coordinates": f"{candidate.latitude:.5f}, {candidate.longitude:.5f}",
            "Terrain risk": risk,
            "Weather risk": float(current["weather_risk"]),
            "Coverage-gap risk": float(current["coverage_gap_risk"]),
            "Resilience score": candidate_score,
            "Risk reduction vs center": round(
                candidate_score
                - resilience_score(
                    terrain_risk,
                    float(current["weather_risk"]),
                    float(current["coverage_gap_risk"]),
                ),
                1,
            ),
        }
    )
placements = pd.DataFrame(placement_rows).sort_values(
    ["Resilience score", "Terrain risk"], ascending=[False, True]
)
st.dataframe(placements, hide_index=True, use_container_width=True)
recommended = placements.iloc[0]
st.info(
    f"Best sampled placement: **{recommended['Placement']}** "
    f"({recommended['Coordinates']}). Composite resilience includes terrain, "
    "the same forecast weather, and the site's coverage-gap estimate. Candidate "
    "positions do not yet have independent orbital propagation."
)
st.caption(
    "Placement scores use each candidate's terrain profile with shared weather "
    "and site coverage-gap components. They are planning comparisons, not "
    "independent satellite-availability predictions."
)

if orbital:
    st.subheader("Terrain-visible Starlink passes")
    pass_table = pd.DataFrame(orbital["passes"])
    if pass_table.empty:
        st.info("No passes above the terrain horizon and 25° minimum were found in this window.")
    else:
        pass_table["start_utc"] = pd.to_datetime(pass_table["start_utc"], utc=True)
        pass_table["end_utc"] = pd.to_datetime(pass_table["end_utc"], utc=True)
        st.dataframe(
            pass_table.sort_values("start_utc").head(20),
            hide_index=True,
            use_container_width=True,
        )

st.subheader("Export")
export = predictions.copy()
export.insert(0, "site_name", site.name)
export.insert(1, "latitude", latitude)
export.insert(2, "longitude", longitude)
export.insert(3, "generated_at_utc", generated_at)
export["model_assumptions"] = (
    "next 24h coverage gap uses five-minute terrain-masked Starlink TLE samples; "
    "later coverage gap uses neutral 50/100; weather attenuation is a heuristic; "
    "terrain uses 12 azimuths at 250m, 750m, 1500m"
)
st.download_button(
    "Download seven-day CSV",
    data=export.to_csv(index=False).encode("utf-8"),
    file_name="aerolink-risk-forecast.csv",
    mime="text/csv",
)

report_forecast = [
    {
        "time_utc": row["time_utc"],
        "precipitation_mm": float(row["precipitation_mm"]),
        "cloud_cover_pct": float(row["cloud_cover_pct"]),
        "weather_risk": float(row["weather_risk"]),
        "resilience_score": float(row["resilience_score"]),
        "risk_level": row["risk_level"],
    }
    for row in next_24h.to_dict(orient="records")
]
pdf_report = generate_site_report(
    site_name=site.name,
    latitude=site.latitude,
    longitude=site.longitude,
    generated_at_utc=generated_at,
    score=float(current["resilience_score"]),
    risk_level=str(current["risk_level"]),
    terrain_risk=terrain_risk,
    weather_risk=float(current["weather_risk"]),
    coverage_gap_risk=float(current["coverage_gap_risk"]),
    band=band,
    weather_timestamp=forecast.get("fetched_at_utc", "unknown"),
    terrain_timestamp=center_profile.get("fetched_at_utc", "unknown"),
    orbital_source=tle_catalog["source"] if orbital else "Unavailable",
    orbital_timestamp=tle_catalog["fetched_at_utc"] if orbital else "Unavailable",
    precipitation_mm=float(current["precipitation_mm"]),
    cloud_cover_pct=float(current["cloud_cover_pct"]),
    horizon_azimuths=center_profile["azimuths"],
    horizon_angles=center_profile["horizon_angles_deg"],
    placements=placements.to_dict(orient="records"),
    forecast_rows=report_forecast,
)
st.download_button(
    "Download printable PDF site report",
    data=pdf_report,
    file_name="aerolink-site-report.pdf",
    mime="application/pdf",
)
