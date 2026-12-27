"""Streamlit dashboard for the first AeroLink planning milestone."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import folium
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
from aerolink.orbital import (
    fetch_starlink_tle,
    predict_starlink_visibility_for_sites,
)
from aerolink.reporting import generate_site_report


st.set_page_config(page_title="AeroLink", layout="wide")
st.markdown(
    """
    <style>
    .aerolink-hero {
        position: relative;
        overflow: hidden;
        min-height: 178px;
        padding: 26px 32px;
        border: 1px solid rgba(69, 184, 172, .32);
        border-radius: 20px;
        background: radial-gradient(ellipse at 80% 20%, rgba(69,184,172,.20), transparent 36%),
                    linear-gradient(115deg, #102b3a 0%, #153f4b 58%, #15584f 100%);
        color: #f5fbfa;
        box-shadow: 0 16px 42px rgba(12, 42, 52, .16);
        margin: 0 0 14px 0;
    }
    .aerolink-hero h1 {
        color: #f5fbfa;
        font-size: clamp(2rem, 5vw, 3.2rem);
        line-height: 1;
        letter-spacing: -.04em;
        margin: 0 0 10px 0;
    }
    .aerolink-hero p {
        color: #c7e2df;
        font-size: 1.02rem;
        margin: 0;
        max-width: 620px;
    }
    .aerolink-hero .tag {
        display: inline-block;
        border: 1px solid rgba(168, 232, 222, .32);
        border-radius: 999px;
        padding: 5px 10px;
        margin-bottom: 13px;
        color: #a8e8de;
        font-size: .74rem;
        letter-spacing: .08em;
        text-transform: uppercase;
    }
    .aerolink-sky {
        position: absolute;
        width: 210px;
        height: 210px;
        top: -20px;
        right: 5%;
        border: 1px solid rgba(196, 242, 233, .18);
        border-radius: 50%;
        animation: aerolink-pulse 5s ease-in-out infinite;
    }
    .aerolink-sky:before, .aerolink-sky:after {
        content: "";
        position: absolute;
        inset: 22px;
        border: 1px solid rgba(196, 242, 233, .16);
        border-radius: 50%;
        transform: rotateX(62deg) rotate(-24deg);
    }
    .aerolink-sky:after { inset: 45px; transform: rotateX(62deg) rotate(36deg); }
    .aerolink-earth {
        position: absolute;
        width: 48px;
        height: 48px;
        left: 50%;
        top: 50%;
        border-radius: 50%;
        transform: translate(-50%, -50%);
        background: radial-gradient(circle at 32% 28%, #a8e8de, #45b8ac 48%, #17636a 78%);
        box-shadow: 0 0 32px rgba(69, 184, 172, .62);
    }
    .aerolink-orbit {
        position: absolute;
        inset: 0;
        animation: aerolink-spin 8s linear infinite;
    }
    .aerolink-satellite {
        position: absolute;
        top: 8px;
        left: 50%;
        font-size: 22px;
        filter: drop-shadow(0 0 7px rgba(168,232,222,.85));
        transform: translateX(-50%);
    }
    @keyframes aerolink-spin { to { transform: rotate(360deg); } }
    @keyframes aerolink-pulse { 50% { opacity: .68; transform: scale(1.035); } }
    @media (prefers-reduced-motion: reduce) {
        .aerolink-orbit, .aerolink-sky { animation: none; }
    }
    @media (max-width: 640px) {
        .aerolink-hero { padding: 22px; }
        .aerolink-sky { right: -70px; opacity: .65; }
        .aerolink-hero p { max-width: 75%; }
    }
    </style>
    <section class="aerolink-hero" aria-label="AeroLink connectivity-risk dashboard">
      <div class="aerolink-sky" aria-hidden="true">
        <div class="aerolink-earth"></div>
        <div class="aerolink-orbit"><span class="aerolink-satellite">🛰️</span></div>
      </div>
      <span class="tag">Site connectivity planner</span>
      <h1>AeroLink</h1>
      <p>See how terrain, weather, and estimated satellite visibility shape a site's connectivity risk.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

if "welcome_dismissed" not in st.session_state:
    st.session_state.welcome_dismissed = False

if not st.session_state.welcome_dismissed:
    welcome_col, dismiss_col = st.columns([5, 1])
    with welcome_col:
        st.info(
            "**Welcome!** Choose an Ethiopian example or click the map, then "
            "explore the terrain profile, risk timeline, placement comparison, "
            "and printable field report below."
        )
    with dismiss_col:
        st.button(
            "Start exploring",
            key="dismiss_welcome",
            type="primary",
            use_container_width=True,
            on_click=lambda: st.session_state.update(welcome_dismissed=True),
        )

with st.expander("About AeroLink · quick start · how to read this dashboard", expanded=False):
    about_col, steps_col = st.columns(2)
    with about_col:
        st.markdown(
            """
            **What is AeroLink?**

            A planning tool that combines elevation samples, weather forecasts,
            and estimated low-Earth-orbit satellite visibility to help compare
            connectivity risk at a field site. It is a student project and an
            early planning simulator—not a service-availability guarantee.

            **How to use it**

            1. Pick an Ethiopian city, click the sidebar map, or enter coordinates.
            2. Give the site a name and choose a Ku or Ka weather assumption.
            3. Review the score, terrain radar, satellite paths, pass windows,
               hourly risk, and placement table.
            4. Download a CSV or printable PDF for your field notes.
            """
        )
    with steps_col:
        st.markdown(
            """
            **Reading the score**

            Resilience runs from 0–100 (higher is better). Risk labels are Low
            (75–100), Moderate (50–74), High (25–49), and Severe (0–24).
            Terrain, weather, and coverage-gap components are shown separately.

            **What the estimates include—and miss**

            - Terrain is sampled in 12 directions at 250 m, 750 m, and 1.5 km.
            - Weather uses forecast rain/cloud data and a simplified band-specific
              attenuation proxy, not a calibrated radio link budget.
            - Orbital passes use current orbital elements and five-minute samples
              when a feed is available; beyond the 24-hour pass window the
              coverage component uses a neutral placeholder.
            - Each placement candidate gets its own orbital visibility and
              terrain-mask calculation; candidates share the selected site's
              forecast weather because the offsets are only 100 m apart.
            - The terrain radar shows sampled paths for up to 12 satellites;
              the timeline shows up to 12 strong terrain-visible pass windows.
            - Buildings, dish hardware, network scheduling, and real service
              availability are not modeled. Each placement candidate gets its
              own terrain-masked orbital prediction; nearby sites share the
              selected site's weather forecast.
            """
        )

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
    help="Jump to a sample site in Ethiopia, or choose Custom coordinates to keep your map/manual selection.",
)
latitude = st.sidebar.number_input(
    "Latitude",
    min_value=-90.0,
    max_value=90.0,
    step=0.0001,
    format="%.4f",
    key="latitude",
    help="North/south position in decimal degrees. Clicking the map fills this in.",
)
longitude = st.sidebar.number_input(
    "Longitude",
    min_value=-180.0,
    max_value=180.0,
    step=0.0001,
    format="%.4f",
    key="longitude",
    help="East/west position in decimal degrees. Clicking the map fills this in.",
)
site_name = st.sidebar.text_input("Site name", value="Planning site")
band = st.sidebar.selectbox(
    "Radio band assumption",
    ["Ka (20 GHz)", "Ku (12 GHz)"],
    help="Select the representative frequency used by the simplified rain attenuation estimate.",
)
st.sidebar.caption(
    "The animated satellite is decorative; predicted paths and placement "
    "visibility are calculated only when orbital data are available."
)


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
def cached_orbital_visibility_for_sites(
    sites: list[dict],
    tle_text: str,
    omm_records: list[dict] | None,
    start_utc: str,
) -> dict:
    return predict_starlink_visibility_for_sites(
        sites,
        tle_text=tle_text or None,
        omm_records=omm_records,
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
placement_sites = terrain_candidates(site)
orbital = None
orbital_by_site: dict[str, dict] = {}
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
        site_orbit_inputs = [
            {
                "name": candidate.name,
                "latitude": candidate.latitude,
                "longitude": candidate.longitude,
                "elevation_m": float(profiles[candidate.name]["site_elevation_m"]),
                "horizon_azimuths_deg": profiles[candidate.name]["azimuths"],
                "horizon_angles_deg": profiles[candidate.name]["horizon_angles_deg"],
            }
            for candidate in placement_sites
        ]
        orbital_by_site = cached_orbital_visibility_for_sites(
            site_orbit_inputs,
            tle_catalog.get("text", ""),
            tle_catalog.get("omm_records"),
            orbital_start.isoformat(),
        )
        orbital = orbital_by_site["Center"]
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
    "Passes use current orbital elements, five-minute samples, a 25° minimum "
    "elevation and the sampled terrain horizon."
)
if orbital_error:
    st.warning(
        f"Orbital prediction is unavailable, so the coverage-gap component "
        f"uses the neutral 50/100 placeholder: {orbital_error}"
    )
elif orbital:
    st.caption(
        f"Propagated {orbital['catalog_satellite_count']:,} Starlink objects · "
        f"Elements {tle_catalog['cache_status']} from {tle_catalog['source']} · "
        f"catalog fetched {tle_catalog['fetched_at_utc']} · "
        f"{orbital['sample_interval_minutes']}-minute sampling."
    )
    if tle_catalog["cache_status"] == "stale":
        st.warning(
            "Neither the Hugging Face mirror nor CelesTrak OMM could refresh the catalog. "
            "AeroLink is using the "
            f"last valid cached orbital catalog (up to five days old): {tle_catalog['refresh_error']}"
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
    visible_legend_added = False
    obstructed_legend_added = False
    for track in orbital["tracks"] if orbital else []:
        if any(elevation is not None for elevation in track["visible_elevations_deg"]):
            radar.add_trace(
                go.Scatterpolar(
                    r=track["visible_elevations_deg"],
                    theta=track["azimuths_deg"],
                    mode="lines+markers",
                    connectgaps=False,
                    name="Terrain-visible path",
                    legendgroup="visible",
                    showlegend=not visible_legend_added,
                    line={"color": "#38bdf8", "width": 2},
                    marker={"size": 4},
                    text=track["times_utc"],
                    customdata=[track["satellite"]] * len(track["times_utc"]),
                    hovertemplate=(
                        "%{customdata}<br>%{text}"
                        "<br>Azimuth %{theta:.0f}° · elevation %{r:.1f}°"
                        "<extra></extra>"
                    ),
                )
            )
            visible_legend_added = True
        if any(
            elevation is not None
            for elevation in track["obstructed_elevations_deg"]
        ):
            radar.add_trace(
                go.Scatterpolar(
                    r=track["obstructed_elevations_deg"],
                    theta=track["azimuths_deg"],
                    mode="lines+markers",
                    connectgaps=False,
                    name="Terrain-obstructed path",
                    legendgroup="obstructed",
                    showlegend=not obstructed_legend_added,
                    line={"color": "#fb7185", "width": 2, "dash": "dash"},
                    marker={"size": 4},
                    text=track["times_utc"],
                    customdata=[track["satellite"]] * len(track["times_utc"]),
                    hovertemplate=(
                        "%{customdata} · blocked by terrain"
                        "<br>%{text}"
                        "<br>Azimuth %{theta:.0f}° · elevation %{r:.1f}°"
                        "<extra></extra>"
                    ),
                )
            )
            obstructed_legend_added = True
    radar.update_layout(
        title="Terrain horizon & predicted satellite paths",
        polar={
            "radialaxis": {"range": [0, 90], "title": "Elevation angle (°)"},
            "angularaxis": {"direction": "clockwise", "rotation": 90},
        },
        height=440,
        margin={"l": 35, "r": 35, "t": 55, "b": 35},
        showlegend=bool(orbital and orbital["tracks"]),
    )
    st.plotly_chart(radar, use_container_width=True)
    st.caption(
        "Terrain is sampled in 12 directions × 3 distances. Satellite paths show "
        "the 12 tracks with the highest sampled elevation; red dashed segments "
        "are above 25° but hidden by the terrain horizon."
        if orbital and orbital["tracks"]
        else "Elevation samples: 12 azimuths × 3 distances (250 m, 750 m, 1.5 km). "
        "Satellite paths appear when orbital data are available."
    )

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
    chart_24h = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.72, 0.28],
        subplot_titles=("Resilience forecast", "Terrain-visible pass windows"),
    )
    chart_24h.add_trace(
        go.Scatter(
            x=next_24h["time_utc"],
            y=next_24h["resilience_score"],
            mode="lines",
            fill="tozeroy",
            line={"color": "#45b8ac"},
            name="Resilience",
            hovertemplate="%{x|%H:%M UTC}<br>Resilience %{y:.0f}/100<extra></extra>",
        ),
        row=1,
        col=1,
    )
    pass_window_start = next_24h["time_utc"].min()
    pass_window_end = next_24h["time_utc"].max() + pd.Timedelta(hours=1)
    pass_candidates = []
    if orbital:
        for pass_item in orbital["passes"]:
            start = pd.to_datetime(pass_item["start_utc"], utc=True)
            end = pd.to_datetime(pass_item["end_utc"], utc=True)
            if end > pass_window_start and start < pass_window_end:
                pass_candidates.append(
                    {
                        **pass_item,
                        "start": max(start, pass_window_start),
                        "end": min(end, pass_window_end),
                    }
                )
    pass_candidates.sort(
        key=lambda pass_item: pass_item["max_elevation_deg"], reverse=True
    )
    displayed_passes = pass_candidates[:12]
    if displayed_passes:
        for pass_item in displayed_passes:
            label = (
                f"{pass_item['satellite']} · "
                f"{pass_item['start'].strftime('%H:%M')}"
            )
            chart_24h.add_trace(
                go.Scatter(
                    x=[pass_item["start"], pass_item["end"]],
                    y=[label, label],
                    mode="lines",
                    line={"color": "#45b8ac", "width": 8},
                    showlegend=False,
                    hovertemplate=(
                        f"{pass_item['satellite']}<br>"
                        "%{x|%H:%M UTC}<br>"
                        f"Peak elevation {pass_item['max_elevation_deg']:.1f}°"
                        "<extra></extra>"
                    ),
                ),
                row=2,
                col=1,
            )
        chart_24h.update_yaxes(
            categoryorder="array",
            categoryarray=[
                f"{item['satellite']} · {item['start'].strftime('%H:%M')}"
                for item in displayed_passes
            ],
            autorange="reversed",
            title="Satellite",
            row=2,
            col=1,
        )
    else:
        chart_24h.add_annotation(
            text="No terrain-visible pass windows in this forecast period",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="y2 domain",
            showarrow=False,
            font={"color": "#64748b"},
        )
        chart_24h.update_yaxes(visible=False, row=2, col=1)
    chart_24h.update_yaxes(
        range=[0, 100],
        title="Resilience (higher is better)",
        row=1,
        col=1,
    )
    chart_24h.update_xaxes(title="Time (UTC)", row=2, col=1)
    chart_24h.update_layout(
        height=430,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        showlegend=False,
    )
    st.plotly_chart(chart_24h, use_container_width=True)
    if len(pass_candidates) > len(displayed_passes):
        st.caption(
            f"Showing the {len(displayed_passes)} strongest pass windows by peak "
            f"elevation out of {len(pass_candidates)} terrain-visible passes."
        )
    elif displayed_passes:
        st.caption(
            "Bars show predicted time above both the 25° minimum elevation and "
            "the sampled terrain horizon."
        )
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
placement_hour = pd.Timestamp(current["time_utc"]).floor("h")
for candidate in placement_sites:
    profile = profiles[candidate.name]
    risk = terrain_risk_score(profile["horizon_angles_deg"])
    candidate_orbital = orbital_by_site.get(candidate.name)
    candidate_orbit_hour = next(
        (
            item
            for item in candidate_orbital["hourly"]
            if pd.Timestamp(item["time_utc"]) == placement_hour
        ),
        None,
    ) if candidate_orbital else None
    candidate_coverage_risk = (
        candidate_orbit_hour["coverage_gap_risk"]
        if candidate_orbit_hour
        else COVERAGE_GAP_PLACEHOLDER
    )
    candidate_score = resilience_score(
        risk,
        float(current["weather_risk"]),
        float(candidate_coverage_risk),
    )
    placement_rows.append(
        {
            "Placement": candidate.name,
            "Coordinates": f"{candidate.latitude:.5f}, {candidate.longitude:.5f}",
            "Terrain risk": risk,
            "Weather risk": float(current["weather_risk"]),
            "Coverage-gap risk": float(candidate_coverage_risk),
            "Mean visible satellites": (
                candidate_orbit_hour["mean_visible_satellites"]
                if candidate_orbit_hour
                else None
            ),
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
    "the selected site's forecast weather, and orbital coverage calculated at "
    "that candidate's coordinates and terrain horizon."
)
st.caption(
        "Each candidate has an independent 24-hour orbital visibility calculation "
        "with its own elevation and terrain horizon. Candidates share the selected "
        "site's weather forecast; the 100 m offsets are too close for meaningful "
        "weather variation at this forecast resolution."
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
