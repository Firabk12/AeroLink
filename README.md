# AeroLink

A terrain- and weather-aware LEO connectivity risk simulator for clinics and
disaster-response sites. This repository currently contains the first runnable
dashboard milestone: live Open-Meteo elevation and weather data, an obstruction
profile, four nearby placement comparisons, a seven-day risk timeline, and CSV
export. It also retrieves Starlink orbital elements from public providers and calculates
terrain-masked visibility for the next 24 hours with Skyfield.

## Run it locally

You need Python 3.10 or newer.

```bash
git clone https://github.com/Firabk12/AeroLink.git
cd AeroLink
python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the app and start Streamlit:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL (usually <http://localhost:8501>) to open in your
browser. No API key is needed. The app queries the public Open-Meteo forecast
and elevation APIs; an internet connection is required.

Use the site map in the sidebar to click a location; its coordinates populate
the latitude and longitude fields. You can still select an example or type
coordinates directly. The dashboard opens over Ethiopia with presets for
Addis Ababa, Bahir Dar, Gondar, Mekelle, Hawassa, and Dire Dawa.

The dashboard includes an animated welcome banner and an expandable in-app
guide covering site selection, score interpretation, data assumptions, and
exports.

## What the current score means

The dashboard combines terrain risk, weather risk, and coverage-gap risk using
the requested weights: `0.55`, `0.35`, and `0.10`. Weather and elevation are
fetched live. Starlink elements are propagated in Skyfield at five-minute
intervals for the next 24 hours. AeroLink refreshes the Hugging Face Parquet
TLE mirror first, then falls back
to CelesTrak's JSON OMM format rather than legacy TLE, and retains a local
validated catalog.
A sample counts as visible only when it clears both the 25-degree
minimum operating elevation and the sampled terrain horizon. The hourly
coverage-gap component is the fraction of samples without any visible
satellite. The terrain radar overlays sampled satellite arcs: solid blue marks
terrain-visible portions and dashed red marks portions hidden by the terrain
horizon. The next-24-hour timeline also shows up to 12 of the strongest
terrain-visible pass windows. Beyond the 24-hour orbital window, the coverage
component remains the clearly disclosed neutral assumption of 50/100.

This is a planning estimate, not a prediction or guarantee of satellite
availability. Orbital element age and uncertainty, antenna performance, network scheduling,
buildings, and local obstructions are not modeled.

Terrain is sampled in 12 directions at three distances, and the horizon chart
shows the maximum sampled obstruction angle per direction. Placement
alternatives are 100 m north, east, south, and west of the entered coordinate.
Every candidate's 24-hour orbital visibility is calculated independently using
its own coordinates, site elevation, and terrain horizon. To keep comparisons
efficient, satellite positions are propagated once and reused for all candidate
observers. Candidate sites share the selected location's weather forecast
because they are only 100 m apart.
Weather impact now uses representative Ku (12 GHz) or Ka (20 GHz)
rain-specific attenuation coefficients, a fixed rain-path assumption, and
cloud cover. Select the band in the sidebar. These estimates are transparent
proxies, not a calibrated link budget or full ITU-R P.618 calculation.

The CSV includes hourly forecast values, score components, coordinate,
generation time, and the current model assumptions. Weather forecasts are
cached in memory for 30 minutes, terrain for 24 hours, and orbital catalogs for
two hours while the Streamlit process is running. Catalogs are also saved
to `~/.cache/aerolink/starlink-tle.json` (override with
`AEROLINK_TLE_CACHE`) and are not requested from CelesTrak more than once per
two hours. If both orbital-element sources are unavailable, AeroLink uses the
last valid local catalog for up to five days and shows a stale-data warning.
`AEROLINK_TLE_MIRROR_URL` can override the default direct Hugging Face Parquet
URL; AeroLink validates its required `name`, `line1`, and `line2` columns
before using the catalog.
The PDF export includes the selected site, score components, sampled terrain
horizon, placement comparison, next-24-hour forecast, source timestamps, and
model limitations. Placement scores combine each candidate's terrain and
independent orbital coverage with the site's shared current weather forecast.

## Next milestones

1. Extend orbital propagation to all seven forecast days and cache inputs in
   SQLite.
2. Improve weather attenuation with pass-specific slant paths.
3. Add deployment guidance.

## Tests

Run the model unit tests with:

```bash
python -m unittest discover -s tests
```
