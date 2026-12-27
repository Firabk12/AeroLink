# AeroLink

A terrain- and weather-aware LEO connectivity risk simulator for clinics and
disaster-response sites. This repository currently contains the first runnable
dashboard milestone: live Open-Meteo elevation and weather data, an obstruction
profile, four nearby placement comparisons, a seven-day risk timeline, and CSV
export.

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

## What the current score means

The dashboard combines terrain risk, weather risk, and coverage-gap risk using
the requested weights: `0.55`, `0.35`, and `0.10`. Weather and elevation are
fetched live. **Orbital pass prediction is not implemented yet**, so the app
uses a clearly disclosed neutral coverage-gap assumption of 50/100. Treat the
result as an early planning estimate, not a prediction or guarantee of
satellite availability.

Terrain is sampled in 12 directions at three distances, and the horizon chart
shows the maximum sampled obstruction angle per direction. Placement
alternatives are 100 m north, east, south, and west of the entered coordinate.
Weather impact is a transparent heuristic based on forecast precipitation and
cloud cover, not a calibrated Ku/Ka link budget.

The CSV includes hourly forecast values, score components, coordinate,
generation time, and the current model assumptions. Data are cached in memory
for 30 minutes while the Streamlit process is running.

## Next milestones

1. Add cached CelesTrak TLE retrieval and Skyfield pass prediction.
2. Mask passes against sampled terrain and calculate real coverage-gap risk.
3. Improve weather attenuation and placement comparison with pass-specific
   slant paths.
4. Add PDF reports, durable SQLite input caching, and deployment guidance.

## Tests

Run the model unit tests with:

```bash
python -m unittest discover -s tests
```
