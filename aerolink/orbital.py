"""Starlink TLE retrieval and terrain-masked satellite visibility."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import StringIO
from math import floor, isfinite
from typing import Any

import requests
from skyfield.api import EarthSatellite, load, wgs84

from aerolink.data import DataUnavailableError
from aerolink.model import MIN_OPERATING_ELEVATION_DEG


STARLINK_TLE_URL = "https://celestrak.org/NORAD/elements/gp.php"
TLE_REQUEST_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class TLERecord:
    name: str
    line1: str
    line2: str


def fetch_starlink_tle() -> dict[str, str]:
    """Fetch the current Starlink general-perturbations TLE catalog."""
    fetched_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    try:
        response = requests.get(
            STARLINK_TLE_URL,
            params={"GROUP": "starlink", "FORMAT": "tle"},
            timeout=TLE_REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise DataUnavailableError(f"Starlink orbital data unavailable: {exc}") from exc

    tle_text = response.text.strip()
    if not tle_text:
        raise DataUnavailableError("CelesTrak returned an empty Starlink TLE catalog.")
    return {"text": tle_text, "fetched_at_utc": fetched_at}


def parse_tle_catalog(tle_text: str) -> list[TLERecord]:
    """Parse a two-line or named three-line element catalog."""
    lines = [line.strip() for line in StringIO(tle_text) if line.strip()]
    records: list[TLERecord] = []
    index = 0
    while index < len(lines):
        current = lines[index]
        if current.startswith("1 "):
            name = f"Starlink {current[2:7].strip()}"
            line1 = current
            index += 1
        else:
            name = current.removeprefix("0 ").strip()
            if index + 1 >= len(lines) or not lines[index + 1].startswith("1 "):
                raise DataUnavailableError(
                    f"Malformed TLE catalog near entry {name or index + 1}."
                )
            line1 = lines[index + 1]
            index += 2
        if index >= len(lines) or not lines[index].startswith("2 "):
            raise DataUnavailableError(f"Missing second TLE line for {name}.")
        records.append(TLERecord(name, line1, lines[index]))
        index += 1

    if not records:
        raise DataUnavailableError("No Starlink TLE records were found.")
    return records


def horizon_at_azimuth(
    azimuth_deg: float,
    horizon_azimuths_deg: list[float],
    horizon_angles_deg: list[float],
) -> float:
    """Interpolate terrain horizon, including north and undefined zenith azimuths.

    Skyfield may report an undefined azimuth when a satellite is directly
    overhead. In that case use the highest sampled horizon as a conservative
    obstruction threshold.
    """
    if len(horizon_azimuths_deg) != len(horizon_angles_deg) or not horizon_angles_deg:
        raise ValueError("Horizon azimuths and angles must have matching non-empty values.")
    if not isfinite(azimuth_deg):
        if any(not isfinite(angle) for angle in horizon_angles_deg):
            raise ValueError("Terrain horizon angles must be finite.")
        return max(horizon_angles_deg)
    if any(
        not isfinite(azimuth) or not isfinite(angle)
        for azimuth, angle in zip(
            horizon_azimuths_deg, horizon_angles_deg, strict=True
        )
    ):
        raise ValueError("Terrain horizon samples must be finite.")
    points = sorted(
        (azimuth % 360.0, angle)
        for azimuth, angle in zip(
            horizon_azimuths_deg, horizon_angles_deg, strict=True
        )
    )
    target = azimuth_deg % 360.0
    extended = [(points[-1][0] - 360.0, points[-1][1]), *points, (points[0][0] + 360.0, points[0][1])]
    for (left_azimuth, left_angle), (right_azimuth, right_angle) in zip(
        extended, extended[1:]
    ):
        if left_azimuth <= target <= right_azimuth:
            fraction = (target - left_azimuth) / (right_azimuth - left_azimuth)
            return left_angle + fraction * (right_angle - left_angle)
    # A single azimuth sample has no interpolation interval; use its horizon.
    if len(points) == 1:
        return points[0][1]
    raise ValueError(f"Unable to interpolate terrain horizon at azimuth {target}°.")


def summarize_visible_tracks(
    sample_times: list[datetime],
    satellite_tracks: list[dict[str, Any]],
    horizon_azimuths_deg: list[float],
    horizon_angles_deg: list[float],
    *,
    sample_interval_minutes: int = 5,
    minimum_elevation_deg: float = MIN_OPERATING_ELEVATION_DEG,
) -> dict[str, Any]:
    """Build terrain-masked satellite passes and hourly coverage-gap estimates."""
    if not sample_times or sample_interval_minutes <= 0:
        raise ValueError("Sample times and a positive sample interval are required.")

    covered = [False] * len(sample_times)
    satellite_counts = [0] * len(sample_times)
    passes: list[dict[str, Any]] = []
    interval = timedelta(minutes=sample_interval_minutes)

    for track in satellite_tracks:
        elevations = track["elevations_deg"]
        azimuths = track["azimuths_deg"]
        if len(elevations) != len(sample_times) or len(azimuths) != len(sample_times):
            raise ValueError(f"Orbital samples for {track['name']} have inconsistent lengths.")

        visible = [
            elevation
            >= max(
                minimum_elevation_deg,
                horizon_at_azimuth(
                    azimuth, horizon_azimuths_deg, horizon_angles_deg
                ),
            )
            for elevation, azimuth in zip(elevations, azimuths, strict=True)
        ]
        for index, is_visible in enumerate(visible):
            if is_visible:
                covered[index] = True
                satellite_counts[index] += 1

        pass_start: int | None = None
        for index in range(len(visible) + 1):
            is_visible = index < len(visible) and visible[index]
            if is_visible and pass_start is None:
                pass_start = index
            elif not is_visible and pass_start is not None:
                end_index = index - 1
                peak_index = max(
                    range(pass_start, end_index + 1),
                    key=elevations.__getitem__,
                )
                passes.append(
                    {
                        "satellite": track["name"],
                        "start_utc": sample_times[pass_start].isoformat(),
                        "end_utc": (sample_times[end_index] + interval).isoformat(),
                        "max_elevation_deg": round(elevations[peak_index], 1),
                        "peak_azimuth_deg": round(azimuths[peak_index] % 360.0, 1),
                    }
                )
                pass_start = None

    hourly: dict[datetime, dict[str, int]] = {}
    for timestamp, is_covered, count in zip(
        sample_times, covered, satellite_counts, strict=True
    ):
        hour = timestamp.replace(minute=0, second=0, microsecond=0)
        totals = hourly.setdefault(hour, {"samples": 0, "covered": 0, "satellites": 0})
        totals["samples"] += 1
        totals["covered"] += int(is_covered)
        totals["satellites"] += count

    hourly_summary = [
        {
            "time_utc": hour.isoformat(),
            "covered_fraction_pct": round(100.0 * counts["covered"] / counts["samples"], 1),
            "coverage_gap_risk": round(
                100.0 * (1.0 - counts["covered"] / counts["samples"]), 1
            ),
            "mean_visible_satellites": round(
                counts["satellites"] / counts["samples"], 2
            ),
        }
        for hour, counts in sorted(hourly.items())
    ]
    return {"hourly": hourly_summary, "passes": passes}


def predict_starlink_visibility(
    latitude: float,
    longitude: float,
    elevation_m: float,
    horizon_azimuths_deg: list[float],
    horizon_angles_deg: list[float],
    *,
    tle_text: str,
    start_time: datetime | None = None,
    duration_hours: int = 24,
    sample_interval_minutes: int = 5,
) -> dict[str, Any]:
    """Propagate the catalog and find above-terrain visibility for 24 hours."""
    if duration_hours <= 0 or sample_interval_minutes <= 0:
        raise ValueError("Duration and sample interval must be positive.")
    start = start_time or datetime.now(timezone.utc)
    if start.tzinfo is None:
        raise ValueError("Start time must include a timezone.")
    start = start.astimezone(timezone.utc)
    sample_count = floor(duration_hours * 60 / sample_interval_minutes)
    sample_times = [
        start + timedelta(minutes=index * sample_interval_minutes)
        for index in range(sample_count)
    ]

    timescale = load.timescale(builtin=True)
    skyfield_times = timescale.from_datetimes(sample_times)
    observer = wgs84.latlon(latitude, longitude, elevation_m=elevation_m)
    tracks: list[dict[str, Any]] = []
    for record in parse_tle_catalog(tle_text):
        try:
            satellite = EarthSatellite(record.line1, record.line2, record.name, timescale)
            topocentric = (satellite - observer).at(skyfield_times)
            altitudes, azimuths, _ = topocentric.altaz()
        except (ValueError, TypeError) as exc:
            raise DataUnavailableError(
                f"Could not propagate TLE for {record.name}: {exc}"
            ) from exc
        tracks.append(
            {
                "name": record.name,
                "elevations_deg": altitudes.degrees.tolist(),
                "azimuths_deg": azimuths.degrees.tolist(),
            }
        )

    result = summarize_visible_tracks(
        sample_times,
        tracks,
        horizon_azimuths_deg,
        horizon_angles_deg,
        sample_interval_minutes=sample_interval_minutes,
    )
    result["sample_interval_minutes"] = sample_interval_minutes
    result["catalog_satellite_count"] = len(tracks)
    result["start_utc"] = sample_times[0].isoformat()
    result["end_utc"] = (sample_times[-1] + timedelta(minutes=sample_interval_minutes)).isoformat()
    return result
