"""Open-Meteo data retrieval and terrain sampling."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import atan2, cos, degrees, radians, sin
from typing import Any

import requests


FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
REQUEST_TIMEOUT_SECONDS = 20
AZIMUTHS_DEG = tuple(range(0, 360, 30))
SAMPLE_DISTANCES_M = (250.0, 750.0, 1500.0)


class DataUnavailableError(RuntimeError):
    """Raised when a public data source cannot provide usable data."""


@dataclass(frozen=True)
class Site:
    name: str
    latitude: float
    longitude: float


def fetch_forecast(latitude: float, longitude: float) -> dict[str, Any]:
    """Fetch seven days of hourly precipitation and cloud forecast data."""
    try:
        response = requests.get(
            FORECAST_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "hourly": "precipitation,cloud_cover,weather_code",
                "forecast_days": 7,
                "timezone": "UTC",
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise DataUnavailableError(f"Weather forecast unavailable: {exc}") from exc

    hourly = payload.get("hourly", {})
    required = ("time", "precipitation", "cloud_cover", "weather_code")
    if any(key not in hourly for key in required):
        raise DataUnavailableError("Weather response is missing hourly forecast fields.")
    lengths = {len(hourly[key]) for key in required}
    if len(lengths) != 1 or not hourly["time"]:
        raise DataUnavailableError("Weather response contains inconsistent hourly data.")
    return {
        "hourly": hourly,
        "timezone": payload.get("timezone", "UTC"),
        "fetched_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "source": FORECAST_URL,
    }


def offset_site(site: Site, north_m: float = 0.0, east_m: float = 0.0) -> Site:
    """Move a site by local north/east offsets using a small-area approximation."""
    latitude = site.latitude + north_m / 111_320.0
    longitude_scale = 111_320.0 * cos(radians(site.latitude))
    if abs(longitude_scale) < 1.0:
        raise ValueError("East/west offsets are undefined at this latitude.")
    longitude = site.longitude + east_m / longitude_scale
    return Site(site.name, latitude, longitude)


def terrain_candidates(site: Site) -> list[Site]:
    """Return the center point plus four 100 m cardinal placement options."""
    return [
        Site("Center", site.latitude, site.longitude),
        offset_site(Site("North 100 m", site.latitude, site.longitude), north_m=100),
        offset_site(Site("East 100 m", site.latitude, site.longitude), east_m=100),
        offset_site(Site("South 100 m", site.latitude, site.longitude), north_m=-100),
        offset_site(Site("West 100 m", site.latitude, site.longitude), east_m=-100),
    ]


def fetch_terrain_profiles(sites: list[Site]) -> dict[str, dict[str, Any]]:
    """Fetch elevation samples and build one 12-direction horizon per site."""
    sample_points: list[tuple[str, int | None, int | None, float, float]] = []
    for site in sites:
        sample_points.append((site.name, None, None, site.latitude, site.longitude))
        for azimuth in AZIMUTHS_DEG:
            for distance in SAMPLE_DISTANCES_M:
                bearing = radians(azimuth)
                north_m = distance * cos(bearing)
                east_m = distance * sin(bearing)
                point = offset_site(site, north_m=north_m, east_m=east_m)
                sample_points.append(
                    (site.name, azimuth, int(distance), point.latitude, point.longitude)
                )

    elevations: list[float] = []
    try:
        for start in range(0, len(sample_points), 80):
            chunk = sample_points[start : start + 80]
            response = requests.get(
                ELEVATION_URL,
                params={
                    "latitude": ",".join(f"{point[3]:.6f}" for point in chunk),
                    "longitude": ",".join(f"{point[4]:.6f}" for point in chunk),
                },
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            data = response.json()
            batch = data.get("elevation")
            if not isinstance(batch, list) or len(batch) != len(chunk):
                raise DataUnavailableError("Elevation response has an unexpected shape.")
            if any(value is None for value in batch):
                raise DataUnavailableError("Elevation data is missing for one or more samples.")
            elevations.extend(float(value) for value in batch)
    except (requests.RequestException, ValueError) as exc:
        raise DataUnavailableError(f"Terrain elevation unavailable: {exc}") from exc

    grouped: dict[str, dict[str, Any]] = {}
    for sample, elevation in zip(sample_points, elevations, strict=True):
        name, azimuth, distance, _, _ = sample
        site_profile = grouped.setdefault(
            name, {"site_elevation_m": None, "samples": {bearing: [] for bearing in AZIMUTHS_DEG}}
        )
        if azimuth is None:
            site_profile["site_elevation_m"] = elevation
        else:
            site_profile["samples"][azimuth].append((distance, elevation))

    for profile in grouped.values():
        site_elevation = profile["site_elevation_m"]
        if site_elevation is None:
            raise DataUnavailableError("Elevation response did not include a site elevation.")
        horizons = []
        for azimuth in AZIMUTHS_DEG:
            angles = [
                degrees(atan2(elevation - site_elevation, distance))
                for distance, elevation in profile["samples"][azimuth]
            ]
            horizons.append(max(angles, default=0.0))
        profile["azimuths"] = list(AZIMUTHS_DEG)
        profile["horizon_angles_deg"] = horizons
        profile["fetched_at_utc"] = datetime.now(timezone.utc).replace(
            microsecond=0
        ).isoformat()
        profile["source"] = ELEVATION_URL
    return grouped
