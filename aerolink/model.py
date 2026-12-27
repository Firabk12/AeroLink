"""Transparent, provisional risk calculations used by the dashboard."""

from __future__ import annotations

from math import atan2, degrees, isfinite, sin, radians
from typing import Iterable


MIN_OPERATING_ELEVATION_DEG = 25.0
COVERAGE_GAP_PLACEHOLDER = 50.0


def classify_resilience(score: float) -> str:
    """Map a 0-100 resilience score to the user-facing risk category."""
    if not 0 <= score <= 100:
        raise ValueError("Resilience score must be between 0 and 100.")
    if score >= 75:
        return "Low"
    if score >= 50:
        return "Moderate"
    if score >= 25:
        return "High"
    return "Severe"


RAIN_COEFFICIENTS = {
    # Representative vertical-polarization approximations based on ITU-R P.838.
    "Ku (12 GHz)": (0.0188, 1.217),
    "Ka (20 GHz)": (0.0751, 1.099),
}
REFERENCE_ATTENUATION_DB = 18.0
REFERENCE_RAIN_PATH_KM = 5.0
RAIN_PATH_REDUCTION_FACTOR = 0.6


def rain_attenuation_db(
    precipitation_mm: float,
    *,
    band: str = "Ka (20 GHz)",
    elevation_deg: float = MIN_OPERATING_ELEVATION_DEG,
    rain_path_km: float = REFERENCE_RAIN_PATH_KM,
) -> float:
    """Estimate slant-path rain attenuation with a compact P.838 proxy.

    Open-Meteo precipitation (mm/h) is treated as rain rate. Coefficients,
    path length, and reduction factor are assumptions, not a calibrated link
    budget or a full ITU-R P.618 calculation.
    """
    if band not in RAIN_COEFFICIENTS:
        raise ValueError(f"Unsupported radio band: {band}")
    if not isfinite(precipitation_mm) or precipitation_mm < 0:
        raise ValueError("Precipitation must be a finite non-negative value.")
    if not isfinite(elevation_deg) or not 0 < elevation_deg <= 90:
        raise ValueError("Elevation angle must be greater than 0 and at most 90 degrees.")
    if not isfinite(rain_path_km) or rain_path_km <= 0:
        raise ValueError("Rain path length must be a finite positive value.")
    coefficient, exponent = RAIN_COEFFICIENTS[band]
    specific_attenuation = coefficient * precipitation_mm**exponent
    effective_slant_path_km = (
        rain_path_km * RAIN_PATH_REDUCTION_FACTOR / sin(radians(elevation_deg))
    )
    return round(specific_attenuation * effective_slant_path_km, 2)


def rain_weather_risk(
    precipitation_mm: float,
    cloud_cover_pct: float,
    *,
    band: str = "Ka (20 GHz)",
    elevation_deg: float = MIN_OPERATING_ELEVATION_DEG,
) -> float:
    """Combine estimated rain attenuation and cloud impact into risk (0-100)."""
    if not isfinite(cloud_cover_pct):
        raise ValueError("Cloud cover must be finite.")
    clouds = min(100.0, max(0.0, cloud_cover_pct))
    attenuation = rain_attenuation_db(
        precipitation_mm,
        band=band,
        elevation_deg=elevation_deg,
    )
    rain_risk = min(100.0, attenuation / REFERENCE_ATTENUATION_DB * 100.0)
    cloud_risk = clouds * 0.15
    return round(min(100.0, 0.85 * rain_risk + 0.15 * cloud_risk), 1)


def resilience_score(
    terrain_risk: float,
    weather_risk: float,
    coverage_gap_risk: float = COVERAGE_GAP_PLACEHOLDER,
) -> float:
    """Apply AeroLink's weighted risk formula and return resilience (0-100)."""
    components = (terrain_risk, weather_risk, coverage_gap_risk)
    if any(not 0 <= value <= 100 for value in components):
        raise ValueError("Risk components must be between 0 and 100.")
    combined_risk = (
        0.55 * terrain_risk + 0.35 * weather_risk + 0.10 * coverage_gap_risk
    )
    return round(100.0 - combined_risk, 1)


def horizon_angle_deg(
    site_elevation_m: float,
    terrain_elevation_m: float,
    distance_m: float,
) -> float:
    """Calculate apparent elevation angle of a terrain sample."""
    if distance_m <= 0:
        raise ValueError("Terrain sample distance must be positive.")
    return degrees(
        atan2(terrain_elevation_m - site_elevation_m, distance_m)
    )


def terrain_risk_score(horizon_angles: Iterable[float]) -> float:
    """Score obstruction across azimuths relative to the 25-degree minimum."""
    angles = list(horizon_angles)
    if not angles:
        raise ValueError("At least one horizon sample is required.")
    obstruction = [
        min(100.0, max(0.0, (angle - MIN_OPERATING_ELEVATION_DEG) * 2.0))
        for angle in angles
    ]
    return round(sum(obstruction) / len(obstruction), 1)
