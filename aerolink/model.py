"""Transparent, provisional risk calculations used by the dashboard."""

from __future__ import annotations

from math import atan2, degrees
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


def rain_weather_risk(precipitation_mm: float, cloud_cover_pct: float) -> float:
    """Estimate weather risk from hourly rain and cloud cover (0-100)."""
    rain = max(0.0, precipitation_mm)
    clouds = min(100.0, max(0.0, cloud_cover_pct))

    # A deliberately conservative Ka-band-inspired proxy, not a link budget:
    # approximate attenuation over a fixed 10 km path and normalize at 18 dB.
    estimated_attenuation_db = 10.0 * (0.12 * rain**1.1)
    rain_risk = min(100.0, estimated_attenuation_db / 18.0 * 100.0)
    cloud_risk = clouds * 0.15
    return round(min(100.0, max(rain_risk, cloud_risk)), 1)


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
