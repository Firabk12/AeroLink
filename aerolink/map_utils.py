"""Helpers for safe map-based site selection."""

from __future__ import annotations

from math import isfinite
from typing import Any


def clicked_coordinates(last_clicked: Any) -> tuple[float, float] | None:
    """Return valid latitude/longitude values from a Folium click payload."""
    if not isinstance(last_clicked, dict):
        return None
    try:
        latitude = float(last_clicked["lat"])
        longitude = float(last_clicked["lng"])
    except (KeyError, TypeError, ValueError):
        return None
    if (
        not isfinite(latitude)
        or not isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        return None
    return round(latitude, 4), round(longitude, 4)
