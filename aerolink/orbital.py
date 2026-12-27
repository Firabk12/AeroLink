"""Starlink TLE retrieval and terrain-masked satellite visibility."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO
from io import StringIO
from math import floor, isfinite
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlparse

import requests
import pandas as pd
import numpy as np
from pyarrow import ArrowException
from skyfield.api import EarthSatellite, load, wgs84
from skyfield.framelib import itrs

from aerolink.data import DataUnavailableError
from aerolink.model import MIN_OPERATING_ELEVATION_DEG


STARLINK_OMM_URL = "https://celestrak.org/NORAD/elements/gp.php"
STARLINK_PARQUET_URL = (
    "https://huggingface.co/datasets/juliensimon/starlink-tle-latest/"
    "resolve/main/data/starlink.parquet?download=true"
)
TLE_REQUEST_TIMEOUT_SECONDS = 30
TLE_REFRESH_INTERVAL = timedelta(hours=2)
MAX_CACHED_TLE_AGE = timedelta(days=5)
TLE_CACHE_PATH_ENV = "AEROLINK_TLE_CACHE"
TLE_MIRROR_URL_ENV = "AEROLINK_TLE_MIRROR_URL"
TLE_USER_AGENT = "AeroLink/0.1 (LEO connectivity planning simulator)"
_tle_cache_lock = Lock()


@dataclass(frozen=True)
class TLERecord:
    name: str
    line1: str
    line2: str


def _default_tle_cache_path() -> Path:
    configured_path = os.environ.get(TLE_CACHE_PATH_ENV)
    if configured_path:
        return Path(configured_path).expanduser()
    return Path.home() / ".cache" / "aerolink" / "starlink-tle.json"


def _read_tle_cache(path: Path) -> dict[str, str] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        fetched_at = datetime.fromisoformat(payload["fetched_at_utc"])
        source = payload["source"]
        catalog_format = payload.get("format", "tle")
        if not isinstance(source, str):
            raise ValueError("Invalid cache field types.")
        if fetched_at.tzinfo is None:
            raise ValueError("Cached timestamp has no timezone.")
        if catalog_format == "omm":
            records = payload["omm_records"]
            validate_omm_catalog(records)
            catalog = {"format": "omm", "omm_records": records}
        elif catalog_format == "tle":
            text = payload["text"]
            if not isinstance(text, str):
                raise ValueError("Invalid cached TLE field type.")
            parse_tle_catalog(text)
            catalog = {"format": "tle", "text": text}
        else:
            raise ValueError(f"Unsupported cached orbital format: {catalog_format}")
        return {
            **catalog,
            "fetched_at_utc": fetched_at.astimezone(timezone.utc).isoformat(),
            "source": source,
        }
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    except DataUnavailableError:
        return None


def _read_refresh_state(path: Path) -> dict[str, str] | None:
    state_path = path.with_name(f"{path.name}.state")
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        error = payload.get("error", "")
        if not isinstance(error, str):
            return None
        state = {"error": error}
        for key in ("last_attempt_utc", "mirror_attempt_utc", "celestrak_attempt_utc"):
            value = payload.get(key)
            if value:
                attempted_at = datetime.fromisoformat(value)
                if attempted_at.tzinfo is None:
                    return None
                state[key] = attempted_at.astimezone(timezone.utc).isoformat()
        # Migrate the old shared timestamp as a CelesTrak attempt. It must not
        # prevent the newly configured primary mirror from being tried.
        if (
            "celestrak_attempt_utc" not in state
            and "mirror_attempt_utc" not in state
            and "last_attempt_utc" in state
        ):
            state["celestrak_attempt_utc"] = state["last_attempt_utc"]
        return state
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _atomic_write_json(path: Path, payload: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        temporary_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        temporary_path.replace(path)
    except OSError as exc:
        temporary_path.unlink(missing_ok=True)
        raise DataUnavailableError(f"Could not persist Starlink orbital cache: {exc}") from exc


def _write_refresh_state(
    path: Path,
    *,
    now: datetime,
    mirror_attempt: datetime | None,
    celestrak_attempt: datetime | None,
    error: str,
) -> None:
    payload = {
        "last_attempt_utc": now.replace(microsecond=0).isoformat(),
        "error": error,
    }
    if mirror_attempt:
        payload["mirror_attempt_utc"] = mirror_attempt.replace(microsecond=0).isoformat()
    if celestrak_attempt:
        payload["celestrak_attempt_utc"] = (
            celestrak_attempt.replace(microsecond=0).isoformat()
        )
    _atomic_write_json(path.with_name(f"{path.name}.state"), payload)


def _write_tle_cache(path: Path, catalog: dict[str, str]) -> None:
    _atomic_write_json(path, catalog)


def _download_tle(url: str) -> str:
    try:
        response = requests.get(
            url,
            headers={"User-Agent": TLE_USER_AGENT},
            timeout=TLE_REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise DataUnavailableError(f"Starlink orbital data unavailable from {url}: {exc}") from exc

    if urlparse(url).path.lower().endswith(".parquet"):
        try:
            frame = pd.read_parquet(BytesIO(response.content), columns=["name", "line1", "line2"])
            if frame.empty or frame[["name", "line1", "line2"]].isna().any().any():
                raise ValueError("Parquet catalog is empty or has missing TLE fields.")
            text = "\n".join(
                f"{name}\n{line1}\n{line2}"
                for name, line1, line2 in frame[["name", "line1", "line2"]].itertuples(
                    index=False, name=None
                )
            )
        except (ArrowException, ImportError, OSError, ValueError, TypeError) as exc:
            raise DataUnavailableError(
                f"Could not read Starlink Parquet catalog from {url}: {exc}"
            ) from exc
    else:
        text = response.text.strip()
    try:
        parse_tle_catalog(text)
    except DataUnavailableError as exc:
        raise DataUnavailableError(
            f"Orbital data source returned an invalid TLE catalog: {url}"
        ) from exc
    return text


OMM_REQUIRED_FIELDS = frozenset(
    {
        "OBJECT_NAME",
        "OBJECT_ID",
        "CENTER_NAME",
        "REF_FRAME",
        "TIME_SYSTEM",
        "MEAN_ELEMENT_THEORY",
        "EPOCH",
        "MEAN_MOTION",
        "ECCENTRICITY",
        "INCLINATION",
        "RA_OF_ASC_NODE",
        "ARG_OF_PERICENTER",
        "MEAN_ANOMALY",
        "EPHEMERIS_TYPE",
        "CLASSIFICATION_TYPE",
        "NORAD_CAT_ID",
        "ELEMENT_SET_NO",
        "REV_AT_EPOCH",
        "BSTAR",
        "MEAN_MOTION_DOT",
        "MEAN_MOTION_DDOT",
    }
)


def validate_omm_catalog(records: Any) -> list[dict[str, Any]]:
    """Validate required OMM fields before caching or propagating a catalog."""
    if not isinstance(records, list) or not records:
        raise DataUnavailableError("CelesTrak returned an empty or invalid OMM catalog.")
    validated: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise DataUnavailableError(f"OMM catalog record {index + 1} is not an object.")
        missing = OMM_REQUIRED_FIELDS.difference(record)
        if missing:
            raise DataUnavailableError(
                f"OMM catalog record {index + 1} is missing fields: "
                f"{', '.join(sorted(missing))}."
            )
        validated.append(record)
    return validated


def _download_celestrak_omm() -> list[dict[str, Any]]:
    """Download modern OMM JSON rather than the legacy five-digit TLE format."""
    try:
        response = requests.get(
            STARLINK_OMM_URL,
            params={"GROUP": "starlink", "FORMAT": "json"},
            headers={"User-Agent": TLE_USER_AGENT},
            timeout=TLE_REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return validate_omm_catalog(response.json())
    except requests.RequestException as exc:
        raise DataUnavailableError(
            f"Starlink orbital OMM data unavailable from CelesTrak: {exc}"
        ) from exc
    except (ValueError, TypeError) as exc:
        raise DataUnavailableError(
            f"CelesTrak returned invalid Starlink OMM JSON: {exc}"
        ) from exc


def fetch_starlink_tle(
    *,
    cache_path: str | Path | None = None,
    now: datetime | None = None,
    refresh_interval: timedelta = TLE_REFRESH_INTERVAL,
    max_cached_age: timedelta = MAX_CACHED_TLE_AGE,
) -> dict[str, str]:
    """Reuse a validated local catalog and refresh orbital data at most every two hours.

    The Hugging Face Parquet TLE mirror is primary; CelesTrak OMM JSON is the
    modern-format fallback. A recent valid cache is returned if both fail.
    """
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        raise ValueError("Cache evaluation time must include a timezone.")
    current_time = current_time.astimezone(timezone.utc)
    path = Path(cache_path) if cache_path is not None else _default_tle_cache_path()

    with _tle_cache_lock:
        cached = _read_tle_cache(path)
        cache_age = (
            current_time - datetime.fromisoformat(cached["fetched_at_utc"])
            if cached
            else None
        )
        refresh_state = _read_refresh_state(path)
        mirror_attempt = (
            datetime.fromisoformat(refresh_state["mirror_attempt_utc"])
            if refresh_state and refresh_state.get("mirror_attempt_utc")
            else datetime.fromisoformat(cached["fetched_at_utc"])
            if cached and not refresh_state
            else None
        )
        celestrak_attempt = (
            datetime.fromisoformat(refresh_state["celestrak_attempt_utc"])
            if refresh_state and refresh_state.get("celestrak_attempt_utc")
            else None
        )
        if mirror_attempt and current_time - mirror_attempt < refresh_interval:
            if cached and cache_age is not None and cache_age <= max_cached_age:
                status = "cached" if cache_age < refresh_interval else "stale"
                return {
                    **cached,
                    "cache_status": status,
                    "refresh_error": refresh_state["error"] if refresh_state else "",
                }
            if refresh_state and refresh_state["error"]:
                raise DataUnavailableError(
                    f"{refresh_state['error']} (refresh is throttled for two hours after each attempt)"
                )
            raise DataUnavailableError(
                "Starlink orbital catalog refresh is throttled after the recent mirror attempt."
            )

        refresh_errors: list[str] = []
        downloaded: dict[str, str] | None = None
        attempted_mirror = False
        mirror_url = os.environ.get(TLE_MIRROR_URL_ENV, STARLINK_PARQUET_URL).strip()
        parsed_url = urlparse(mirror_url)
        if parsed_url.scheme != "https" or not parsed_url.netloc:
            refresh_errors.append("Configured TLE mirror must be a direct HTTPS URL.")
        else:
            attempted_mirror = True
            try:
                text = _download_tle(mirror_url)
                downloaded = {
                    "text": text,
                    "format": "tle",
                    "fetched_at_utc": current_time.replace(microsecond=0).isoformat(),
                    "source": mirror_url,
                }
            except DataUnavailableError as exc:
                refresh_errors.append(str(exc))

        attempted_celestrak = False
        if downloaded is None and (
            celestrak_attempt is None
            or current_time - celestrak_attempt >= refresh_interval
        ):
            attempted_celestrak = True
            try:
                records = _download_celestrak_omm()
                downloaded = {
                    "format": "omm",
                    "omm_records": records,
                    "fetched_at_utc": current_time.replace(microsecond=0).isoformat(),
                    "source": "CelesTrak OMM JSON",
                }
            except DataUnavailableError as exc:
                refresh_errors.append(str(exc))
        elif downloaded is None and celestrak_attempt is not None:
            refresh_errors.append(
                "CelesTrak OMM refresh is throttled for two hours after its last attempt."
            )

        refresh_error = "; ".join(refresh_errors)
        if attempted_mirror:
            mirror_attempt = current_time
        if attempted_celestrak:
            celestrak_attempt = current_time

        if (
            downloaded is None
            and cached
            and cache_age is not None
            and cache_age <= max_cached_age
        ):
            _write_refresh_state(
                path,
                now=current_time,
                mirror_attempt=mirror_attempt,
                celestrak_attempt=celestrak_attempt,
                error=refresh_error,
            )
            return {
                **cached,
                "cache_status": "stale",
                "refresh_error": refresh_error,
            }

        if downloaded is not None:
            _write_tle_cache(path, downloaded)
            _write_refresh_state(
                path,
                now=current_time,
                mirror_attempt=mirror_attempt,
                celestrak_attempt=celestrak_attempt,
                error="",
            )
            return {**downloaded, "cache_status": "updated", "refresh_error": ""}

        _write_refresh_state(
            path,
            now=current_time,
            mirror_attempt=mirror_attempt,
            celestrak_attempt=celestrak_attempt,
            error=refresh_error,
        )

        if cached:
            refresh_error = (
                f"{refresh_error}; cached orbital elements are {cache_age} old, exceeding "
                f"the {max_cached_age} maximum"
            )
        raise DataUnavailableError(
            refresh_error or "No usable Starlink orbital-element catalog is available."
        )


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
    satellite_tracks: Iterable[dict[str, Any]],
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
    path_candidates: list[dict[str, Any]] = []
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
        peak_elevation = max(elevations)
        if peak_elevation >= minimum_elevation_deg and (
            len(path_candidates) < 12
            or peak_elevation > path_candidates[-1]["peak_elevation_deg"]
        ):
            path_candidates.append(
                {
                    "satellite": track["name"],
                    "peak_elevation_deg": round(peak_elevation, 1),
                    "times_utc": [timestamp.isoformat() for timestamp in sample_times],
                    "azimuths_deg": [
                        round(azimuth % 360.0, 1) if isfinite(azimuth) else None
                        for azimuth in azimuths
                    ],
                    "visible_elevations_deg": [
                        round(elevation, 1) if is_visible else None
                        for elevation, is_visible in zip(elevations, visible, strict=True)
                    ],
                    "obstructed_elevations_deg": [
                        round(elevation, 1)
                        if elevation >= minimum_elevation_deg and not is_visible
                        else None
                        for elevation, is_visible in zip(elevations, visible, strict=True)
                    ],
                }
            )
            path_candidates.sort(
                key=lambda path: path["peak_elevation_deg"], reverse=True
            )
            del path_candidates[12:]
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
    return {
        "hourly": hourly_summary,
        "passes": passes,
        "tracks": path_candidates,
    }


def predict_starlink_visibility(
    latitude: float,
    longitude: float,
    elevation_m: float,
    horizon_azimuths_deg: list[float],
    horizon_angles_deg: list[float],
    *,
    tle_text: str | None = None,
    omm_records: list[dict[str, Any]] | None = None,
    start_time: datetime | None = None,
    duration_hours: int = 24,
    sample_interval_minutes: int = 5,
) -> dict[str, Any]:
    """Propagate the catalog and find above-terrain visibility for one site."""
    result = predict_starlink_visibility_for_sites(
        [
            {
                "name": "site",
                "latitude": latitude,
                "longitude": longitude,
                "elevation_m": elevation_m,
                "horizon_azimuths_deg": horizon_azimuths_deg,
                "horizon_angles_deg": horizon_angles_deg,
            }
        ],
        tle_text=tle_text,
        omm_records=omm_records,
        start_time=start_time,
        duration_hours=duration_hours,
        sample_interval_minutes=sample_interval_minutes,
    )
    return result["site"]


def predict_starlink_visibility_for_sites(
    sites: list[dict[str, Any]],
    *,
    tle_text: str | None = None,
    omm_records: list[dict[str, Any]] | None = None,
    start_time: datetime | None = None,
    duration_hours: int = 24,
    sample_interval_minutes: int = 5,
) -> dict[str, dict[str, Any]]:
    """Predict terrain-masked visibility for multiple sites in one propagation.

    Satellite positions are propagated once and reused for every observer,
    keeping nearby placement comparisons both independent and efficient.
    """
    if duration_hours <= 0 or sample_interval_minutes <= 0:
        raise ValueError("Duration and sample interval must be positive.")
    if not sites:
        raise ValueError("At least one observer site is required.")
    start = start_time or datetime.now(timezone.utc)
    if start.tzinfo is None:
        raise ValueError("Start time must include a timezone.")
    start = start.astimezone(timezone.utc)
    sample_count = floor(duration_hours * 60 / sample_interval_minutes)
    sample_times = [
        start + timedelta(minutes=index * sample_interval_minutes)
        for index in range(sample_count)
    ]
    if not sample_times:
        raise ValueError("Duration must include at least one orbital sample.")

    timescale = load.timescale(builtin=True)
    skyfield_times = timescale.from_datetimes(sample_times)
    if (tle_text is None) == (omm_records is None):
        raise ValueError("Provide exactly one of tle_text or omm_records.")
    satellite_inputs = (
        [(record.name, record) for record in parse_tle_catalog(tle_text)]
        if tle_text is not None
        else [
            (str(record["OBJECT_NAME"]), record)
            for record in validate_omm_catalog(omm_records)
        ]
    )
    prepared_sites = []
    site_names: set[str] = set()
    for site in sites:
        try:
            name = str(site["name"])
            latitude = float(site["latitude"])
            longitude = float(site["longitude"])
            elevation_m = float(site["elevation_m"])
            horizon_azimuths = site["horizon_azimuths_deg"]
            horizon_angles = site["horizon_angles_deg"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid observer site specification: {exc}") from exc
        if name in site_names:
            raise ValueError(f"Observer site names must be unique: {name}.")
        site_names.add(name)
        observer = wgs84.latlon(latitude, longitude, elevation_m=elevation_m)
        observer_xyz = observer.at(skyfield_times).frame_xyz(itrs).km
        phi = np.radians(latitude)
        lam = np.radians(longitude)
        prepared_sites.append(
            {
                "name": name,
                "observer_xyz": observer_xyz,
                "east_axis": np.array([-np.sin(lam), np.cos(lam), 0.0]),
                "north_axis": np.array(
                    [
                        -np.sin(phi) * np.cos(lam),
                        -np.sin(phi) * np.sin(lam),
                        np.cos(phi),
                    ]
                ),
                "up_axis": np.array(
                    [
                        np.cos(phi) * np.cos(lam),
                        np.cos(phi) * np.sin(lam),
                        np.sin(phi),
                    ]
                ),
                "horizon_azimuths_deg": horizon_azimuths,
                "horizon_angles_deg": horizon_angles,
            }
        )

    propagated_positions: list[tuple[str, np.ndarray]] = []
    for name, record in satellite_inputs:
        try:
            if isinstance(record, TLERecord):
                satellite = EarthSatellite(record.line1, record.line2, record.name, timescale)
            else:
                satellite = EarthSatellite.from_omm(timescale, record)
            satellite_xyz = satellite.at(skyfield_times).frame_xyz(itrs).km
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise DataUnavailableError(
                f"Could not propagate orbital elements for {name}: {exc}"
            ) from exc
        propagated_positions.append((name, satellite_xyz))

    results: dict[str, dict[str, Any]] = {}
    for site in prepared_sites:
        def site_tracks():
            for satellite_name, satellite_xyz in propagated_positions:
                delta = satellite_xyz - site["observer_xyz"]
                east = site["east_axis"] @ delta
                north = site["north_axis"] @ delta
                up = site["up_axis"] @ delta
                elevations = np.degrees(np.arctan2(up, np.hypot(east, north)))
                azimuths = np.degrees(np.arctan2(east, north)) % 360.0
                yield {
                    "name": satellite_name,
                    "elevations_deg": elevations.tolist(),
                    "azimuths_deg": azimuths.tolist(),
                }

        result = summarize_visible_tracks(
            sample_times,
            site_tracks(),
            site["horizon_azimuths_deg"],
            site["horizon_angles_deg"],
            sample_interval_minutes=sample_interval_minutes,
        )
        result["sample_interval_minutes"] = sample_interval_minutes
        result["catalog_satellite_count"] = len(propagated_positions)
        result["start_utc"] = sample_times[0].isoformat()
        result["end_utc"] = (
            sample_times[-1] + timedelta(minutes=sample_interval_minutes)
        ).isoformat()
        results[site["name"]] = result
    return results
