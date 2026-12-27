"""Starlink TLE retrieval and terrain-masked satellite visibility."""

from __future__ import annotations

import json
import os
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
from pyarrow import ArrowException
from skyfield.api import EarthSatellite, load, wgs84

from aerolink.data import DataUnavailableError
from aerolink.model import MIN_OPERATING_ELEVATION_DEG


STARLINK_TLE_URL = "https://celestrak.org/NORAD/elements/gp.php"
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
        text = payload["text"]
        fetched_at = datetime.fromisoformat(payload["fetched_at_utc"])
        source = payload["source"]
        if not isinstance(text, str) or not isinstance(source, str):
            raise ValueError("Invalid cache field types.")
        parse_tle_catalog(text)
        if fetched_at.tzinfo is None:
            raise ValueError("Cached timestamp has no timezone.")
        return {
            "text": text,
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
        attempted_at = datetime.fromisoformat(payload["last_attempt_utc"])
        if attempted_at.tzinfo is None or not isinstance(payload.get("error", ""), str):
            return None
        return {
            "last_attempt_utc": attempted_at.astimezone(timezone.utc).isoformat(),
            "error": payload.get("error", ""),
        }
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


def _write_tle_cache(path: Path, catalog: dict[str, str]) -> None:
    _atomic_write_json(path, catalog)


def _download_tle(url: str, *, celestrak: bool) -> str:
    try:
        response = requests.get(
            url,
            params={"GROUP": "starlink", "FORMAT": "tle"} if celestrak else None,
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


def fetch_starlink_tle(
    *,
    cache_path: str | Path | None = None,
    now: datetime | None = None,
    refresh_interval: timedelta = TLE_REFRESH_INTERVAL,
    max_cached_age: timedelta = MAX_CACHED_TLE_AGE,
) -> dict[str, str]:
    """Reuse a validated local catalog and refresh CelesTrak at most every two hours.

    The Hugging Face Parquet mirror is primary; CelesTrak is the fallback source.
    A recent valid cache is returned when both sources fail.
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
        last_attempt = (
            datetime.fromisoformat(refresh_state["last_attempt_utc"])
            if refresh_state
            else datetime.fromisoformat(cached["fetched_at_utc"])
            if cached
            else None
        )
        if last_attempt and current_time - last_attempt < refresh_interval:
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

        refresh_errors: list[str] = []
        downloaded: dict[str, str] | None = None
        mirror_url = os.environ.get(TLE_MIRROR_URL_ENV, STARLINK_PARQUET_URL).strip()
        parsed_url = urlparse(mirror_url)
        if parsed_url.scheme != "https" or not parsed_url.netloc:
            refresh_errors.append("Configured TLE mirror must be a direct HTTPS URL.")
        else:
            try:
                text = _download_tle(mirror_url, celestrak=False)
                downloaded = {
                    "text": text,
                    "fetched_at_utc": current_time.replace(microsecond=0).isoformat(),
                    "source": mirror_url,
                }
            except DataUnavailableError as exc:
                refresh_errors.append(str(exc))

        if downloaded is None:
            try:
                text = _download_tle(STARLINK_TLE_URL, celestrak=True)
                downloaded = {
                    "text": text,
                    "fetched_at_utc": current_time.replace(microsecond=0).isoformat(),
                    "source": "CelesTrak",
                }
            except DataUnavailableError as exc:
                refresh_errors.append(str(exc))

        refresh_error = "; ".join(refresh_errors)

        if (
            downloaded is None
            and cached
            and cache_age is not None
            and cache_age <= max_cached_age
        ):
            _atomic_write_json(
                path.with_name(f"{path.name}.state"),
                {
                    "last_attempt_utc": current_time.replace(microsecond=0).isoformat(),
                    "error": refresh_error,
                },
            )
            return {
                **cached,
                "cache_status": "stale",
                "refresh_error": refresh_error,
            }

        if downloaded is not None:
            _write_tle_cache(path, downloaded)
            _atomic_write_json(
                path.with_name(f"{path.name}.state"),
                {
                    "last_attempt_utc": current_time.replace(microsecond=0).isoformat(),
                    "error": "",
                },
            )
            return {**downloaded, "cache_status": "updated", "refresh_error": ""}

        _atomic_write_json(
            path.with_name(f"{path.name}.state"),
            {
                "last_attempt_utc": current_time.replace(microsecond=0).isoformat(),
                "error": refresh_error,
            },
        )

        if cached:
            refresh_error = (
                f"{refresh_error}; cached TLE is {cache_age} old, exceeding "
                f"the {max_cached_age} maximum"
            )
        raise DataUnavailableError(refresh_error or "No usable Starlink TLE catalog is available.")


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
