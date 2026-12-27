import unittest
import tempfile
from io import BytesIO
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import requests

from aerolink.data import DataUnavailableError
from aerolink.orbital import (
    STARLINK_OMM_URL,
    STARLINK_PARQUET_URL,
    fetch_starlink_tle,
    horizon_at_azimuth,
    parse_tle_catalog,
    summarize_visible_tracks,
    predict_starlink_visibility,
    predict_starlink_visibility_for_sites,
)

SAMPLE_TLE = (
    "STARLINK-1000\n"
    "1 44713U 19074A   20344.54886574  .00000829  00000-0  66257-4 0  9990\n"
    "2 44713  53.0542  72.4613 0001417  87.6640 272.4491 15.06391745  1234\n"
)
SAMPLE_OMM = {
    "OBJECT_NAME": "STARLINK-1000",
    "OBJECT_ID": "2019-074A",
    "CENTER_NAME": "EARTH",
    "REF_FRAME": "TEME",
    "TIME_SYSTEM": "UTC",
    "MEAN_ELEMENT_THEORY": "SGP4",
    "EPOCH": "2020-12-09T13:10:22.000000",
    "MEAN_MOTION": 15.06391745,
    "ECCENTRICITY": 0.0001417,
    "INCLINATION": 53.0542,
    "RA_OF_ASC_NODE": 72.4613,
    "ARG_OF_PERICENTER": 87.6640,
    "MEAN_ANOMALY": 272.4491,
    "EPHEMERIS_TYPE": 0,
    "CLASSIFICATION_TYPE": "U",
    "NORAD_CAT_ID": 44713,
    "ELEMENT_SET_NO": 999,
    "REV_AT_EPOCH": 1234,
    "BSTAR": 0.000066257,
    "MEAN_MOTION_DOT": 0.00000829,
    "MEAN_MOTION_DDOT": 0.0,
}


class OrbitalTests(unittest.TestCase):
    def test_parse_named_three_line_catalog(self):
        tle = (
            "STARLINK-1000\n"
            "1 44713U 19074A   20344.54886574  .00000829  00000-0  66257-4 0  9990\n"
            "2 44713  53.0542  72.4613 0001417  87.6640 272.4491 15.06391745  1234\n"
        )
        records = parse_tle_catalog(tle)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].name, "STARLINK-1000")
        self.assertTrue(records[0].line1.startswith("1 "))

    def test_reject_malformed_tle_catalog(self):
        with self.assertRaises(DataUnavailableError):
            parse_tle_catalog("STARLINK-1000\n1 incomplete")

    def test_interpolate_terrain_horizon_across_north(self):
        horizon = horizon_at_azimuth(345, [0, 90, 180, 270], [10, 20, 30, 40])
        self.assertAlmostEqual(horizon, 15)
        self.assertAlmostEqual(
            horizon_at_azimuth(0, [0, 90, 180, 270], [10, 20, 30, 40]),
            10,
        )

    def test_undefined_zenith_azimuth_uses_conservative_horizon(self):
        self.assertEqual(
            horizon_at_azimuth(float("nan"), [0, 90, 180, 270], [10, 20, 30, 40]),
            40,
        )

    def test_terrain_masks_pass_and_reports_hourly_gap(self):
        times = [
            datetime(2026, 1, 1, 0, minute=minute, tzinfo=timezone.utc)
            for minute in (0, 5, 10)
        ]
        result = summarize_visible_tracks(
            times,
            [
                {
                    "name": "SAT-1",
                    "elevations_deg": [24, 35, 28],
                    "azimuths_deg": [0, 0, 0],
                }
            ],
            [0, 90, 180, 270],
            [30, 0, 0, 0],
            sample_interval_minutes=5,
        )
        self.assertEqual(result["hourly"][0]["coverage_gap_risk"], 66.7)
        self.assertEqual(len(result["passes"]), 1)
        self.assertEqual(result["passes"][0]["start_utc"], times[1].isoformat())
        self.assertEqual(result["passes"][0]["max_elevation_deg"], 35)
        self.assertEqual(len(result["tracks"]), 1)
        self.assertEqual(
            result["tracks"][0]["visible_elevations_deg"], [None, 35, None]
        )
        self.assertEqual(
            result["tracks"][0]["obstructed_elevations_deg"], [None, None, 28]
        )
        self.assertEqual(result["tracks"][0]["azimuths_deg"], [0, 0, 0])

    def test_satellite_path_samples_are_limited_to_top_twelve_tracks(self):
        times = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
        tracks = [
            {
                "name": f"SAT-{index}",
                "elevations_deg": [25 + index],
                "azimuths_deg": [180],
            }
            for index in range(15)
        ]

        result = summarize_visible_tracks(
            times,
            tracks,
            [0, 90, 180, 270],
            [0, 0, 0, 0],
        )

        self.assertEqual(len(result["tracks"]), 12)
        self.assertEqual(result["tracks"][0]["satellite"], "SAT-14")
        self.assertEqual(result["tracks"][-1]["satellite"], "SAT-3")

    def test_zenith_sample_does_not_crash_terrain_masking(self):
        times = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
        result = summarize_visible_tracks(
            times,
            [{"name": "SAT-1", "elevations_deg": [90], "azimuths_deg": [float("nan")]}],
            [0, 90, 180, 270],
            [10, 20, 30, 40],
        )
        self.assertEqual(result["hourly"][0]["coverage_gap_risk"], 0.0)
        self.assertEqual(len(result["passes"]), 1)

    def test_skyfield_propagates_a_tle_catalog(self):
        result = predict_starlink_visibility(
            27.7,
            85.3,
            1000,
            list(range(0, 360, 30)),
            [0.0] * 12,
            tle_text=SAMPLE_TLE,
            start_time=datetime(2020, 12, 9, 13, 0, tzinfo=timezone.utc),
            duration_hours=1,
        )
        self.assertEqual(result["catalog_satellite_count"], 1)
        self.assertEqual(result["sample_interval_minutes"], 5)
        self.assertEqual(len(result["hourly"]), 1)

    def test_skyfield_propagates_an_omm_catalog(self):
        result = predict_starlink_visibility(
            27.7,
            85.3,
            1000,
            list(range(0, 360, 30)),
            [0.0] * 12,
            omm_records=[SAMPLE_OMM],
            start_time=datetime(2020, 12, 9, 13, 0, tzinfo=timezone.utc),
            duration_hours=1,
        )
        self.assertEqual(result["catalog_satellite_count"], 1)
        self.assertEqual(len(result["hourly"]), 1)

    def test_multi_site_prediction_uses_each_site_terrain_horizon(self):
        start = datetime(2020, 12, 9, 13, tzinfo=timezone.utc)
        common_site = {
            "latitude": 27.7,
            "longitude": 85.3,
            "elevation_m": 1000,
            "horizon_azimuths_deg": list(range(0, 360, 30)),
        }
        results = predict_starlink_visibility_for_sites(
            [
                {
                    **common_site,
                    "name": "Open",
                    "horizon_angles_deg": [0.0] * 12,
                },
                {
                    **common_site,
                    "name": "Blocked",
                    "horizon_angles_deg": [89.0] * 12,
                },
            ],
            omm_records=[SAMPLE_OMM],
            start_time=start,
            duration_hours=24,
        )

        self.assertEqual(set(results), {"Open", "Blocked"})
        self.assertGreater(len(results["Open"]["passes"]), 0)
        self.assertEqual(results["Blocked"]["passes"], [])
        self.assertEqual(results["Open"]["catalog_satellite_count"], 1)
        self.assertEqual(results["Blocked"]["catalog_satellite_count"], 1)

    @patch("aerolink.orbital.requests.get")
    @patch.dict("os.environ", {"AEROLINK_TLE_MIRROR_URL": "https://example.org/starlink.tle"})
    def test_catalog_is_cached_and_not_refetched_within_two_hours(self, get):
        response = Mock()
        response.text = SAMPLE_TLE
        response.raise_for_status.return_value = None
        get.return_value = response
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "starlink-tle.json"
            first = fetch_starlink_tle(cache_path=cache_path, now=now)
            second = fetch_starlink_tle(
                cache_path=cache_path, now=now + timedelta(minutes=45)
            )

        self.assertEqual(first["cache_status"], "updated")
        self.assertEqual(second["cache_status"], "cached")
        self.assertEqual(first["text"], second["text"])
        get.assert_called_once()
        self.assertEqual(
            get.call_args.kwargs["headers"]["User-Agent"],
            "AeroLink/0.1 (LEO connectivity planning simulator)",
        )

    @patch("aerolink.orbital.requests.get")
    @patch.dict("os.environ", {"AEROLINK_TLE_MIRROR_URL": "https://example.org/starlink.tle"})
    def test_403_uses_cached_catalog_and_throttles_followup_refresh(self, get):
        response = Mock()
        response.text = SAMPLE_TLE
        response.raise_for_status.return_value = None
        get.return_value = response
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "starlink-tle.json"
            original = fetch_starlink_tle(cache_path=cache_path, now=now)
            response.raise_for_status.side_effect = requests.HTTPError("403 Forbidden")
            stale = fetch_starlink_tle(
                cache_path=cache_path, now=now + timedelta(hours=3)
            )
            still_stale = fetch_starlink_tle(
                cache_path=cache_path, now=now + timedelta(hours=3, minutes=15)
            )

        self.assertEqual(stale["cache_status"], "stale")
        self.assertIn("403 Forbidden", stale["refresh_error"])
        self.assertEqual(stale["text"], original["text"])
        self.assertEqual(still_stale["cache_status"], "stale")
        self.assertEqual(get.call_count, 3)

    @patch("aerolink.orbital.requests.get")
    @patch.dict("os.environ", {"AEROLINK_TLE_MIRROR_URL": "https://example.org/starlink.tle"})
    def test_blocked_first_request_is_throttled_even_without_a_catalog(self, get):
        response = Mock()
        response.raise_for_status.side_effect = requests.HTTPError("403 Forbidden")
        get.return_value = response
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "starlink-tle.json"
            with self.assertRaises(DataUnavailableError):
                fetch_starlink_tle(cache_path=cache_path, now=now)
            with self.assertRaisesRegex(DataUnavailableError, "throttled"):
                fetch_starlink_tle(
                    cache_path=cache_path, now=now + timedelta(minutes=10)
                )

        self.assertEqual(get.call_count, 2)

    @patch("aerolink.orbital.requests.get")
    @patch.dict("os.environ", {"AEROLINK_TLE_MIRROR_URL": "https://example.org/starlink.tle"})
    def test_legacy_celestrak_failure_state_does_not_block_mirror_refresh(self, get):
        response = Mock()
        response.text = SAMPLE_TLE
        response.raise_for_status.return_value = None
        get.return_value = response
        now = datetime(2026, 1, 1, 0, 30, tzinfo=timezone.utc)

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "starlink-tle.json"
            state_path = cache_path.with_name(f"{cache_path.name}.state")
            state_path.write_text(
                '{"last_attempt_utc":"2026-01-01T00:00:00+00:00",'
                '"error":"CelesTrak returned 403"}',
                encoding="utf-8",
            )

            catalog = fetch_starlink_tle(cache_path=cache_path, now=now)

        self.assertEqual(catalog["cache_status"], "updated")
        self.assertEqual(catalog["text"], SAMPLE_TLE.strip())
        get.assert_called_once()

    @patch("aerolink.orbital.requests.get")
    @patch.dict("os.environ", {"AEROLINK_TLE_MIRROR_URL": "https://example.org/starlink.tle"})
    def test_celestrak_fallback_is_used_after_mirror_fails(self, get):
        blocked = Mock()
        blocked.raise_for_status.side_effect = requests.HTTPError("403 Forbidden")
        omm_response = Mock()
        omm_response.raise_for_status.return_value = None
        omm_response.json.return_value = [SAMPLE_OMM]
        get.side_effect = [blocked, omm_response]

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "starlink-tle.json"
            catalog = fetch_starlink_tle(
                cache_path=cache_path,
                now=datetime(2026, 1, 1, tzinfo=timezone.utc),
            )
            cached = fetch_starlink_tle(
                cache_path=cache_path,
                now=datetime(2026, 1, 1, 0, 30, tzinfo=timezone.utc),
            )

        self.assertEqual(catalog["cache_status"], "updated")
        self.assertEqual(catalog["source"], "CelesTrak OMM JSON")
        self.assertEqual(catalog["format"], "omm")
        self.assertEqual(catalog["omm_records"], [SAMPLE_OMM])
        self.assertEqual(get.call_count, 2)
        self.assertEqual(
            get.call_args_list[1].kwargs["params"],
            {"GROUP": "starlink", "FORMAT": "json"},
        )
        self.assertEqual(get.call_args_list[1].args[0], STARLINK_OMM_URL)
        self.assertEqual(cached["cache_status"], "cached")
        self.assertEqual(cached["omm_records"], [SAMPLE_OMM])
        self.assertEqual(get.call_count, 2)

    @patch("aerolink.orbital.requests.get")
    def test_huggingface_parquet_is_converted_to_tle_records(self, get):
        parquet = BytesIO()
        pd.DataFrame(
            [
                {
                    "name": "STARLINK-1000",
                    "line1": parse_tle_catalog(SAMPLE_TLE)[0].line1,
                    "line2": parse_tle_catalog(SAMPLE_TLE)[0].line2,
                }
            ]
        ).to_parquet(parquet, index=False)
        response = Mock()
        response.content = parquet.getvalue()
        response.raise_for_status.return_value = None
        get.return_value = response

        from aerolink.orbital import _download_tle

        tle_text = _download_tle(STARLINK_PARQUET_URL)
        records = parse_tle_catalog(tle_text)
        self.assertEqual(records[0].name, "STARLINK-1000")
        self.assertEqual(records[0].line1, parse_tle_catalog(SAMPLE_TLE)[0].line1)
        self.assertEqual(get.call_args.args[0], STARLINK_PARQUET_URL)
        self.assertNotIn("params", get.call_args.kwargs)

    @patch("aerolink.orbital.requests.get")
    def test_invalid_parquet_response_falls_back_to_celestrak(self, get):
        invalid_parquet = Mock()
        invalid_parquet.content = b"not a parquet file"
        invalid_parquet.raise_for_status.return_value = None
        celestrak = Mock()
        celestrak.raise_for_status.return_value = None
        celestrak.json.return_value = [SAMPLE_OMM]
        get.side_effect = [invalid_parquet, celestrak]

        with tempfile.TemporaryDirectory() as directory:
            catalog = fetch_starlink_tle(
                cache_path=Path(directory) / "starlink-tle.json",
                now=datetime(2026, 1, 1, tzinfo=timezone.utc),
            )

        self.assertEqual(catalog["source"], "CelesTrak OMM JSON")
        self.assertEqual(get.call_count, 2)

    @patch("aerolink.orbital.requests.get")
    def test_omm_http_error_is_reported_without_retry(self, get):
        response = Mock()
        response.raise_for_status.side_effect = requests.HTTPError("403 Forbidden")
        get.return_value = response
        with self.assertRaisesRegex(DataUnavailableError, "CelesTrak.*403 Forbidden"):
            from aerolink.orbital import _download_celestrak_omm

            _download_celestrak_omm()
        get.assert_called_once()


if __name__ == "__main__":
    unittest.main()
