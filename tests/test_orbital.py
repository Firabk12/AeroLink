import unittest
from datetime import datetime, timezone

from aerolink.data import DataUnavailableError
from aerolink.orbital import (
    horizon_at_azimuth,
    parse_tle_catalog,
    summarize_visible_tracks,
    predict_starlink_visibility,
)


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
        tle = (
            "STARLINK-1000\n"
            "1 44713U 19074A   20344.54886574  .00000829  00000-0  66257-4 0  9990\n"
            "2 44713  53.0542  72.4613 0001417  87.6640 272.4491 15.06391745  1234\n"
        )
        result = predict_starlink_visibility(
            27.7,
            85.3,
            1000,
            list(range(0, 360, 30)),
            [0.0] * 12,
            tle_text=tle,
            start_time=datetime(2020, 12, 9, 13, 0, tzinfo=timezone.utc),
            duration_hours=1,
        )
        self.assertEqual(result["catalog_satellite_count"], 1)
        self.assertEqual(result["sample_interval_minutes"], 5)
        self.assertEqual(len(result["hourly"]), 1)


if __name__ == "__main__":
    unittest.main()
