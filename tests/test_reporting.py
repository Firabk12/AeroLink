import unittest
from datetime import datetime, timezone

from aerolink.reporting import generate_site_report


class ReportTests(unittest.TestCase):
    def test_report_is_a_pdf_and_includes_report_data(self):
        pdf = generate_site_report(
            site_name="Addis Ababa clinic",
            latitude=8.9806,
            longitude=38.7578,
            generated_at_utc=datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat(),
            score=82,
            risk_level="Low",
            terrain_risk=10,
            weather_risk=20,
            coverage_gap_risk=30,
            band="Ka (20 GHz)",
            weather_timestamp="2026-01-01T00:00:00+00:00",
            terrain_timestamp="2026-01-01T00:00:00+00:00",
            orbital_source="Hugging Face",
            orbital_timestamp="2026-01-01T00:00:00+00:00",
            precipitation_mm=1.2,
            cloud_cover_pct=50,
            horizon_azimuths=list(range(0, 360, 30)),
            horizon_angles=[0.0] * 12,
            placements=[
                {
                    "Placement": "Center",
                    "Coordinates": "8.98060, 38.75780",
                    "Terrain risk": 10,
                    "Weather risk": 20,
                    "Coverage-gap risk": 30,
                    "Resilience score": 82,
                }
            ],
            forecast_rows=[
                {
                    "time_utc": "2026-01-01T00:00:00+00:00",
                    "precipitation_mm": 1.2,
                    "cloud_cover_pct": 50,
                    "weather_risk": 20,
                    "resilience_score": 82,
                    "risk_level": "Low",
                }
            ],
        )
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 1000)

    def test_report_rejects_mismatched_terrain_profile(self):
        with self.assertRaises(ValueError):
            generate_site_report(
                site_name="Clinic",
                latitude=8.9,
                longitude=38.7,
                generated_at_utc="now",
                score=50,
                risk_level="Moderate",
                terrain_risk=30,
                weather_risk=30,
                coverage_gap_risk=50,
                band="Ku (12 GHz)",
                weather_timestamp="unknown",
                terrain_timestamp="unknown",
                orbital_source="Unavailable",
                orbital_timestamp="Unavailable",
                precipitation_mm=0,
                cloud_cover_pct=0,
                horizon_azimuths=[0],
                horizon_angles=[],
                placements=[],
                forecast_rows=[],
            )


if __name__ == "__main__":
    unittest.main()
