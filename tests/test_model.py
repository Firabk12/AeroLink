import unittest

from aerolink.model import (
    classify_resilience,
    horizon_angle_deg,
    rain_attenuation_db,
    rain_weather_risk,
    resilience_score,
    terrain_risk_score,
)


class RiskModelTests(unittest.TestCase):
    def test_classification_boundaries(self):
        self.assertEqual(classify_resilience(75), "Low")
        self.assertEqual(classify_resilience(74.9), "Moderate")
        self.assertEqual(classify_resilience(50), "Moderate")
        self.assertEqual(classify_resilience(49.9), "High")
        self.assertEqual(classify_resilience(25), "High")
        self.assertEqual(classify_resilience(24.9), "Severe")

    def test_resilience_uses_weighted_risk_components(self):
        self.assertEqual(resilience_score(100, 0, 50), 40.0)

    def test_invalid_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            classify_resilience(101)
        with self.assertRaises(ValueError):
            resilience_score(-1, 20, 30)

    def test_weather_risk_is_bounded_and_increases_with_rain(self):
        self.assertEqual(rain_weather_risk(0, 0), 0.0)
        self.assertGreater(rain_weather_risk(10, 0), rain_weather_risk(1, 0))
        self.assertLessEqual(rain_weather_risk(10_000, 100), 100)

    def test_rain_attenuation_increases_with_frequency_and_slant_path(self):
        ku = rain_attenuation_db(10, band="Ku (12 GHz)")
        ka = rain_attenuation_db(10, band="Ka (20 GHz)")
        high_elevation = rain_attenuation_db(10, band="Ka (20 GHz)", elevation_deg=60)
        self.assertGreater(ka, ku)
        self.assertGreater(ka, high_elevation)

    def test_weather_risk_validates_precipitation_and_radio_band(self):
        with self.assertRaises(ValueError):
            rain_weather_risk(-1, 20)
        with self.assertRaises(ValueError):
            rain_weather_risk(1, 20, band="X")

    def test_horizon_angle_and_terrain_threshold(self):
        self.assertAlmostEqual(horizon_angle_deg(100, 200, 100), 45)
        self.assertEqual(terrain_risk_score([20, 25]), 0)
        self.assertEqual(terrain_risk_score([30]), 10)


if __name__ == "__main__":
    unittest.main()
