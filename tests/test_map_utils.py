import unittest

from aerolink.map_utils import clicked_coordinates


class MapSelectionTests(unittest.TestCase):
    def test_valid_click_returns_rounded_coordinates(self):
        self.assertEqual(
            clicked_coordinates({"lat": "27.717234", "lng": 85.324056}),
            (27.7172, 85.3241),
        )

    def test_invalid_or_out_of_range_click_is_ignored(self):
        self.assertIsNone(clicked_coordinates(None))
        self.assertIsNone(clicked_coordinates({"lat": "north", "lng": 20}))
        self.assertIsNone(clicked_coordinates({"lat": 91, "lng": 20}))
        self.assertIsNone(clicked_coordinates({"lat": 10, "lng": float("inf")}))


if __name__ == "__main__":
    unittest.main()
