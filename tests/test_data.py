import unittest
from unittest.mock import Mock, patch

from aerolink.data import Site, fetch_terrain_profiles, offset_site, terrain_candidates


class TerrainDataTests(unittest.TestCase):
    def test_cardinal_offsets_move_in_expected_directions(self):
        site = Site("Clinic", 10.0, 20.0)
        north = offset_site(site, north_m=100)
        east = offset_site(site, east_m=100)
        self.assertGreater(north.latitude, site.latitude)
        self.assertEqual(north.longitude, site.longitude)
        self.assertGreater(east.longitude, site.longitude)
        self.assertEqual(east.latitude, site.latitude)

    @patch("aerolink.data.requests.get")
    def test_profiles_are_grouped_for_center_and_each_candidate(self, get):
        def response_for_request(*args, **kwargs):
            response = Mock()
            point_count = len(kwargs["params"]["latitude"].split(","))
            response.json.return_value = {"elevation": [100.0] * point_count}
            return response

        get.side_effect = response_for_request
        sites = terrain_candidates(Site("Clinic", 10.0, 20.0))
        profiles = fetch_terrain_profiles(sites)

        self.assertEqual(set(profiles), {"Center", "North 100 m", "East 100 m", "South 100 m", "West 100 m"})
        self.assertEqual(len(get.call_args_list), 3)
        for profile in profiles.values():
            self.assertEqual(profile["azimuths"], list(range(0, 360, 30)))
            self.assertEqual(profile["horizon_angles_deg"], [0.0] * 12)


if __name__ == "__main__":
    unittest.main()
