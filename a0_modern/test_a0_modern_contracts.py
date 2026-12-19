#!/usr/bin/env python3
"""Contract unit tests for A0-modern."""

import json
import os
import unittest
import numpy as np
import torch

class DummyCarlaImage:
    def __init__(self, width=160, height=80):
        self.width = width
        self.height = height
        # BGRA test pattern: B=10, G=20, R=30, A=255
        self.raw_data = bytes([10, 20, 30, 255] * (width * height))

class TestA0ModernContracts(unittest.TestCase):

    def test_bgra_to_rgb_conversion(self):
        from simulation.sensors import carla_bgra_image_to_rgb_array
        dummy = DummyCarlaImage(160, 80)
        rgb = carla_bgra_image_to_rgb_array(dummy)
        self.assertEqual(rgb.shape, (80, 160, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        # R=30, G=20, B=10
        self.assertTrue(np.all(rgb[:, :, 0] == 30))
        self.assertTrue(np.all(rgb[:, :, 1] == 20))
        self.assertTrue(np.all(rgb[:, :, 2] == 10))

    def test_rgb_hwc_to_chw_tensor(self):
        from encoder_init import rgb_hwc_to_chw_tensor
        rgb = np.full((80, 160, 3), 255, dtype=np.uint8)
        tensor = rgb_hwc_to_chw_tensor(rgb, torch.device("cpu"))
        self.assertEqual(tensor.shape, (1, 3, 80, 160))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertAlmostEqual(tensor.max().item(), 1.0, places=5)
        self.assertAlmostEqual(tensor.min().item(), 1.0, places=5)

    def test_route_cycles_integrity(self):
        route_path = os.path.join(
            os.path.dirname(__file__), "reproduction", "routes", "route-cycles.json"
        )
        self.assertTrue(os.path.exists(route_path), "route-cycles.json must exist")
        with open(route_path, "r") as handle:
            data = json.load(handle)
        self.assertIn("Town07", data["towns"])
        town07 = data["towns"]["Town07"]["cycle"]
        self.assertEqual(town07["full_waypoints"], 1150)
        self.assertEqual(len(town07["waypoints"]), 1150)

    def test_ppo_network_contract(self):
        from networks.on_policy.ppo.ppo import ActorCritic
        ac = ActorCritic(obs_dim=100, action_dim=2, action_std_init=0.2)
        obs = torch.randn(1, 100)
        action, logprob = ac.get_action_and_log_prob(obs)
        self.assertEqual(action.shape, (1, 2))
        self.assertEqual(logprob.shape, (1,))
        value = ac.get_value(obs)
        self.assertEqual(value.shape, (1, 1))

if __name__ == "__main__":
    unittest.main()
