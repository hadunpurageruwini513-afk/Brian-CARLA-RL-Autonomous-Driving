#!/usr/bin/env python3
import importlib.util
import os
import types
import unittest

import numpy as np

from simulation.environment import CarlaEnvironment


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DRIVER_PATH = os.path.join(
    PROJECT_ROOT,
    "reproduction",
    "tools",
    "training",
    "paper_protocol_driver.py",
)
SPEC = importlib.util.spec_from_file_location("paper_protocol_driver", DRIVER_PATH)
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


class PaperProtocolFixTests(unittest.TestCase):
    def test_navigation_observation_has_stable_signed_semantics(self):
        env = CarlaEnvironment.__new__(CarlaEnvironment)
        env.throttle = 0.25
        env.velocity = 18.0
        env.previous_steer = -0.4
        env.distance_from_center = 1.5
        env.max_distance_from_center = 3.0
        env.angle = -np.deg2rad(10)
        observation = env._navigation_observation()
        np.testing.assert_allclose(
            observation,
            np.array([0.25, 18.0, -0.4, 0.5, -0.5], dtype=np.float32),
        )
        self.assertEqual(observation.dtype, np.float32)

    def test_best_checkpoint_prioritizes_success_then_completion(self):
        low_completion_high_reward = [
            {
                "route_completion": 0.02,
                "termination_reason": "offroad",
                "reward": 10000.0,
            }
            for _ in range(10)
        ]
        high_completion_low_reward = [
            {
                "route_completion": 0.2,
                "termination_reason": "offroad",
                "reward": -100.0,
            }
            for _ in range(10)
        ]
        self.assertGreater(
            DRIVER.checkpoint_quality(high_completion_low_reward, 10),
            DRIVER.checkpoint_quality(low_completion_high_reward, 10),
        )
        one_success = list(high_completion_low_reward)
        one_success[-1] = {
            "route_completion": 1.0,
            "termination_reason": "route_complete",
            "reward": -1000.0,
        }
        self.assertGreater(
            DRIVER.checkpoint_quality(one_success, 10),
            DRIVER.checkpoint_quality(high_completion_low_reward, 10),
        )

    def test_resume_rejects_protocol_argument_changes(self):
        saved = {
            name: 1 for name in DRIVER.RESUME_INVARIANT_ARGUMENTS
        }
        current = types.SimpleNamespace(**saved)
        DRIVER.validate_resume_arguments(saved, current)
        current.progress_reward_scale = 10
        with self.assertRaisesRegex(ValueError, "progress_reward_scale"):
            DRIVER.validate_resume_arguments(saved, current)


if __name__ == "__main__":
    unittest.main()
