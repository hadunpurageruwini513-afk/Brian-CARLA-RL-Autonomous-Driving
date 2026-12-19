import os
import sys
import unittest
from unittest import mock

import numpy as np
import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class FakeImage(object):
    def __init__(self, width, height, raw_data):
        self.width = width
        self.height = height
        self.raw_data = raw_data


class PaperStrictTests(unittest.TestCase):
    def test_camera_bgra_to_rgb_preserves_coordinates(self):
        fake_carla = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"carla": fake_carla}):
            from simulation.sensors import carla_bgra_image_to_rgb_array

        pixels = np.array(
            [
                [[1, 2, 3, 255], [4, 5, 6, 255]],
                [[7, 8, 9, 255], [10, 11, 12, 255]],
            ],
            dtype=np.uint8,
        )
        result = carla_bgra_image_to_rgb_array(
            FakeImage(2, 2, pixels.tobytes())
        )
        expected = np.array(
            [
                [[3, 2, 1], [6, 5, 4]],
                [[9, 8, 7], [12, 11, 10]],
            ],
            dtype=np.uint8,
        )
        np.testing.assert_array_equal(result, expected)

    def test_encoder_input_is_rgb_chw_and_normalized(self):
        from encoder_init import rgb_hwc_to_chw_tensor

        image = np.zeros((80, 160, 3), dtype=np.uint8)
        image[4, 7] = [255, 128, 0]
        tensor = rgb_hwc_to_chw_tensor(image, torch.device("cpu"))
        self.assertEqual(tuple(tensor.shape), (1, 3, 80, 160))
        self.assertAlmostEqual(float(tensor[0, 0, 4, 7]), 1.0)
        self.assertAlmostEqual(float(tensor[0, 1, 4, 7]), 128.0 / 255.0)
        self.assertAlmostEqual(float(tensor[0, 2, 4, 7]), 0.0)

    def test_action_noise_argument_is_standard_deviation(self):
        from networks.on_policy.ppo.ppo import ActorCritic

        policy = ActorCritic(100, 2, 0.2)
        torch.testing.assert_close(policy.cov_var, torch.tensor([0.04, 0.04]))
        policy.set_action_std(0.1)
        torch.testing.assert_close(policy.cov_var, torch.tensor([0.01, 0.01]))
        torch.testing.assert_close(
            policy.cov_mat.squeeze(0), torch.diag(torch.tensor([0.01, 0.01]))
        )

    def test_signed_distance_matches_paper_state_definition(self):
        fake_carla = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"carla": fake_carla}):
            from simulation.environment import CarlaEnvironment

        env = object.__new__(CarlaEnvironment)
        left = env.signed_distance_to_line(
            np.array([0.0, 0.0, 0.0]),
            np.array([10.0, 0.0, 0.0]),
            np.array([2.0, 3.0, 0.0]),
        )
        right = env.signed_distance_to_line(
            np.array([0.0, 0.0, 0.0]),
            np.array([10.0, 0.0, 0.0]),
            np.array([2.0, -3.0, 0.0]),
        )
        self.assertAlmostEqual(left, 3.0)
        self.assertAlmostEqual(right, -3.0)


if __name__ == "__main__":
    unittest.main()
