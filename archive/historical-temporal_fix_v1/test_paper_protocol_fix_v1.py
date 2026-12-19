#!/usr/bin/env python3
import importlib.util
import collections
import os
import types
import unittest
import weakref

import numpy as np
import torch

from encoder_init import rgb_hwc_to_chw_tensor
from simulation.environment import CarlaEnvironment
from simulation.sensors import carla_bgra_image_to_rgb_array
from simulation import sensors as sensor_module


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

    def test_best_checkpoint_uses_route_start_replay_records_when_present(self):
        curriculum_high = [
            {
                "route_completion": 0.8,
                "termination_reason": "offroad",
                "reward": 1000.0,
                "route_start_replay": False,
            }
            for _ in range(8)
        ]
        weak_start = curriculum_high + [
            {
                "route_completion": 0.02,
                "termination_reason": "offroad",
                "reward": 10.0,
                "route_start_replay": True,
            }
            for _ in range(2)
        ]
        strong_start = curriculum_high + [
            {
                "route_completion": 0.2,
                "termination_reason": "offroad",
                "reward": 20.0,
                "route_start_replay": True,
            }
            for _ in range(2)
        ]
        self.assertGreater(
            DRIVER.checkpoint_quality(strong_start, 10),
            DRIVER.checkpoint_quality(weak_start, 10),
        )

    def test_route_start_replay_schedule(self):
        self.assertFalse(DRIVER.should_replay_route_start(4, 5))
        self.assertTrue(DRIVER.should_replay_route_start(5, 5))
        self.assertFalse(DRIVER.should_replay_route_start(10, 0))

    def test_replay_episode_preserves_curriculum_checkpoint(self):
        env = CarlaEnvironment.__new__(CarlaEnvironment)
        env.current_waypoint_index = 299
        env.checkpoint_waypoint_index = 200
        env.checkpoint_frequency = 20
        env._curriculum_update_enabled = False
        env._update_curriculum_checkpoint()
        self.assertEqual(env.checkpoint_waypoint_index, 200)
        env._curriculum_update_enabled = True
        env._update_curriculum_checkpoint()
        self.assertEqual(env.checkpoint_waypoint_index, 280)

    def test_episode_start_camera_capture_discards_pre_teleport_frame(self):
        class FrameQueue(list):
            def clear(self):
                super(FrameQueue, self).clear()
                self.append("post-teleport")

        env = CarlaEnvironment.__new__(CarlaEnvironment)
        env.camera_obj = types.SimpleNamespace(
            front_camera=FrameQueue(["pre-teleport"])
        )
        self.assertEqual(
            env._capture_camera_frame_for_episode_start(),
            "post-teleport",
        )

    def test_wait_for_camera_frame_rejects_non_increasing_frame(self):
        env = CarlaEnvironment.__new__(CarlaEnvironment)
        env.camera_obj = types.SimpleNamespace(
            # pop() sees frame 9 first, discards it, then accepts frame 11.
            front_camera=[(11, "new"), (9, "old")]
        )
        self.assertEqual(env._wait_for_camera_frame(after_frame=10), "new")
        self.assertEqual(env.image_frame, 11)

    def test_resume_rejects_protocol_argument_changes(self):
        saved = {
            name: 1 for name in DRIVER.RESUME_INVARIANT_ARGUMENTS
        }
        current = types.SimpleNamespace(**saved)
        DRIVER.validate_resume_arguments(saved, current)
        current.progress_reward_scale = 10
        with self.assertRaisesRegex(ValueError, "progress_reward_scale"):
            DRIVER.validate_resume_arguments(saved, current)

    def test_legacy_resume_can_enable_route_start_replay_once(self):
        saved = {
            name: 1
            for name in DRIVER.RESUME_INVARIANT_ARGUMENTS
            if name != "route_start_replay_frequency"
        }
        current_values = dict(saved)
        current_values["route_start_replay_frequency"] = 5
        DRIVER.validate_resume_arguments(
            saved, types.SimpleNamespace(**current_values)
        )
        saved["route_start_replay_frequency"] = 5
        current_values["route_start_replay_frequency"] = 10
        with self.assertRaisesRegex(ValueError, "route_start_replay_frequency"):
            DRIVER.validate_resume_arguments(
                saved, types.SimpleNamespace(**current_values)
            )


    def test_camera_bgra_bytes_decode_to_rgb_hwc_without_transpose(self):
        image = types.SimpleNamespace(width=2,height=2,raw_data=bytes([3,2,1,255,6,5,4,255,9,8,7,255,12,11,10,255]))
        rgb = carla_bgra_image_to_rgb_array(image)
        np.testing.assert_array_equal(rgb,np.array([[[1,2,3],[4,5,6]],[[7,8,9],[10,11,12]]],dtype=np.uint8))

    def test_camera_callback_keeps_only_latest_frame(self):
        camera = sensor_module.CameraSensor.__new__(sensor_module.CameraSensor)
        camera.front_camera = collections.deque(maxlen=1)
        original_carla = sensor_module.carla
        sensor_module.carla = types.SimpleNamespace(
            ColorConverter=types.SimpleNamespace(CityScapesPalette=object())
        )
        try:
            for frame in (10, 11):
                image = types.SimpleNamespace(
                    frame=frame,
                    width=1,
                    height=1,
                    raw_data=bytes([3, 2, 1, 255]),
                    convert=lambda _converter: None,
                )
                sensor_module.CameraSensor._get_front_camera_data(
                    weakref.ref(camera), image
                )
        finally:
            sensor_module.carla = original_carla
        self.assertEqual(len(camera.front_camera), 1)
        frame, rgb = camera.front_camera.pop()
        self.assertEqual(frame, 11)
        np.testing.assert_array_equal(rgb, np.array([[[1, 2, 3]]], dtype=np.uint8))

    def test_encoder_input_is_normalized_rgb_chw(self):
        image=np.array([[[0,64,255],[128,32,16]]],dtype=np.uint8)
        tensor=rgb_hwc_to_chw_tensor(image,torch.device("cpu"))
        self.assertEqual(tuple(tensor.shape),(1,3,1,2))
        np.testing.assert_allclose(tensor.numpy(),np.array([[[[0.0,128.0]],[[64.0,32.0]],[[255.0,16.0]]]])/255.0)

    def test_resume_rejects_legacy_camera_contract(self):
        checkpoint={"format":DRIVER.CHECKPOINT_FORMAT,"observation_semantics":DRIVER.OBSERVATION_SEMANTICS,"camera_preprocessing":"legacy-width-height-bgr-v0","temporal_semantics":DRIVER.TEMPORAL_SEMANTICS}
        with self.assertRaisesRegex(ValueError,"camera preprocessing"):
            DRIVER.validate_checkpoint_contract(checkpoint)

    def test_resume_rejects_missing_temporal_contract(self):
        checkpoint={"format":DRIVER.CHECKPOINT_FORMAT,"observation_semantics":DRIVER.OBSERVATION_SEMANTICS,"camera_preprocessing":DRIVER.CAMERA_PREPROCESSING}
        with self.assertRaisesRegex(ValueError,"temporal semantics"):
            DRIVER.validate_checkpoint_contract(checkpoint)


if __name__ == "__main__":
    unittest.main()
