#!/usr/bin/env python3

import importlib.util
import os
import unittest

import torch


HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_PATH = os.path.abspath(os.path.join(
    HERE, "..", "tools", "diagnostics", "paper_fix_town07_diagnostic.py"
))
SPEC = importlib.util.spec_from_file_location("paper_diagnostic", MODULE_PATH)
DIAGNOSTIC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DIAGNOSTIC)


def trace_record(step, live=True):
    post = None
    if live:
        post = {
            "velocity_kph": 12.0,
            "control": {"steer": 0.2, "throttle": 0.6, "brake": 0.0},
        }
    return {
        "step": step,
        "world_frame_before": 100 + step,
        "world_frame_after": 102 + step,
        "input_camera_frame": 200 + step,
        "returned_camera_frame": 202 + step,
        "camera_queue_depth_before_action": 0,
        "camera_queue_depth_after_return": 0,
        "pre_action_vehicle": {
            "velocity_kph": 10.0,
            "control": {"steer": 0.1, "throttle": 0.5, "brake": 0.0},
        },
        "post_return_vehicle": post,
        "returned_navigation": {
            "velocity_kph": 10.0,
            "previous_steer": 0.4,
        },
        "raw_action": {"steer": 0.4, "throttle": 0.7},
        "expected_applied_control": {"steer": 0.2, "throttle": 0.6},
        "vae": {"sigma": {"mean": 0.3, "max": 0.8}},
        "vae_repeat": {
            "sample_deviation_rms": 0.25,
            "max_sample_deviation": 1.2,
        } if step == 1 else None,
        "reward": 11.0 if live else -10.0,
        "reward_components": {"progress_reward": 10.0 if live else 0.0},
    }


class DiagnosticTests(unittest.TestCase):
    def test_checkpoint_contract(self):
        value = {
            "format": DIAGNOSTIC.EXPECTED_FORMAT,
            "observation_semantics": DIAGNOSTIC.EXPECTED_OBSERVATION_SEMANTICS,
            "camera_preprocessing": DIAGNOSTIC.EXPECTED_CAMERA_PREPROCESSING,
            "environment": {"town": "Town07"},
            "policy_state_dict": {},
            "old_policy_state_dict": {},
            "arguments": {},
        }
        DIAGNOSTIC.validate_checkpoint(value)
        value["format"] = "legacy"
        with self.assertRaises(ValueError):
            DIAGNOSTIC.validate_checkpoint(value)

    def test_aggregate_detects_pre_action_navigation_and_control_gap(self):
        result = {"episodes": [{"trace": [trace_record(1), trace_record(2, live=False)]}]}
        summary = DIAGNOSTIC.aggregate(result)
        self.assertEqual(summary["steps"], 2)
        self.assertEqual(summary["live_post_return_steps"], 1)
        self.assertEqual(summary["returned_nav_velocity_matches_pre_action_fraction_1e_4"], 1.0)
        self.assertAlmostEqual(summary["returned_nav_velocity_mean_abs_error_vs_post_return"], 2.0)
        self.assertAlmostEqual(summary["mean_abs_raw_minus_applied_steer"], 0.2)
        self.assertAlmostEqual(summary["expected_vs_actual_control_mean_abs_error"]["steer"], 0.0)
        self.assertAlmostEqual(summary["reward"]["progress_reward_sum"], 10.0)
        self.assertEqual(summary["camera_frame_delta"]["min"], 2)
        self.assertEqual(summary["camera_frame_delta"]["negative_fraction"], 0.0)

    def test_encoder_probe_uses_normal_forward_outputs(self):
        class Heads(torch.nn.Module):
            def __init__(self):
                super(Heads, self).__init__()
                self.mu = torch.nn.Linear(2, 2, bias=False)
                self.sigma = torch.nn.Linear(2, 2, bias=False)

        class Holder(object):
            def __init__(self):
                self.conv_encoder = Heads()

        encoder = Holder()
        probe = DIAGNOSTIC.EncoderProbe(encoder)
        value = torch.tensor([[1.0, 2.0]])
        expected_mu = encoder.conv_encoder.mu(value)
        expected_log_sigma = encoder.conv_encoder.sigma(value)
        mu, log_sigma, sigma = probe.values()
        self.assertTrue(torch.equal(mu, expected_mu))
        self.assertTrue(torch.equal(log_sigma, expected_log_sigma))
        self.assertTrue(torch.equal(sigma, torch.exp(expected_log_sigma)))
        probe.close()


if __name__ == "__main__":
    unittest.main()
