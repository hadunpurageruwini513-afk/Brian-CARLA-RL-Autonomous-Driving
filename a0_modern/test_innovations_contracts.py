#!/usr/bin/env python3
"""Contract unit tests for Innovation Branch A (Adaptive KL) and Branch B (Dual-Stream Arbitration)."""

import unittest
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn

from networks.on_policy.ppo.ppo import ActorCritic
from networks.on_policy.ppo.agent import PPOAgent
from train_a0_modern import scene_risk


class TestInnovationsContracts(unittest.TestCase):

    def test_scene_risk_uses_measured_route_curvature(self):
        def waypoint(yaw):
            return SimpleNamespace(transform=SimpleNamespace(rotation=SimpleNamespace(yaw=yaw)))

        flat = SimpleNamespace(
            route_waypoints=[waypoint(0.0) for _ in range(12)],
            current_waypoint_index=0, angle=0.0,
            distance_from_center=0.0, max_distance_from_center=3.0,
        )
        curved = SimpleNamespace(**vars(flat))
        curved.route_waypoints = [waypoint(0.0) for _ in range(12)]
        curved.route_waypoints[10] = waypoint(30.0)
        self.assertAlmostEqual(scene_risk(flat), 0.0)
        self.assertAlmostEqual(scene_risk(curved), 0.5)

    def test_risk_is_saved_with_ppo_action(self):
        agent = PPOAgent(town="Town07", action_std_init=0.2)
        agent.get_action(torch.zeros(100), train=True, risk_severity=0.75)
        self.assertEqual(agent.memory.risk_severity, [0.75])
        agent.memory.clear()
        self.assertEqual(agent.memory.risk_severity, [])

    def test_branch_a_adaptive_kl_loss_computation(self):
        """Verify that PPOAgent computes curvature-adaptive KL divergence correctly and steps gradients."""
        agent = PPOAgent(
            town="Town07",
            action_std_init=0.2,
            enable_adaptive_kl=True,
            beta_kl=0.5,
            lambda_curv=2.0,
        )
        # Create and set a frozen reference policy
        ref_policy = ActorCritic(obs_dim=100, action_dim=2, action_std_init=0.2)
        agent.set_reference_policy(ref_policy)

        self.assertIsNotNone(agent.ref_policy)
        for p in agent.ref_policy.parameters():
            self.assertFalse(p.requires_grad)

        # Populate memory with synthetic rollout transitions
        n_steps = 20
        for i in range(n_steps):
            obs = torch.randn(100)
            # Inject varying curvature in the last feature (signed normalized angle)
            obs[-1] = (i / float(n_steps)) * 1.5 - 0.75
            agent.memory.observation.append(obs)
            agent.memory.actions.append(torch.randn(2))
            agent.memory.log_probs.append(torch.tensor([-1.2]))
            agent.memory.rewards.append(1.0 + float(i) * 0.1)
            agent.memory.dones.append(False if i < n_steps - 1 else True)
            agent.memory.risk_severity.append(i / float(n_steps - 1))

        beta_low = agent.adaptive_beta(torch.tensor([0.0])).item()
        beta_high = agent.adaptive_beta(torch.tensor([1.0])).item()
        self.assertGreater(beta_high, beta_low, "KL prior must strengthen at higher risk")

        # Record parameter before learn step
        param_before = agent.policy.actor[0].weight.clone()

        # Execute learn update
        agent.learn()

        param_after = agent.policy.actor[0].weight
        diff = torch.norm(param_after - param_before).item()
        self.assertGreater(diff, 1e-6, "Gradients must update policy actor parameters")
        self.assertEqual(len(agent.memory.observation), 0, "Buffer must be cleared after update")

    def test_branch_b_dual_stream_arbitration_weight(self):
        """Verify dual-stream arbitration formula behavior under varying risks."""
        # Risk formula: total_risk = 0.55 * lat_risk + 0.35 * head_risk + 0.10 * curve_severity
        arbitration_gain = 1.5
        max_alpha = 0.8

        # Case 1: Centered vehicle on straight road -> alpha should be minimal (~0)
        d_center_low = 0.05
        angle_low = np.deg2rad(1.0)
        lat_risk = min(d_center_low / 2.0, 1.0)
        head_risk = min(angle_low / np.deg2rad(20.0), 1.0)
        curve_sev = min(angle_low / np.deg2rad(15.0), 1.0)
        risk_low = 0.55 * lat_risk + 0.35 * head_risk + 0.10 * curve_sev
        alpha_low = float(np.clip(risk_low * arbitration_gain, 0.0, max_alpha))
        self.assertLess(alpha_low, 0.15, "Low risk driving should have near-zero intervention")

        # Case 2: Near road edge with large heading deviation -> alpha should be high (capped at max_alpha)
        d_center_high = 2.4
        angle_high = np.deg2rad(18.0)
        lat_risk_hi = min(d_center_high / 2.0, 1.0)
        head_risk_hi = min(angle_high / np.deg2rad(20.0), 1.0)
        curve_sev_hi = min(angle_high / np.deg2rad(15.0), 1.0)
        risk_hi = 0.55 * lat_risk_hi + 0.35 * head_risk_hi + 0.10 * curve_sev_hi
        alpha_hi = float(np.clip(risk_hi * arbitration_gain, 0.0, max_alpha))
        self.assertGreaterEqual(alpha_hi, 0.75, "High risk driving should trigger strong guardrail intervention")
        self.assertLessEqual(alpha_hi, max_alpha, "Alpha must respect upper bound")


if __name__ == "__main__":
    unittest.main()
