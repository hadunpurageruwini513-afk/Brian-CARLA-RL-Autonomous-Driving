"""Offline checks for the manually switched Town07 PPO curriculum."""

import json
import os
import unittest

from train_ppo_curve_straight import (
    load_curriculum_plan,
    read_requested_stage,
    select_curriculum_segment,
    sha256,
    validate_next_stage,
)


HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "reproduction", "curve_straight_curriculum_v1.json")
ROUTE = os.path.join(HERE, "reproduction", "routes", "route-cycles.json")


class ManualCurriculumContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROUTE, "r", encoding="utf-8") as handle:
            cls.waypoints = json.load(handle)["towns"]["Town07"]["cycle"]["waypoints"]
        cls.plan = load_curriculum_plan(PLAN, sha256(ROUTE), len(cls.waypoints))

    def test_manual_order_and_start0_bend_coverage(self):
        self.assertEqual(self.plan["stage_order"], ["straight", "curve", "full"])
        curve = self.plan["curve_segments"]
        self.assertTrue(any(s["start"] <= 265 and s["end"] >= 275 for s in curve))
        self.assertEqual(self.plan["full_segments"], [
            {"name": "start0_full_route", "start": 0, "end": None}
        ])

    def test_straight_cores_have_small_heading_changes(self):
        for segment in self.plan["straight_segments"]:
            turns = [
                abs((self.waypoints[i + 1]["yaw"] - self.waypoints[i]["yaw"] + 180) % 360 - 180)
                for i in range(segment["start"], segment["end"])
            ]
            self.assertLessEqual(max(turns), 1.0, segment["name"])
            self.assertLessEqual(sum(turns) / len(turns), 0.25, segment["name"])

    def test_manual_switch_only_moves_forward_one_stage(self):
        order = self.plan["stage_order"]
        self.assertFalse(validate_next_stage(order, "straight", "straight"))
        self.assertTrue(validate_next_stage(order, "straight", "curve"))
        self.assertTrue(validate_next_stage(order, "curve", "full"))
        with self.assertRaises(ValueError):
            validate_next_stage(order, "straight", "full")
        with self.assertRaises(ValueError):
            validate_next_stage(order, "curve", "straight")

    def test_segment_rotation_is_per_stage(self):
        straight = self.plan["straight_segments"]
        self.assertEqual(select_curriculum_segment(self.plan, "straight", 0), straight[0])
        self.assertEqual(select_curriculum_segment(self.plan, "straight", len(straight)), straight[0])


if __name__ == "__main__":
    unittest.main()
