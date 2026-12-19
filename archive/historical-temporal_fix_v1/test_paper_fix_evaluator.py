#!/usr/bin/env python3
import importlib.util
import os
import unittest


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVALUATOR_PATH = os.path.join(
    PROJECT_ROOT,
    "reproduction",
    "tools",
    "evaluation",
    "paper_fix_town07_eval.py",
)
SPEC = importlib.util.spec_from_file_location("paper_fix_town07_eval", EVALUATOR_PATH)
EVALUATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVALUATOR)
SELECTOR_PATH = os.path.join(
    PROJECT_ROOT,
    "reproduction",
    "tools",
    "evaluation",
    "select_town07_eval_candidate.py",
)
SELECTOR_SPEC = importlib.util.spec_from_file_location(
    "select_town07_eval_candidate", SELECTOR_PATH
)
SELECTOR = importlib.util.module_from_spec(SELECTOR_SPEC)
SELECTOR_SPEC.loader.exec_module(SELECTOR)


def checkpoint(format_name="paper-protocol-ppo-v4"):
    return {
        "format": format_name,
        "observation_semantics": EVALUATOR.EXPECTED_OBSERVATION_SEMANTICS,
        "camera_preprocessing": EVALUATOR.EXPECTED_CAMERA_PREPROCESSING,
        "temporal_semantics": EVALUATOR.EXPECTED_TEMPORAL_SEMANTICS,
        "environment": {"town": "Town07"},
        "policy_state_dict": {"policy": 1},
        "old_policy_state_dict": {"old": 2},
        "arguments": {},
    }


class EvaluatorTests(unittest.TestCase):
    def test_extracts_old_policy_for_mean_action_evaluation(self):
        self.assertEqual(EVALUATOR.policy_state(checkpoint()), {"old": 2})

    def test_rejects_legacy_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "paper-protocol-ppo-v4"):
            EVALUATOR.validate_checkpoint(checkpoint("paper-protocol-ppo-v3"))

    def test_rejects_wrong_camera_preprocessing(self):
        value = checkpoint()
        value["camera_preprocessing"] = "legacy-width-height-bgr-v0"
        with self.assertRaisesRegex(ValueError, "camera preprocessing"):
            EVALUATOR.validate_checkpoint(value)

    def test_rejects_wrong_town(self):
        value = checkpoint()
        value["environment"]["town"] = "Town02"
        with self.assertRaisesRegex(ValueError, "Town07"):
            EVALUATOR.validate_checkpoint(value)

    def test_rejects_missing_temporal_semantics(self):
        value = checkpoint()
        value.pop("temporal_semantics")
        with self.assertRaisesRegex(ValueError, "temporal semantics"):
            EVALUATOR.validate_checkpoint(value)

    def test_candidate_ranking_prioritizes_success(self):
        no_success = {
            "summary": {
                "successes": 0,
                "mean_route_completion": 0.9,
                "max_route_completion": 0.9,
                "mean_reward": 1000.0,
            }
        }
        one_success = {
            "summary": {
                "successes": 1,
                "mean_route_completion": 0.2,
                "max_route_completion": 1.0,
                "mean_reward": -100.0,
            }
        }
        self.assertGreater(SELECTOR.rank_key(one_success), SELECTOR.rank_key(no_success))


if __name__ == "__main__":
    unittest.main()
