"""Offline regression checks. All negative cases are in-memory changes or temporary files."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from archive import monitor_eval_runs, monitor_ppo_training, monitor_train
from tools import audit_town07 as audit
from curriculum_map_data import load_map


class PublishedEvidence(unittest.TestCase):
    def setUp(self):
        self.spec = audit.read(ROOT / "docs/evidence.json")
        self.folder = audit.DATA / "a0_modern_v2_lap"
        self.obj = audit.read(self.folder / "eval_results.json")
        self.out = audit.read(self.folder / "run_manifest.json")["arguments"]["output_dir"]
        self.models = self.spec["packages"]["ppo-checkpoints.zip"]["members"]

    def check(self, obj):
        return audit.check_eval(obj, self.models["reproduction_artifacts/a0_modern_v2_lap/best.pt"],
                                self.out, self.spec["route_sha256"], 3448)

    def test_frozen_records(self):
        with redirect_stdout(StringIO()):
            audit.audit()

    def test_cannot_present_v2_as_v3(self):
        self.assertFalse((audit.DATA / "a0_modern_final_baseline/eval_results.json").exists())
        v3 = audit.read(audit.DATA / "a0_modern_final_baseline/run_manifest.json")
        self.out = v3["arguments"]["output_dir"]
        with self.assertRaises(ValueError):
            self.check(self.obj)

    def test_wrong_weight_or_route_fails(self):
        for key in ("checkpoint_sha256", "route_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(dict(self.obj, **{key: "0" * 64}))

    def test_wrong_stats_or_seeds_fail(self):
        for key in ("reward_mean", "waypoint_mean", "completion_std", "success_rate"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(dict(self.obj, **{key: self.obj[key] + 1}))
        self.obj["episodes"][0]["seed"] = self.obj["episodes"][1]["seed"]
        with self.assertRaises(ValueError):
            self.check(self.obj)

    def test_readme_rows_match_logs(self):
        text = (ROOT / "README.md").read_text(encoding="utf8")
        table = [line for line in text.splitlines() if "eval_results.json)" in line]
        self.assertEqual(len(table), len(audit.EVALUATIONS))
        for folder, line in zip(audit.EVALUATIONS, table):
            p = audit.DATA / folder / "eval_results.json"
            obj = audit.read(p)
            self.assertIn(p.relative_to(ROOT).as_posix(), line)
            self.assertEqual(obj["termination_distribution"], {"offroad": len(obj["episodes"])})
            self.assertEqual([v.strip() for v in line.split("|")[2:-1]], [
                f"`{obj['checkpoint_sha256'][:8]}`",
                f"{obj['waypoint_mean']:.1f}", f"{obj['completion_mean']:.2%}",
                f"{obj['reward_mean']:.2f}", f"{obj['center_lane_deviation_mean']:.4f}",
                f"{len(obj['episodes'])} 次出界",
            ])

    def test_no_unlisted_results_in_git(self):
        if not (ROOT / ".git").exists():
            self.skipTest("Source archive, no Git index")
        names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf8").split("\0")
        self.assertEqual(sorted(n for n in names if n.endswith(("eval_results.json", "episode_metrics.json", "demo.json"))),
                         sorted(n for n in self.spec["records"] if n.endswith(("eval_results.json", "episode_metrics.json", "demo.json"))))
        self.assertFalse([n for n in names if n.lower().endswith((".mp4", ".gif", ".avi", ".webm", ".mov", ".mkv", ".zip"))])

    def test_map_uses_plan(self):
        wps, straight, curves = load_map()
        html = (ROOT / "图表/Town07_课程路标交互式地图.html").read_text(encoding="utf8")
        points = json.loads(re.search(r"const waypoints = (\[.*?\]);", html).group(1))
        self.assertEqual(len(points), len(wps))
        for i, (point, wp) in enumerate(zip(points, wps)):
            self.assertEqual((point["i"], point["x"], point["y"]), (i, round(wp["x"], 2), round(wp["y"], 2)))
        buttons = re.findall(r'onclick="highlightSegment\((\d+), (\d+),', html)
        self.assertEqual(buttons, [(str(r["start"]), str(r["end"])) for r in straight + curves])
        self.assertNotRegex(html, r"通关率|满额|成功|穿透")

    def test_failed_episode_never_prints_fixed_success(self):
        row = dict(audit.read(self.folder / "episode_metrics.json")[-1])
        self.assertEqual(row["termination_reason"], "offroad")
        row["curriculum_segment_end"] = row["current_waypoint_index"] + 1
        row.pop("center_lane_deviation")
        data = {"metrics": {"recent": [row], "total_count": 1}}
        out = StringIO()
        with patch.object(monitor_ppo_training, "get_remote_metrics", return_value=data), redirect_stdout(out):
            monitor_ppo_training.print_report()
        self.assertIn("达到分段目标 0 次，出界 1 次", out.getvalue())
        self.assertIn("偏移 m缺失", out.getvalue())
        self.assertNotIn("通关", out.getvalue())

    def test_start_is_measured_not_inferred_from_replay(self):
        data = audit.DATA / "a0_modern_baseline/episode_metrics.json"
        rows = audit.read(data)
        start0 = [r for r in rows if r["episode_start_waypoint_index"] == 0]
        self.assertNotEqual(len(start0), sum(r["route_start_replay"] for r in rows))
        out = StringIO()
        with patch.object(monitor_train, "METRICS_FILE", data), \
             patch.object(monitor_train, "LOG_FILE", data.parent / "absent.log"), \
             patch.object(monitor_train, "BEST_FILE", data.parent / "absent.pt"), \
             patch.object(subprocess, "getoutput", return_value=""), redirect_stdout(out):
            monitor_train.main()
        self.assertIn(f"Start0 rows: {len(start0)}, max WP: {max(r['current_waypoint_index'] for r in start0)}",
                      out.getvalue())
        self.assertIn("Other starts max delta: N/A", out.getvalue())

    def test_failed_download_cannot_reuse_previous_json(self):
        previous = Path.cwd()
        with TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                stale = Path("runs/target/eval_results.json")
                stale.parent.mkdir(parents=True)
                stale.write_bytes((self.folder / "eval_results.json").read_bytes())
                out = StringIO()
                with patch.object(monitor_eval_runs, "TARGET_RUNS", [("target", "unavailable")]), \
                     patch.object(monitor_eval_runs, "run_ssh", side_effect=lambda cmd:
                                  ("COMPLETE", 0) if "grep -q" in cmd else ("", 0)), \
                     patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 1)), \
                     patch.object(monitor_eval_runs.time, "sleep", side_effect=AssertionError), redirect_stdout(out):
                    monitor_eval_runs.main()
                self.assertIn("[Incomplete]", out.getvalue())
                self.assertNotIn("Downloaded", out.getvalue())
                self.assertNotIn(f"{self.obj['reward_mean']:.2f}", out.getvalue())
                self.assertFalse(Path("experiments").exists())
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
