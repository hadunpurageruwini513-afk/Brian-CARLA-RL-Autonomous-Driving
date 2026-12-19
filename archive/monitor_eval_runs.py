import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from statistics import mean
from collections import Counter
import math
import json

TARGET_RUNS = [
    ("eval_branch_b_g2", "/root/autodl-tmp/carla-thesis/runs/eval_branch_b_g2"),
    ("eval_branch_b_g2_no_clamp", "/root/autodl-tmp/carla-thesis/runs/eval_branch_b_g2_no_clamp"),
    ("eval_branch_b_g2_clamp_only", "/root/autodl-tmp/carla-thesis/runs/eval_branch_b_g2_clamp_only"),
    ("eval_branch_ab_joint", "/root/autodl-tmp/carla-thesis/runs/eval_branch_ab_joint"),
]

def run_ssh(cmd, timeout=15):
    full_cmd = ["ssh", "-o", "ConnectTimeout=5", "-n", "Auto2", cmd]
    try:
        res = subprocess.run(full_cmd, capture_output=True, text=True, timeout=timeout)
        return res.stdout.strip(), res.returncode
    except Exception as e:
        return str(e), -1

def fetch_summary(name, remote_path):
    """Publish a local snapshot only after a fresh, successful, complete transfer."""
    with TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "eval_results.json"
        result = subprocess.run(["scp", f"Auto2:{remote_path}/eval_results.json", str(candidate)])
        if result.returncode:
            raise ValueError(f"scp exited {result.returncode}")
        raw = candidate.read_bytes()
        obj = json.loads(raw)
        rows = obj["episodes"]
        if len(rows) != 10 or obj["episodes_count"] != len(rows):
            raise ValueError("expected ten completed episodes")
        if sorted(row["seed"] for row in rows) != list(range(1000, 1010)):
            raise ValueError("unexpected or repeated seeds")
        terms = Counter(row["termination_reason"] for row in rows)
        if obj["termination_distribution"] != terms:
            raise ValueError("termination counts disagree")
        summary = {}
        for prefix, key in (("reward", "reward"), ("waypoint", "waypoint_reached"),
                            ("completion", "route_completion"),
                            ("center_lane_deviation", "center_lane_deviation")):
            value = mean(row[key] for row in rows)
            if not math.isfinite(value) or not math.isclose(value, obj[prefix + "_mean"]):
                raise ValueError(f"invalid {prefix} mean")
            summary[prefix] = value
        dest = Path("experiments") / "incoming"
        dest.mkdir(exist_ok=True, parents=True)
        target = Path(mkdtemp(prefix=name + "-", dir=dest)) / candidate.name
        target.write_bytes(raw)
        print(f"[Downloaded] {target} (weight association not checked)")
        print("Means", summary, "Terminations", dict(terms))
        print("Clamp triggers (recorded mean)", obj.get("clamp_triggers_mean", "unavailable"))


def main():
    print(f"Tracking {len(TARGET_RUNS)} evaluation runs on Auto2...", flush=True)
    seen_lines = set()
    completed_runs = set()

    while True:
        # Check active evaluate process
        ps_out, _ = run_ssh("ps aux | grep evaluate_a0_modern | grep -v grep")

        # Check each target run
        for name, remote_path in TARGET_RUNS:
            # Check log file
            log_tail, _ = run_ssh(f"tail -n 20 {remote_path}/eval.log 2>/dev/null")
            if log_tail:
                for line in log_tail.splitlines():
                    if "EVAL_EPISODE" in line or "Evaluation complete" in line or "Mean Reward" in line:
                        key = f"{name}::{line}"
                        if key not in seen_lines:
                            seen_lines.add(key)
                            print(f"[{name}] {line}", flush=True)

            # Check if this run has completed (only via 'Evaluation complete' in log)
            if name not in completed_runs:
                check_done, check_code = run_ssh(f"grep -q 'Evaluation complete' {remote_path}/eval.log 2>/dev/null && echo COMPLETE")
                if check_done == "COMPLETE" and check_code == 0:
                    try:
                        fetch_summary(name, remote_path)
                    except (OSError, KeyError, ValueError, TypeError) as exc:
                        print(f"[Incomplete] {name} — {exc}", flush=True)
                    else:
                        completed_runs.add(name)

        if len(completed_runs) == len(TARGET_RUNS):
            print(f"Downloaded {len(completed_runs)} complete logs. Check matching policies separately.", flush=True)
            break

        # Check if process is gone and not all completed
        if not ps_out and len(completed_runs) < len(TARGET_RUNS):
            screens, _ = run_ssh("screen -ls")
            if "eval_suite" not in screens:
                print(f"[WARNING] eval_suite screen is not active! Output: {screens}", flush=True)
                for name, remote_path in TARGET_RUNS:
                    if name not in completed_runs:
                        err_tail, _ = run_ssh(f"tail -n 30 {remote_path}/eval.log 2>/dev/null")
                        print(f"[LAST LOG for {name}]:\n{err_tail}", flush=True)
                break

        time.sleep(20)

if __name__ == "__main__":
    main()
