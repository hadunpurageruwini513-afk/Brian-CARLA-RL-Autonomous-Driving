import subprocess
import time
import os
import sys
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

def main():
    print("Monitor started. Tracking 4 evaluation runs on Auto2...", flush=True)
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
                check_done, _ = run_ssh(f"grep -q 'Evaluation complete' {remote_path}/eval.log 2>/dev/null && echo COMPLETE")
                if "COMPLETE" in check_done:
                    print(f"\n==========================================", flush=True)
                    print(f">>> [COMPLETE] {name} finished! Syncing JSON...", flush=True)
                    local_dir = os.path.join("runs", name)
                    os.makedirs(local_dir, exist_ok=True)
                    local_json = os.path.join(local_dir, "eval_results.json")
                    subprocess.run(["scp", f"Auto2:{remote_path}/eval_results.json", local_json])
                    completed_runs.add(name)
                    
                    if os.path.exists(local_json):
                        try:
                            with open(local_json, 'r') as f:
                                d = json.load(f)
                            print(f">>> SUMMARY for {name}:", flush=True)
                            print(f"    Mean Reward: {d.get('reward_mean', 0):.2f} +/- {d.get('reward_std', 0):.2f}", flush=True)
                            print(f"    Mean WP: {d.get('waypoint_mean', 0):.1f} | Max WP: {d.get('waypoint_max', 0)}", flush=True)
                            print(f"    Mean Completion: {d.get('completion_mean', 0)*100:.2f}%", flush=True)
                            print(f"    Lane Deviation: {d.get('center_lane_deviation_mean', 0):.4f}m", flush=True)
                            print(f"    Clamp Triggers: {d.get('clamp_triggers_mean', 0):.1f} ({d.get('clamp_trigger_rate_mean', 0)*100:.3f}%)", flush=True)
                            print(f"    Terminations: {d.get('termination_distribution', {})}", flush=True)
                        except Exception as e:
                            print(f"    Error reading JSON: {e}", flush=True)
                    print(f"==========================================\n", flush=True)

        if len(completed_runs) == len(TARGET_RUNS):
            print(">>> ALL 4 EVALUATION RUNS ARE COMPLETE! Exiting monitor.", flush=True)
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
