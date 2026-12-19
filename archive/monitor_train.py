#!/usr/bin/env python3
"""Monitor CARLA Town07 Branch A-v2 training progress in real-time."""

import glob
import json
import os
import subprocess
import sys
import torch

RUN_DIR = "/root/autodl-tmp/carla-thesis/runs/a_adaptive_kl_seed0_v2"
METRICS_FILE = os.path.join(RUN_DIR, "episode_metrics.json")
LOG_FILE = os.path.join(RUN_DIR, "train.log")
BEST_FILE = os.path.join(RUN_DIR, "best.pt")

def main():
    # 1. Process / screen status
    screens = subprocess.getoutput("screen -ls")
    is_alive = "train_a_v2" in screens
    print(f"=== TRAINING MONITOR: {'[RUNNING]' if is_alive else '[STOPPED]'} ===")

    # 2. Episode metrics
    if not os.path.exists(METRICS_FILE):
        print("No episode_metrics.json found yet.")
        return

    try:
        with open(METRICS_FILE, "r") as f:
            metrics = json.load(f)
    except Exception as e:
        print(f"Error reading metrics: {e}")
        return

    if not metrics:
        print("Metrics file is empty.")
        return

    total_episodes = len(metrics)
    last_record = metrics[-1]
    total_timesteps = last_record["timestep"]

    start0_records = [m for m in metrics if m.get("route_start_replay") is True]
    max_start0_comp = max((m["route_completion"] for m in start0_records), default=0.0)
    max_start0_wp = max((m["current_waypoint_index"] for m in start0_records), default=0)

    curriculum_records = [m for m in metrics if not m.get("route_start_replay")]
    max_curr_wp = max((m["current_waypoint_index"] for m in curriculum_records), default=0)

    recent_10 = metrics[-10:]
    recent_rew = sum(m["reward"] for m in recent_10) / len(recent_10)
    recent_comp = sum(m["route_completion"] for m in recent_10) / len(recent_10)
    reasons = {}
    for m in recent_10:
        r = m.get("termination_reason", "unknown")
        reasons[r] = reasons.get(r, 0) + 1

    print(f"Episodes: {total_episodes} | Timesteps: {total_timesteps:,} / 450,000")
    print(f"Curriculum Max WP: {max_curr_wp} | Start0 Max WP: {max_start0_wp} (Comp: {max_start0_comp*100:.2f}%)")
    print(f"Recent 10 Mean Reward: {recent_rew:.2f} | Mean Comp: {recent_comp*100:.2f}% | Reasons: {reasons}")

    # 3. Best checkpoint
    if os.path.exists(BEST_FILE):
        try:
            ckpt = torch.load(BEST_FILE, map_location="cpu", weights_only=False)
            b_step = ckpt.get("timestep", "N/A")
            b_ep = ckpt.get("episode", "N/A")
            b_up = ckpt.get("updates", "N/A")
            b_q = ckpt.get("selection_quality", [])
            print(f"Best.pt -> Step: {b_step} | Episode: {b_ep} | Updates: {b_up}")
            if len(b_q) >= 4:
                print(f"Best Quality -> SuccRate: {b_q[0]:.2f} | MaxComp: {b_q[1]*100:.2f}% | MeanComp: {b_q[2]*100:.2f}% | MeanRew: {b_q[3]:.2f}")
        except Exception as e:
            print(f"Error inspecting best.pt: {e}")

    # 4. Recent adaptive KL logs
    if os.path.exists(LOG_FILE):
        kl_lines = subprocess.getoutput(f"grep 'ADAPTIVE_KL_UPDATE' {LOG_FILE} | tail -n 3")
        if kl_lines:
            print("Recent Adaptive KL Updates:")
            for line in kl_lines.strip().split("\n"):
                print("  " + line)

if __name__ == "__main__":
    main()
