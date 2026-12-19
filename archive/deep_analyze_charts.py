import json
import argparse
from pathlib import Path
import sys
import numpy as np

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

parser = argparse.ArgumentParser(description="Summarize recorded phases only")
parser.add_argument("current", type=Path)
parser.add_argument("--historical", type=Path)
args = parser.parse_args()
cur_rows = json.loads(args.current.read_bytes())
hist_rows = json.loads(args.historical.read_bytes()) if args.historical else []
if not cur_rows:
    parser.error("Empty metrics file")

print(f"当前训练总回合: {len(cur_rows)}")
print(f"历史基线总回合: {len(hist_rows)}")

# Current statistics
cur_rews = [r['reward'] for r in cur_rows]
cur_steps = [r['steps'] for r in cur_rows]
cur_wps = [r['current_waypoint_index'] for r in cur_rows]
cur_devs = [r['center_lane_deviation'] for r in cur_rows]
cur_terms = {}
for r in cur_rows:
    t = r['termination_reason']
    cur_terms[t] = cur_terms.get(t, 0) + 1

phases = sorted({r["curriculum_phase"] for r in cur_rows if r.get("curriculum_phase")})

print("\n=== 当前训练指标统计 ===")
print(f"全量奖励: Mean={np.mean(cur_rews):.2f}, Std={np.std(cur_rews):.2f}, Min={np.min(cur_rews):.2f}, Max={np.max(cur_rews):.2f}")
for phase in phases:
    scores = [r["reward"] for r in cur_rows if r.get("curriculum_phase") == phase]
    print(f"{phase}，{len(scores)} 回合，平均奖励 {np.mean(scores):.2f}")
print(f"最后50回合奖励: Mean={np.mean(cur_rews[-50:]):.2f}, Std={np.std(cur_rews[-50:]):.2f}")
print(f"最后20回合奖励: Mean={np.mean(cur_rews[-20:]):.2f}, Std={np.std(cur_rews[-20:]):.2f}")
print(f"终结原因统计: {cur_terms}")

# Start0 episodes analysis
start0_eps = [r for r in cur_rows if r.get('episode_start_waypoint_index') == 0]
start0_rews = [r['reward'] for r in start0_eps]
start0_wps = [r['current_waypoint_index'] for r in start0_eps]
print(f"\n=== 起点发车 (WP 0) 回合统计 ({len(start0_eps)} 次) ===")
if start0_eps:
    print(f"起点发车平均奖励 {np.mean(start0_rews):.2f}，最高奖励 {np.max(start0_rews):.2f}")
    print(f"起点发车平均路标 {np.mean(start0_wps):.1f}，最高到达 WP {np.max(start0_wps)}")
    print(f"最近 10 次从 WP 0 出发的终点 {start0_wps[-10:]}")

# Historical comparison if available
if hist_rows:
    hist_rews = [r['reward'] for r in hist_rows]
    print("\n=== 历史基线对比 ===")
    print(f"历史全量奖励: Mean={np.mean(hist_rews):.2f}, Std={np.std(hist_rews):.2f}, Min={np.min(hist_rews):.2f}, Max={np.max(hist_rews):.2f}")
    print(f"历史最后50回合奖励: Mean={np.mean(hist_rews[-50:]):.2f}")
