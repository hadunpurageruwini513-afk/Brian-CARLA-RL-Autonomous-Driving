import json
import os
import sys
import numpy as np

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Load current snapshot
cur_rows = json.load(open('图表/城镇七_当前基线训练_绘图数据快照.json', encoding='utf-8'))
hist_rows = json.load(open('图表/城镇七_历史基线训练_绘图数据快照.json', encoding='utf-8')) if os.path.exists('图表/城镇七_历史基线训练_绘图数据快照.json') else []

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

# Analyze in phases (Phase 1: 1-120k steps / eps ~1-200, Phase 2: 120k-442k steps / eps 201-440)
p1_rews = [r['reward'] for r in cur_rows if r['timestep'] <= 120000]
p2_rews = [r['reward'] for r in cur_rows if r['timestep'] > 120000]

print("\n=== 当前训练指标统计 ===")
print(f"全量奖励: Mean={np.mean(cur_rews):.2f}, Std={np.std(cur_rews):.2f}, Min={np.min(cur_rews):.2f}, Max={np.max(cur_rews):.2f}")
print(f"阶段1 (弯道课程 0-120k 步, {len(p1_rews)}回合): Mean={np.mean(p1_rews):.2f}, Max={np.max(p1_rews):.2f}")
print(f"阶段2 (直道+整合 120k-442k 步, {len(p2_rews)}回合): Mean={np.mean(p2_rews):.2f}, Max={np.max(p2_rews):.2f}")
print(f"最后50回合奖励: Mean={np.mean(cur_rews[-50:]):.2f}, Std={np.std(cur_rews[-50:]):.2f}")
print(f"最后20回合奖励: Mean={np.mean(cur_rews[-20:]):.2f}, Std={np.std(cur_rews[-20:]):.2f}")
print(f"终结原因统计: {cur_terms}")

# Start0 episodes analysis
start0_eps = [r for r in cur_rows if r.get('episode_start_waypoint_index') == 0]
start0_rews = [r['reward'] for r in start0_eps]
start0_wps = [r['current_waypoint_index'] for r in start0_eps]
print(f"\n=== 起点发车 (WP 0) 回合统计 ({len(start0_eps)} 次) ===")
print(f"起点发车平均奖励: {np.mean(start0_rews):.2f}, 最高奖励: {np.max(start0_rews):.2f}")
print(f"起点发车平均路标: {np.mean(start0_wps):.1f}, 最高到达路标: {np.max(start0_wps)}")
print(f"起点发车后10次路标分布: {start0_wps[-10:]}")
print(f"起点发车后10次奖励分布: {[round(x,1) for x in start0_rews[-10:]]}")

# Historical comparison if available
if hist_rows:
    hist_rews = [r['reward'] for r in hist_rows]
    print("\n=== 历史基线对比 ===")
    print(f"历史全量奖励: Mean={np.mean(hist_rews):.2f}, Std={np.std(hist_rews):.2f}, Min={np.min(hist_rews):.2f}, Max={np.max(hist_rews):.2f}")
    print(f"历史最后50回合奖励: Mean={np.mean(hist_rews[-50:]):.2f}")
