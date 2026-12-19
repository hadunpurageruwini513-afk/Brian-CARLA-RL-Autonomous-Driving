import json
import sys
import argparse
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

parser = argparse.ArgumentParser(description="Read one explicitly selected training log")
parser.add_argument("metrics", type=Path)
args = parser.parse_args()
data = json.loads(args.metrics.read_bytes())
if not data:
    parser.error("Empty metrics file")
print(f"Total recorded episodes: {len(data)}")
latest = data[-1]
print(f"Latest episode: {latest['episode']} at timestep {latest['timestep']}")

# Start0 episodes (origin full route)
start0 = [x for x in data if x.get('episode_start_waypoint_index') == 0]
print(f"\n--- Start0 (From WP 0起点发车) 回合统计 (共 {len(start0)} 次) ---")
for x in start0[-8:]:
    print(f"Ep {x['episode']}: 到达路标 WP {x['current_waypoint_index']}, 行驶步数 {x['steps']}, 奖励 {x['reward']:.1f}, 车道偏离 {x['center_lane_deviation']:.4f}m, 终结原因 {x['termination_reason']}")

# A course endpoint is not a distance from WP 0.
deltas = [r['current_waypoint_index'] - r['episode_start_waypoint_index']
          for r in data if r.get('episode_start_waypoint_index') is not None]
print(f"可计算推进量的回合 {len(deltas)} / {len(data)}")
if deltas:
    print(f"单回合最大推进量 {max(deltas)} WP，平均推进量 {sum(deltas)/len(deltas):.1f} WP")

# Recent 20 episodes trend
print(f"\n--- 最近 20 回合各路段进展 ---")
for x in data[-20:]:
    start_wp = x.get('episode_start_waypoint_index', '缺失')
    end_wp = x.get('current_waypoint_index', '缺失')
    phase = x.get('curriculum_phase', 'unknown')
    target = x.get('curriculum_segment_end', 'none')
    print(f"Ep {x['episode']}: 工况={phase} | 起点 WP {start_wp} -> 终点 WP {end_wp} (目标: {target}) | 奖励: {x['reward']:.1f} | 偏离: {x['center_lane_deviation']:.4f}m | 原因: {x['termination_reason']}")
