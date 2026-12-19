import json
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

data = json.load(open('latest_ppo_episode_metrics.json', encoding='utf-8'))
print(f"Total recorded episodes: {len(data)}")
latest = data[-1]
print(f"Latest episode: {latest['episode']} at timestep {latest['timestep']}")

# Start0 episodes (origin full route)
start0 = [x for x in data if x.get('episode_start_waypoint_index') == 0]
print(f"\n--- Start0 (From WP 0起点发车) 回合统计 (共 {len(start0)} 次) ---")
for x in start0[-8:]:
    print(f"Ep {x['episode']}: 到达路标 WP {x['current_waypoint_index']}, 行驶步数 {x['steps']}, 奖励 {x['reward']:.1f}, 车道偏离 {x['center_lane_deviation']:.4f}m, 终结原因 {x['termination_reason']}")

# Waypoint distribution across all segments
all_wps = [x['current_waypoint_index'] for x in data]
print(f"\n--- 全局路标渗透分布 ---")
print(f"全量历史最高路标: WP {max(all_wps)}")
print(f"全量历史平均路标: WP {sum(all_wps)/len(all_wps):.1f}")

# Recent 20 episodes trend
print(f"\n--- 最近 20 回合各路段进展 ---")
for x in data[-10:]:
    start_wp = x.get('episode_start_waypoint_index', 0)
    end_wp = x.get('current_waypoint_index', 0)
    phase = x.get('curriculum_phase', 'unknown')
    target = x.get('curriculum_segment_end', 'none')
    print(f"Ep {x['episode']}: 工况={phase} | 起点 WP {start_wp} -> 终点 WP {end_wp} (目标: {target}) | 奖励: {x['reward']:.1f} | 偏离: {x['center_lane_deviation']:.4f}m | 原因: {x['termination_reason']}")
