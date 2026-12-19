"""只读显示 Auto2 城镇七基线训练指标。可由 watch 定期刷新。"""

import json
from datetime import datetime
from pathlib import Path
from statistics import mean


项目目录 = Path("/root/autodl-tmp/carla-thesis")
训练目录 = 项目目录 / "runs/ppo_curve_straight_seed0_432747_v1"
指标文件 = 训练目录 / "episode_metrics.json"
日志文件 = 训练目录 / "train.log"
目标步数 = 432_747
指标字段 = (
    "reward",
    "center_lane_deviation",
    "distance_covered_source_metric",
)


def 均值(items, key):
    return mean(float(item[key]) for item in items)


def main():
    print(f"Auto2 · 城镇七基线训练 | {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"数据文件：{指标文件}")
    try:
        rows = json.loads(指标文件.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"指标文件暂不可读：{exc}")
        return
    if not rows:
        print("尚无已完成回合。")
        return

    last = rows[-1]
    steps = int(last["timestep"])
    print(f"累计仿真步数：{steps:,} / {目标步数:,}（{steps / 目标步数:.1%}）")
    print(f"累计已完成回合：{int(last['episode'])}")
    print(
        f"最近回合：奖励 {float(last['reward']):.2f}；"
        f"平均车道中心偏移 {float(last['center_lane_deviation']):.3f} 米；"
        f"路标 {int(last['episode_start_waypoint_index'])} → "
        f"{int(last['current_waypoint_index'])}；"
        f"本回合推进 {float(last['distance_covered_source_metric']):.0f} 个路标点"
    )

    try:
        log_tail = 日志文件.read_text(encoding="utf-8", errors="replace")[-5000:]
        if "PAPER_PROTOCOL_TRAINING_TARGET_REACHED" in log_tail:
            print("状态：训练已达到目标，指标不会继续增长。")
    except OSError:
        pass

    print("\n同长度窗口对比（变化量 = 最近窗口均值 − 紧邻前一窗口均值）：")
    print("窗口   奖励：最近 / 前段 / 变化       偏移米：最近 / 前段 / 变化      推进路标：最近 / 前段 / 变化")
    for count in (10, 20, 50):
        if len(rows) < count * 2:
            print(f"{count:>2}回合  数据不足：需要 {count * 2} 回合，目前 {len(rows)} 回合")
            continue
        current, previous = rows[-count:], rows[-count * 2:-count]
        a = [均值(current, key) for key in 指标字段]
        b = [均值(previous, key) for key in 指标字段]
        print(
            f"{count:>2}回合  "
            f"{a[0]:>7.1f} / {b[0]:>7.1f} / {a[0]-b[0]:>+7.1f}    "
            f"{a[1]:>6.3f} / {b[1]:>6.3f} / {a[1]-b[1]:>+6.3f}    "
            f"{a[2]:>6.1f} / {b[2]:>6.1f} / {a[2]-b[2]:>+6.1f}"
        )

    recent = rows[-50:]
    print(f"\n最近 {len(recent)} 回合明细：")
    print("回合    累计步数    奖励      偏移(米)  起点→终点路标  推进路标  结束原因")
    for item in recent:
        print(
            f"{int(item['episode']):>4} {int(item['timestep']):>11,} "
            f"{float(item['reward']):>8.1f} "
            f"{float(item['center_lane_deviation']):>9.3f}  "
            f"{int(item['episode_start_waypoint_index']):>4}→"
            f"{int(item['current_waypoint_index']):<4} "
            f"{float(item['distance_covered_source_metric']):>8.0f}  "
            f"{item['termination_reason']}"
        )


if __name__ == "__main__":
    main()
