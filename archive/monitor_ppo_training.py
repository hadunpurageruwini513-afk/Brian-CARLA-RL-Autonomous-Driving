import subprocess
import json
import time
import os
import sys
import argparse
from datetime import datetime

# Windows console UTF-8 setup
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

REMOTE_DIR = "/root/autodl-tmp/carla-thesis/runs/ppo_curve_straight_seed0_432747_v1"
TOTAL_TIMESTEPS = 432747

def run_ssh(cmd, timeout=20):
    full_cmd = ["ssh", "-o", "ConnectTimeout=8", "-n", "Auto2", cmd]
    try:
        res = subprocess.run(full_cmd, capture_output=True, text=True, timeout=timeout)
        return res.stdout.strip(), res.returncode
    except Exception as e:
        return str(e), -1

def get_remote_metrics():
    # 1. Check process
    ps_cmd = "ps aux | grep train_ppo_curve_straight | grep -v grep | awk '{print $2, $3, $4, $10}'"
    ps_out, _ = run_ssh(ps_cmd)
    
    # 2. Check GPU
    gpu_cmd = "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits"
    gpu_out, _ = run_ssh(gpu_cmd)

    # 3. Read episode_metrics.json (last 60 items)
    script = (
        "python3 -c \""
        "import json, os, sys; "
        "p = '/root/autodl-tmp/carla-thesis/runs/ppo_curve_straight_seed0_432747_v1/episode_metrics.json'; "
        "d = json.load(open(p)) if os.path.exists(p) else []; "
        "print(json.dumps({'total_count': len(d), 'recent': d[-60:]}))"
        "\""
    )
    json_out, code = run_ssh(script)
    metrics_data = {}
    if code == 0 and json_out:
        try:
            metrics_data = json.loads(json_out)
        except Exception:
            pass

    # 4. Check best.pt and latest.pt
    ls_cmd = "ls -l --time-style='+%Y-%m-%d %H:%M:%S' /root/autodl-tmp/carla-thesis/runs/ppo_curve_straight_seed0_432747_v1/*.pt 2>/dev/null | awk '{print $6, $7, $8}'"
    ls_out, _ = run_ssh(ls_cmd)

    return {
        "ps": ps_out,
        "gpu": gpu_out,
        "metrics": metrics_data,
        "weights": ls_out,
    }

def print_report():
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{'='*75}")
    print(f"  CARLA Town07 PPO 实验第 1 组训练监测报告  [{now_str}]")
    print(f"{'='*75}")

    data = get_remote_metrics()
    
    # 进程状态
    ps_info = data.get("ps", "")
    if ps_info:
        parts = ps_info.split()
        pid = parts[0] if len(parts) > 0 else "N/A"
        cpu_usage = parts[1] + "%" if len(parts) > 1 else "N/A"
        print(f"► 进程与硬件: [ACTIVE] PID: {pid} | CPU: {cpu_usage}")
    else:
        print(f"► 进程与硬件: [WARNING] 未检测到进程！")

    gpu_info = data.get("gpu", "")
    if gpu_info:
        g_parts = [x.strip() for x in gpu_info.split(",")]
        if len(g_parts) >= 3:
            print(f"► GPU 资源负载: GPU利用率 {g_parts[0]}% | 显存占用: {g_parts[1]} MB / {g_parts[2]} MB")

    m = data.get("metrics", {})
    all_recent = m.get("recent", [])
    total_episodes = m.get("total_count", 0)

    if not all_recent:
        print("► 暂未读取到 metrics 数据。\n")
        return

    current = all_recent[-1]
    recent = all_recent[-10:]
    print(f"累计记录 {total_episodes} 条，最新回合 {current.get('episode', '缺失')}")
    ts = current.get("timestep")
    if ts is not None:
        print(f"累计仿真步数 {ts:,} / {TOTAL_TIMESTEPS:,}，预算进度 {ts/TOTAL_TIMESTEPS:.2%}")
    else:
        print("累计仿真步数缺失")

    for field, label in (("reward", "奖励"), ("center_lane_deviation", "车道中心偏移 m")):
        values = [r[field] for r in recent if r.get(field) is not None]
        if values:
            print(f"近 {len(recent)} 回合平均{label} {sum(values)/len(values):.4f}，有效 {len(values)} 条")
        else:
            print(f"近 {len(recent)} 回合{label}缺失")

    start0 = [r["current_waypoint_index"] for r in all_recent
              if r.get("episode_start_waypoint_index") == 0
              and r.get("current_waypoint_index") is not None]
    print(f"近 {len(all_recent)} 条记录从 WP 0 起步的最高终点 " +
          (f"WP {max(start0)}" if start0 else "无记录"))
    from collections import Counter, defaultdict
    reasons = Counter(r.get("termination_reason") or "缺失" for r in recent)
    print(f"近 {len(recent)} 回合终止原因 {dict(reasons)}")
    segments = defaultdict(Counter)
    for row in all_recent:
        start, end = row.get("episode_start_waypoint_index"), row.get("curriculum_segment_end")
        if start is not None and end is not None:
            segments[start, end][row.get("termination_reason") or "缺失"] += 1
    if not segments:
        print("没有同时记录课程起点和目标的回合")
    for (start, end), counts in sorted(segments.items()):
        print(f"WP {start}–{end} 共 {sum(counts.values())} 回合，"
              f"达到分段目标 {counts['curriculum_segment_complete']} 次，"
              f"出界 {counts['offroad']} 次，终止原因缺失 {counts['缺失']} 次")
    print("=" * 75, flush=True)


def main():
    parser = argparse.ArgumentParser(description="CARLA Town07 PPO Training Monitor")
    parser.add_argument("--interval", type=int, default=300, help="Check interval in seconds (default: 300)")
    parser.add_argument("--once", action="store_true", help="Run detection once and exit")
    args = parser.parse_args()

    if args.once:
        print_report()
        return

    print(f"启动 CARLA Town07 PPO 自动巡检脚本 (周期: {args.interval} 秒)...", flush=True)
    try:
        while True:
            print_report()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("用户手动停止监测脚本。")

if __name__ == "__main__":
    main()
