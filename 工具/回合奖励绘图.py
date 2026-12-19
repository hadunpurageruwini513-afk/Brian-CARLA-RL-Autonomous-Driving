"""从 Auto2 的回合指标生成奖励曲线，无需额外绘图库。"""

import argparse
import json
import math
from datetime import datetime
from html import escape
from pathlib import Path


DEFAULT_RUN = Path("/root/autodl-tmp/carla-thesis/runs/ppo_curve_straight_seed0_432747_v1")
DEFAULT_OUT = Path("/root/autodl-tmp/carla-thesis/图表")
WINDOW = 20


def fmt(value):
    return f"{value:.1f}"


def points(values, x_fn, y_fn):
    return " ".join(f"{x_fn(i):.2f},{y_fn(v):.2f}" for i, v in enumerate(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--label", default="城镇七当前基线训练")
    parser.add_argument("--output-prefix", default="城镇七_当前基线训练")
    args = parser.parse_args()
    source = args.run_dir / "episode_metrics.json"
    rows = json.loads(source.read_text(encoding="utf-8"))
    data = [(int(r["episode"]), float(r["reward"])) for r in rows]
    if not data or any(not math.isfinite(reward) for _, reward in data):
        raise ValueError("No finite episode rewards available")

    episodes, rewards = zip(*data)
    rolling = [
        sum(rewards[max(0, i - WINDOW + 1):i + 1])
        / min(WINDOW, i + 1)
        for i in range(len(rewards))
    ]
    width, height = 1200, 690
    left, right, top, bottom = 105, 48, 90, 105
    plot_w, plot_h = width - left - right, height - top - bottom
    lo = min(0.0, min(rewards), min(rolling))
    hi = max(max(rewards), max(rolling))
    if hi == lo:
        hi = lo + 1.0
    pad = (hi - lo) * 0.08
    y_min, y_max = lo - pad, hi + pad
    x_min, x_max = min(episodes), max(episodes)

    def x_at(i):
        return left + (episodes[i] - x_min) / max(1, x_max - x_min) * plot_w

    def y_at(value):
        return top + (y_max - value) / (y_max - y_min) * plot_h

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif" fill="#202a35">',
        f'<text x="105" y="42" font-size="23" font-weight="bold">{escape(args.label)}：回合数与奖励</text>',
        f'<text x="105" y="68" font-size="13" fill="#637282">数据快照：{escape(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))} · 已完成 {len(rows)} 回合 · 最后累计仿真步数 {int(rows[-1]["timestep"]):,}</text>',
    ]
    for tick in range(6):
        value = y_min + (y_max - y_min) * tick / 5
        y = y_at(value)
        svg += [
            f'<line x1="{left}" x2="{width-right}" y1="{y:.2f}" y2="{y:.2f}" stroke="#e5eaf0"/>',
            f'<text x="{left-12}" y="{y+4:.2f}" text-anchor="end" font-size="12" fill="#657384">{fmt(value)}</text>',
        ]
    for tick in range(6):
        episode = x_min + (x_max - x_min) * tick / 5
        x = left + plot_w * tick / 5
        svg += [
            f'<line x1="{x:.2f}" x2="{x:.2f}" y1="{height-bottom}" y2="{height-bottom+5}" stroke="#536474"/>',
            f'<text x="{x:.2f}" y="{height-bottom+25}" text-anchor="middle" font-size="12" fill="#657384">{episode:.0f}</text>',
        ]
    svg += [
        f'<line x1="{left}" x2="{width-right}" y1="{height-bottom}" y2="{height-bottom}" stroke="#536474"/>',
        f'<line x1="{left}" x2="{left}" y1="{top}" y2="{height-bottom}" stroke="#536474"/>',
        f'<polyline points="{points(rewards, x_at, y_at)}" fill="none" stroke="#a9b8c9" stroke-width="1.25"/>',
        f'<polyline points="{points(rolling, x_at, y_at)}" fill="none" stroke="#0072b2" stroke-width="3"/>',
        f'<circle cx="{x_at(len(rows)-1):.2f}" cy="{y_at(rewards[-1]):.2f}" r="4" fill="#a9b8c9"/>',
        f'<text x="{left+plot_w/2:.2f}" y="{height-35}" text-anchor="middle" font-size="15">已完成回合数</text>',
        f'<text x="28" y="{top+plot_h/2:.2f}" transform="rotate(-90 28 {top+plot_h/2:.2f})" text-anchor="middle" font-size="15">单回合奖励</text>',
        f'<line x1="{width-345}" x2="{width-310}" y1="100" y2="100" stroke="#a9b8c9" stroke-width="2"/>',
        f'<text x="{width-300}" y="105" font-size="13">每回合原始奖励</text>',
        f'<line x1="{width-345}" x2="{width-310}" y1="123" y2="123" stroke="#0072b2" stroke-width="3"/>',
        f'<text x="{width-300}" y="128" font-size="13">近20回合滑动均值</text>',
        f'<text x="{width-48}" y="{height-16}" text-anchor="end" font-size="11" fill="#657384">仅为训练过程图，不代表独立评测结论</text>',
        '</g></svg>',
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figure = args.out_dir / f"{args.output_prefix}_回合奖励图.svg"
    snapshot = args.out_dir / f"{args.output_prefix}_绘图数据快照.json"
    figure.write_text("\n".join(svg), encoding="utf-8")
    snapshot.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"figure={figure}\nsource={snapshot}\nepisodes={len(rows)}\ntimestep={rows[-1]['timestep']}")


if __name__ == "__main__":
    main()
