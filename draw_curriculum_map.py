"""Render the course plan from its route. No driving outcomes are inferred."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from curriculum_map_data import load_map

INK = "#11283d"
SUB = "#45617a"
BLUE = "#116a99"
ORANGE = "#b34a1f"
GREEN = "#006958"
OUTPUT = Path(__file__).resolve().parent / "图表" / "Town07_课程路标地图全景标注图"


def draw():
    wps, straight, curve = load_map()
    # Rotate the world coordinates by 90 degrees and orient the vertical
    # axis like the optional aerial reference. Both axes use the same scale.
    u, v = [-p["y"] for p in wps], [-p["x"] for p in wps]
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
        "svg.hashsalt": "town07-curriculum",
        "axes.unicode_minus": False,
    })
    fig = plt.figure(figsize=(13.6, 6.55), facecolor="#f6f9fc")
    ax = fig.add_axes([.035, .145, .55, .66])
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(.046, .885, "Town07   /   课程路线", size=20, weight="bold", color=INK)
    fig.text(.046, .823, f"{len(wps):,} 个路标  ·  单圈闭环  ·  WP 表示路标索引", size=11, color=SUB)
    ax.plot(u + [u[0]], v + [v[0]], color="#a5b5c3", lw=4)
    for segments, color in [(curve, ORANGE), (straight, BLUE)]:
        for seg in segments:
            span = slice(seg["start"], seg["end"] + 1)
            ax.plot(u[span], v[span], lw=4, color=color, solid_capstyle="round")
    for i, x, y, color in [(0, -40, -22, GREEN), (270, -86, -13, ORANGE),
                           (300, -40, 16, BLUE), (475, -30, 16, BLUE)]:
        ax.scatter(u[i], v[i], s=94, c=color, edgecolors="white", linewidths=1.6, zorder=5)
        ax.annotate(f"WP {i}", (u[i], v[i]), xytext=(x, y), textcoords="offset points",
                    color=color, fontsize=10, weight="bold",
                    bbox={"boxstyle": "round,pad=.22", "fc": "#f6f9fc", "ec": "none"},
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 1.1})
    ax.margins(.06, .10)
    fig.add_artist(Line2D([.61, .61], [.105, .90], transform=fig.transFigure, color="#cfdbe4"))
    fig.text(.65, .885, "分段训练计划", size=17, weight="bold", color=INK)
    for y, label, rows, color in [(.768, "直道", straight, BLUE), (.560, "弯道", curve, ORANGE)]:
        fig.text(.65, y, f"{label}   /   {len(rows)} 段", size=13, weight="bold", color=color)
        for i, row in enumerate(rows):
            fig.text(.65 + (i % 3)*.11, y - .061 - (i//3)*.052,
                     f"{row['start']}–{row['end']}", size=10, color=INK)
    fig.text(.65, .181, "全程   /   从 WP 0 出发", size=13, color=GREEN, weight="bold")
    fig.text(.65, .115, "切换阶段由操作者决定。部分课程区间重叠。", size=10, color=SUB)
    fig.text(.046, .064, "标色显示配置中的训练区间，灰色为其余路线。图中不含车辆实测轨迹。", size=10, color=SUB)
    OUTPUT.parent.mkdir(exist_ok=True)
    svg = OUTPUT.with_suffix(".svg")
    fig.savefig(svg, metadata={"Date": None})
    svg.write_bytes(("\n".join(line.rstrip() for line in svg.read_text(encoding="utf8").splitlines()) + "\n").encode("utf8"))
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    draw()
