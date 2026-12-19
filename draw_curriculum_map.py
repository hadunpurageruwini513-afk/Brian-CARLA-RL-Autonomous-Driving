import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Configure font
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

ROUTE_FILE = "a0_modern/reproduction/routes/route-cycles.json"
CURRICULUM_FILE = "a0_modern_ppo_curve_straight_20261008_v1/reproduction/curve_straight_curriculum_v1.json"
if not os.path.exists(CURRICULUM_FILE):
    # Try finding in workspace or remote snapshot
    alt_files = [
        "a0_modern/reproduction/curve_straight_curriculum_v1.json",
        "curve_straight_curriculum_v1.json"
    ]
    for af in alt_files:
        if os.path.exists(af):
            CURRICULUM_FILE = af
            break

# Load Route
route_data = json.load(open(ROUTE_FILE, encoding='utf-8'))
wps = route_data['towns']['Town07']['cycle']['waypoints']
xs = np.array([p['x'] for p in wps])
ys = np.array([p['y'] for p in wps])
n_wps = len(wps)

# Curriculum Segments Definitions
curve_segs = [
    ("bottleneck_440_530", 440, 530, "S弯过渡攻坚区"),
    ("curve_640", 600, 665, "640弯道"),
    ("curve_857", 820, 875, "857急弯"),
    ("curve_914", 885, 935, "914弯道"),
    ("curve_1010", 980, 1030, "1010转弯"),
    ("curve_1070", 1040, 1090, "1070转弯"),
    ("curve_1137", 1100, 1145, "回环收尾弯"),
]

straight_segs = [
    ("straight_280", 280, 480, "长直道一 (已满额通关)"),
    ("straight_740", 740, 840, "中段直道 (已满额通关)"),
    ("straight_930", 930, 1000, "后段直道 (已满额通关)"),
    ("straight_1020", 1020, 1055, "终点直道 (已满额通关)"),
]

fig, ax = plt.subplots(figsize=(15, 14), dpi=200)
fig.patch.set_facecolor('#0f172a')  # Dark slate background
ax.set_facecolor('#1e293b')

# 1. Base Track (All 1150 waypoints)
ax.plot(xs, ys, color='#475569', linewidth=4, alpha=0.6, zorder=1, label="Town07 循环主道路 (全长 1150 WPs)")
ax.plot(np.append(xs, xs[0]), np.append(ys, ys[0]), color='#64748b', linestyle='--', linewidth=1.5, alpha=0.4, zorder=1)

# 2. Straight Consolidation Segments (Cyan Blue)
for name, start_wp, end_wp, desc in straight_segs:
    idx_range = np.arange(start_wp, min(end_wp + 1, n_wps))
    ax.plot(xs[idx_range], ys[idx_range], color='#38bdf8', linewidth=6.5, alpha=0.9, zorder=3)
    # Add label at midpoint
    mid_idx = (start_wp + end_wp) // 2
    ax.annotate(f"{desc}\n[WP {start_wp}-{end_wp}]", (xs[mid_idx], ys[mid_idx]),
                textcoords="offset points", xytext=(15, -15),
                fontsize=8.5, color='#e0f2fe', fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.2", fc="#0369a1", ec="#38bdf8", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1), zorder=6)

# 3. Curve Segments (Vibrant Orange / Amber)
for name, start_wp, end_wp, desc in curve_segs:
    idx_range = np.arange(start_wp, min(end_wp + 1, n_wps))
    ax.plot(xs[idx_range], ys[idx_range], color='#fb923c', linewidth=7.5, alpha=0.95, zorder=4)
    mid_idx = (start_wp + end_wp) // 2
    ax.annotate(f"{desc}\n[WP {start_wp}-{end_wp}]", (xs[mid_idx], ys[mid_idx]),
                textcoords="offset points", xytext=(-20, 20),
                fontsize=8.5, color='#fff7ed', fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.2", fc="#c2410c", ec="#fb923c", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color="#fb923c", lw=1), zorder=6)

# 4. Critical Bottleneck: WP 270 (Sharp 90-degree curve)
wp270_x, wp270_y = xs[270], ys[270]
ax.plot(xs[255:275], ys[255:275], color='#ef4444', linewidth=9.0, alpha=0.95, zorder=5)
ax.scatter([wp270_x], [wp270_y], color='#ff0055', s=220, edgecolors='#ffffff', linewidths=2.5, zorder=7)
ax.annotate(
    "★ 核心天险瓶颈: WP 270\n[WP 265~275 极限急弯]\n纯PPO全部受阻于此(WP 266~269)\n分支B双流成功穿透此弯！",
    (wp270_x, wp270_y),
    textcoords="offset points", xytext=(35, -50),
    fontsize=10.5, color='#ffffff', fontweight='heavy',
    bbox=dict(boxstyle="round4,pad=0.5", fc="#b91c1c", ec="#f87171", lw=2, alpha=0.95),
    arrowprops=dict(arrowstyle="fancy", color="#ef4444", lw=2, connectionstyle="arc3,rad=-0.2"),
    zorder=8
)

# 5. Start Point: WP 0
wp0_x, wp0_y = xs[0], ys[0]
ax.scatter([wp0_x], [wp0_y], color='#22c55e', s=260, marker='o', edgecolors='#ffffff', linewidths=2.5, zorder=7)
ax.annotate(
    "🚩 起跑点: WP 0\n(全路线循环起点)",
    (wp0_x, wp0_y),
    textcoords="offset points", xytext=(-80, 25),
    fontsize=11, color='#ffffff', fontweight='bold',
    bbox=dict(boxstyle="round,pad=0.4", fc="#15803d", ec="#4ade80", lw=2, alpha=0.95),
    arrowprops=dict(arrowstyle="->", color="#4ade80", lw=2),
    zorder=8
)

# 6. Waypoint markers every 100 points
milestones = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100]
for ms in milestones:
    if ms < n_wps:
        mx, my = xs[ms], ys[ms]
        ax.scatter([mx], [my], color='#94a3b8', s=45, zorder=5)
        ax.text(mx, my + 4, f"WP {ms}", fontsize=7.5, color='#cbd5e1', ha='center', va='bottom', zorder=5)

# Direction arrows along track
arrow_wps = [50, 180, 350, 550, 720, 860, 960, 1080]
for aw in arrow_wps:
    dx = xs[(aw + 3) % n_wps] - xs[aw]
    dy = ys[(aw + 3) % n_wps] - ys[aw]
    ax.annotate("", xy=(xs[aw] + dx, ys[aw] + dy), xytext=(xs[aw], ys[aw]),
                arrowprops=dict(arrowstyle="-|>", color="#94a3b8", lw=2, mutation_scale=15), zorder=2)

# Styling & Titles
ax.set_title("CARLA Town07 强化学习自动驾驶课程路标全景分布图\n(Town07 Closed-Loop Route & Curriculum Segments Map)",
             fontsize=17, fontweight='bold', color='#f8fafc', pad=20)
ax.set_xlabel("CARLA X 坐标 (米)", fontsize=12, color='#94a3b8', labelpad=10)
ax.set_ylabel("CARLA Y 坐标 (米)", fontsize=12, color='#94a3b8', labelpad=10)
ax.tick_params(colors='#64748b')
ax.grid(True, linestyle=':', alpha=0.25, color='#475569')

# Custom Legend
legend_patches = [
    mpatches.Patch(color='#22c55e', label='起点发车点 (WP 0)'),
    mpatches.Patch(color='#ef4444', label='核心天险瓶颈 (WP 265~275 出界急弯)'),
    mpatches.Patch(color='#fb923c', label='高难度弯道课程攻坚段 (Curve Segments)'),
    mpatches.Patch(color='#38bdf8', label='长直道整合巩固段 (Straight Segments)'),
    mpatches.Patch(color='#475569', label='常规闭环过渡道路 (1150 WPs)'),
]
ax.legend(handles=legend_patches, loc='upper right', framealpha=0.9,
          facecolor='#0f172a', edgecolor='#334155', fontsize=10, labelcolor='#f1f5f9')

plt.tight_layout()
os.makedirs("图表", exist_ok=True)
out_png = "图表/Town07_课程路标地图全景标注图.png"
out_svg = "图表/Town07_课程路标地图全景标注图.svg"
plt.savefig(out_png, dpi=300, facecolor=fig.get_facecolor(), bbox_inches='tight')
plt.savefig(out_svg, facecolor=fig.get_facecolor(), bbox_inches='tight')
plt.close()

print(f"PNG exported to: {out_png}")
print(f"SVG exported to: {out_svg}")
