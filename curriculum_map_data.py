"""Shared geometry for the static, interactive and optional aerial maps."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent / "a0_modern" / "reproduction"
ROUTE = BASE / "routes" / "route-cycles.json"
PLAN = BASE / "curve_straight_curriculum_v1.json"


def load_map():
    raw = ROUTE.read_bytes()
    plan = json.loads(PLAN.read_bytes())
    if hashlib.sha256(raw).hexdigest() != plan["route_sha256"]:
        raise ValueError("Route and curriculum do not match")
    wps = json.loads(raw)["towns"]["Town07"]["cycle"]["waypoints"]
    if plan["stage_order"] != ["straight", "curve", "full"]:
        raise ValueError("Unexpected stage order")
    groups = [plan["straight_segments"], plan["curve_segments"]]
    for group in groups:
        for section in group:
            if not 0 <= section["start"] < section["end"] < len(wps):
                raise ValueError(section["name"])
    return wps, *groups


def segment_buttons(straights, curves):
    cards = []
    for label, rows, color, badge in (
        ("直道", straights, "#38bdf8", "cyan"),
        ("弯道", curves, "#fb923c", "orange"),
    ):
        buttons = []
        for row in rows:
            start, end = row["start"], row["end"]
            title = f"WP {start}–{end}"
            buttons.append(
                f'<button class="nav-btn" onclick="highlightSegment({start}, {end}, '
                f"'{color}', '{title}')\">"
                f'<span>{title}</span><span class="badge badge-{badge}">{label}</span></button>'
            )
        cards.append(f'<div class="card"><div class="card-title">{label}课程 · {len(rows)} 段</div>'
                     '<div class="btn-group">' + "\n".join(buttons) + '</div></div>')
    return "\n".join(cards) + (
        '<div class="card"><div class="card-title">全程训练 · WP 0 起步</div>'
        '<p>直道、弯道、全程按人工指令切换。按钮显示课程配置，部分区间重叠。'
        '地图只展示路线和训练区间。</p></div>'
    )
