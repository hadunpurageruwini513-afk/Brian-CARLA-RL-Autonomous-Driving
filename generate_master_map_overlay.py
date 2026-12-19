import json
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from curriculum_map_data import load_map, segment_buttons

# Optional local overlay using the background in upstream-reference.zip.
MAP_IMG_PATH = "info/figures/map_town7.png"
ALL_WPS_PATH = "town07_all_wps.json"
OUT_PNG = "图表/Town07_课程路线参考底图.png"
OUT_HTML = "图表/Town07_课程路线参考底图.html"
os.makedirs("图表", exist_ok=True)

img = Image.open(MAP_IMG_PATH).convert('RGBA')
W, H = img.size

route, straight_segs, curve_segs = load_map()
xs = np.array([p['x'] for p in route])
ys = np.array([p['y'] for p in route])
n_wps = len(route)

all_wps = json.load(open(ALL_WPS_PATH, encoding='utf-8'))
all_xs = np.array([p['x'] for p in all_wps])
all_ys = np.array([p['y'] for p in all_wps])

# Approximate background alignment
min_tx = -all_ys.max()
min_ty = all_xs.min()
sx = 6.3000
sy = 6.2700
ox = 132.50
oy = 105.00

def world_to_screen(x, y):
    u = sx * (-y - min_tx) + ox
    v = sy * (x - min_ty) + oy
    return float(u), float(v)

us = np.array([world_to_screen(x, y)[0] for x, y in zip(xs, ys)])
vs = np.array([world_to_screen(x, y)[1] for x, y in zip(xs, ys)])

# Create an overlay layer for clean drawing
overlay = Image.new('RGBA', (W, H), (0, 0, 0, 0))
draw = ImageDraw.Draw(overlay)

# Load fonts
try:
    font_large = ImageFont.truetype("msyhbd.ttc", 36)
    font_mid = ImageFont.truetype("msyhbd.ttc", 26)
    font_small = ImageFont.truetype("msyh.ttc", 20)
    font_bold = ImageFont.truetype("msyhbd.ttc", 22)
    font_banner = ImageFont.truetype("msyhbd.ttc", 44)
except Exception:
    font_large = ImageFont.load_default()
    font_mid = font_large
    font_small = font_large
    font_bold = font_large
    font_banner = font_large

# 1. Base route outline (dark shadow for road contrast)
for w, col in [(16, (0, 0, 0, 160)), (10, (100, 116, 139, 220))]:
    pts = list(zip(us, vs)) + [(us[0], vs[0])]
    draw.line(pts, fill=col, width=w)

# 2. Draw Straight Segments (Electric Cyan)
for segment in straight_segs:
    start_wp, end_wp = segment['start'], segment['end']
    pts = list(zip(us[start_wp:end_wp+1], vs[start_wp:end_wp+1]))
    draw.line(pts, fill=(56, 189, 248, 255), width=12)

# 3. Draw Curve Segments (Vibrant Orange)
for segment in curve_segs:
    start_wp, end_wp = segment['start'], segment['end']
    pts = list(zip(us[start_wp:end_wp+1], vs[start_wp:end_wp+1]))
    draw.line(pts, fill=(251, 146, 60, 255), width=14)

# 4. Reference at WP 270
pts_270 = list(zip(us[255:286], vs[255:286]))
draw.line(pts_270, fill=(239, 68, 68, 255), width=16)
p270_u, p270_v = us[270], vs[270]

# Draw pulsing marker at WP 270
draw.ellipse([p270_u-35, p270_v-35, p270_u+35, p270_v+35], fill=(239, 68, 68, 120))
draw.ellipse([p270_u-24, p270_v-24, p270_u+24, p270_v+24], fill=(255, 255, 255, 255))
draw.ellipse([p270_u-18, p270_v-18, p270_u+18, p270_v+18], fill=(220, 38, 38, 255))

# 5. Start Point: WP 0
p0_u, p0_v = us[0], vs[0]
draw.ellipse([p0_u-35, p0_v-35, p0_u+35, p0_v+35], fill=(34, 197, 94, 120))
draw.ellipse([p0_u-24, p0_v-24, p0_u+24, p0_v+24], fill=(255, 255, 255, 255))
draw.ellipse([p0_u-18, p0_v-18, p0_u+18, p0_v+18], fill=(22, 163, 74, 255))

# 6. Milestone dots every 100 waypoints
for ms in [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100]:
    mu, mv = us[ms], vs[ms]
    draw.ellipse([mu-10, mv-10, mu+10, mv+10], fill=(255, 255, 255, 240), outline=(15, 23, 42, 255), width=3)
    # Milestone badge
    draw.rectangle([mu+14, mv-14, mu+110, mv+14], fill=(15, 23, 42, 220), outline=(148, 163, 184, 255), width=2)
    draw.text((mu+22, mv-12), f"WP {ms}", font=font_small, fill=(241, 245, 249, 255))

# Annotations Callouts
# WP 270 Callout Box
callout_270 = [
    "课程参考点  WP 270",
    "• 橙色区间按弯道课程配置显示",
    "• 蓝色区间按直道课程配置显示",
    "• 颜色只表示课程类别"
]
bx, by = p270_u - 580, p270_v - 170
draw.rectangle([bx, by, bx+560, by+150], fill=(15, 23, 42, 230), outline=(239, 68, 68, 255), width=3)
draw.polygon([(p270_u-25, p270_v-10), (bx+560, by+100), (bx+560, by+130)], fill=(239, 68, 68, 240))
draw.text((bx+15, by+12), callout_270[0], font=font_mid, fill=(248, 113, 113, 255))
draw.text((bx+15, by+48), callout_270[1], font=font_small, fill=(255, 255, 255, 255))
draw.text((bx+15, by+78), callout_270[2], font=font_small, fill=(203, 213, 225, 255))
draw.text((bx+15, by+108), callout_270[3], font=font_small, fill=(125, 211, 252, 255))

# WP 0 Callout Box
callout_0 = [
    "★ 发车起点: WP 0",
    "• 全程 1,150 航点闭环循环起点",
    "• 路标索引从 0 开始"
]
bx0, by0 = p0_u - 30, p0_v + 45
draw.rectangle([bx0, by0, bx0+520, by0+110], fill=(15, 23, 42, 230), outline=(34, 197, 94, 255), width=3)
draw.polygon([(p0_u, p0_v+25), (bx0+40, by0), (bx0+70, by0)], fill=(34, 197, 94, 240))
draw.text((bx0+15, by0+10), callout_0[0], font=font_mid, fill=(74, 222, 128, 255))
draw.text((bx0+15, by0+46), callout_0[1], font=font_small, fill=(255, 255, 255, 255))
draw.text((bx0+15, by0+74), callout_0[2], font=font_small, fill=(203, 213, 225, 255))

# Top Banner Header
draw.rectangle([20, 20, W-20, 110], fill=(15, 23, 42, 235), outline=(56, 189, 248, 255), width=3)
draw.text((45, 32), "CARLA Town07 路线与课程区间", font=font_banner, fill=(248, 250, 252, 255))
draw.text((1520, 42), "1,150 个路标 · 底图为近似配准", font=font_mid, fill=(56, 189, 248, 255))

# Detailed Legend Box (Top Right)
lx, ly = W - 660, 130
draw.rectangle([lx, ly, W-30, ly+380], fill=(15, 23, 42, 235), outline=(100, 116, 139, 255), width=2)
draw.text((lx+20, ly+15), "图例与课程区间", font=font_mid, fill=(248, 250, 252, 255))

legend_items = [
    ((34, 197, 94), "发车起点 (WP 0)"),
    ((239, 68, 68), "弯道参考点 (WP 270)"),
    ((251, 146, 60), f"弯道课程 ({len(curve_segs)} 段，部分重叠)"),
    ((56, 189, 248), f"直道课程 ({len(straight_segs)} 段)"),
    ((100, 116, 139), "闭环常规道路拓扑 (1150 航点自然闭环)"),
    ((59, 130, 246), "上游底图自带蓝线"),
]

for idx, (col, txt) in enumerate(legend_items):
    iy = ly + 65 + idx * 48
    draw.rectangle([lx+20, iy+4, lx+60, iy+18], fill=col)
    draw.text((lx+75, iy), txt, font=font_small, fill=(226, 232, 240, 255))

draw.rectangle([lx+15, ly+340, W-45, ly+365], fill=(30, 41, 59, 255))
draw.text((lx+25, ly+342), "底图的原有蓝线与课程路线应分开阅读", font=font_small, fill=(226,232,240,255))

# Merge overlay onto base image
final_img = Image.alpha_composite(img, overlay).convert('RGB')
final_img.save(OUT_PNG, quality=95)
print(f"Generated master overlay PNG at: {OUT_PNG}")

# Now update the Interactive HTML with map_town7 as background!
waypoints_compact = [
    {
        "i": idx,
        "x": round(p["x"], 2),
        "y": round(p["y"], 2),
        "u": round(float(us[idx]), 1),
        "v": round(float(vs[idx]), 1),
        "yaw": round(p["yaw"], 1)
    }
    for idx, p in enumerate(route)
]

# Write standalone interactive HTML that uses map_town7.png as background SVG image
html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CARLA Town07 课程路标参考图</title>
    <style>
        :root {{
            --bg-primary: #0f172a;
            --bg-secondary: #1e293b;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --accent-green: #22c55e;
            --accent-red: #ef4444;
            --accent-orange: #fb923c;
            --accent-cyan: #38bdf8;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Microsoft YaHei", sans-serif; }}
        body {{ background: var(--bg-primary); color: var(--text-primary); display: flex; height: 100vh; overflow: hidden; }}

        #sidebar {{
            width: 420px;
            background: var(--bg-secondary);
            border-right: 1px solid #334155;
            display: flex;
            flex-direction: column;
            z-index: 10;
            box-shadow: 4px 0 16px rgba(0,0,0,0.4);
        }}
        #sidebar-header {{
            padding: 18px 20px;
            background: #090d16;
            border-bottom: 1px solid #334155;
        }}
        #sidebar-header h1 {{ font-size: 1.15rem; font-weight: 700; color: #38bdf8; }}
        #sidebar-header p {{ font-size: 0.8rem; color: var(--text-secondary); margin-top: 5px; }}

        #sidebar-content {{
            flex: 1;
            overflow-y: auto;
            padding: 15px;
            display: flex;
            flex-direction: column;
            gap: 14px;
        }}
        .card {{
            background: rgba(30, 41, 59, 0.7);
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 12px;
        }}
        .card-title {{
            font-size: 0.88rem;
            font-weight: 600;
            color: #cbd5e1;
            margin-bottom: 8px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}
        .btn-group {{ display: flex; flex-direction: column; gap: 6px; }}
        .nav-btn {{
            background: #1e293b;
            border: 1px solid #475569;
            color: var(--text-primary);
            padding: 8px 12px;
            border-radius: 6px;
            cursor: pointer;
            font-size: 0.82rem;
            text-align: left;
            transition: all 0.2s ease;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .nav-btn:hover {{ background: #334155; border-color: #38bdf8; transform: translateX(2px); }}
        .nav-btn.active {{ border-color: #38bdf8; background: #0369a1; color: #ffffff; font-weight: 600; }}

        .badge {{ font-size: 0.7rem; padding: 2px 6px; border-radius: 4px; font-weight: bold; }}
        .badge-red {{ background: #7f1d1d; color: #fca5a5; }}
        .badge-orange {{ background: #7c2d12; color: #fdba74; }}
        .badge-cyan {{ background: #0c4a6e; color: #7dd3fc; }}
        .badge-green {{ background: #14532d; color: #86efac; }}

        #map-container {{
            flex: 1;
            position: relative;
            background: #020617;
            overflow: hidden;
            cursor: grab;
        }}
        #map-container:active {{ cursor: grabbing; }}
        svg {{ width: 100%; height: 100%; user-select: none; }}

        #tooltip {{
            position: absolute;
            display: none;
            background: rgba(15, 23, 42, 0.95);
            border: 1px solid #38bdf8;
            border-radius: 6px;
            padding: 8px 12px;
            font-size: 0.8rem;
            pointer-events: none;
            z-index: 100;
            box-shadow: 0 4px 12px rgba(0,0,0,0.5);
            backdrop-filter: blur(4px);
        }}
        #controls {{
            position: absolute;
            bottom: 20px;
            right: 20px;
            background: rgba(30, 41, 59, 0.85);
            border: 1px solid #475569;
            border-radius: 8px;
            padding: 6px;
            display: flex;
            flex-direction: column;
            gap: 6px;
            backdrop-filter: blur(4px);
        }}
        .ctrl-btn {{
            background: #334155;
            border: 1px solid #64748b;
            color: #f8fafc;
            width: 36px;
            height: 36px;
            border-radius: 6px;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.2rem;
            font-weight: bold;
        }}
        .ctrl-btn:hover {{ background: #475569; border-color: #38bdf8; }}
    </style>
</head>
<body>
    <div id="sidebar">
        <div id="sidebar-header">
            <h1>🛰️ Town07 课程地图</h1>
            <p>1,150 航点 · 上游项目底图 · 近似配准</p>
        </div>
        <div id="sidebar-content">
            <div class="card" style="background:#0f172a; border-color:#38bdf8;">
                <div class="card-title" style="color:#38bdf8;">🔍 为什么与原仓库底图有差异？</div>
                <p style="font-size:0.78rem; line-height:1.5; color:#cbd5e1;">
                    底图蓝线来自上游示意图。当前路线按 route-cycles.json 绘制，图层只供参考。
                </p>
            </div>

            <div class="card">
                <div class="card-title">📌 关键节点</div>
                <div class="btn-group">
                    <button class="nav-btn" onclick="focusWP(0)">
                        <span>🚩 发车起点 (WP 0)</span>
                        <span class="badge badge-green">起点</span>
                    </button>
                    <button class="nav-btn" onclick="focusWP(270)">
                        <span>弯道参考点 (WP 270)</span>
                        <span class="badge badge-red">弯道</span>
                    </button>
                </div>
            </div>

            {segment_buttons(straight_segs, curve_segs)}
        </div>
    </div>

    <div id="map-container">
        <svg id="map-svg" viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMid meet">
            <g id="viewport">
                <!-- Upstream map background -->
                <image href="../info/figures/map_town7.png" width="{W}" height="{H}" />
                <!-- Base route line -->
                <path id="base-route" fill="none" stroke="#64748b" stroke-width="8" stroke-linecap="round" stroke-linejoin="round" opacity="0.8" />
                <!-- Highlight line -->
                <path id="highlight-route" fill="none" stroke="#fb923c" stroke-width="14" stroke-linecap="round" stroke-linejoin="round" style="display:none;" />
                <!-- Waypoints -->
                <g id="waypoint-layer"></g>
                <!-- Annotations -->
                <g id="annotations"></g>
            </g>
        </svg>

        <div id="tooltip"></div>

        <div id="controls">
            <button class="ctrl-btn" onclick="zoom(1.25)">+</button>
            <button class="ctrl-btn" onclick="zoom(0.8)">-</button>
            <button class="ctrl-btn" onclick="resetView()">⟲</button>
        </div>
    </div>

    <script>
        const waypoints = {json.dumps(waypoints_compact)};
        const imgW = {W};
        const imgH = {H};

        let viewBox = {{ x: 0, y: 0, w: imgW, h: imgH }};
        let isDragging = false;
        let startX, startY;

        const svg = document.getElementById('map-svg');
        const baseRoute = document.getElementById('base-route');
        const highlightRoute = document.getElementById('highlight-route');
        const waypointLayer = document.getElementById('waypoint-layer');
        const annotations = document.getElementById('annotations');
        const tooltip = document.getElementById('tooltip');

        function updateViewBox() {{
            svg.setAttribute('viewBox', `${{viewBox.x}} ${{viewBox.y}} ${{viewBox.w}} ${{viewBox.h}}`);
        }}

        function initMap() {{
            let d = "";
            waypoints.forEach((p, idx) => {{
                if (idx === 0) d += `M ${{p.u}} ${{p.v}} `;
                else d += `L ${{p.u}} ${{p.v}} `;
            }});
            d += "Z";
            baseRoute.setAttribute("d", d);

            // Start WP 0
            const p0 = waypoints[0];
            const c0 = document.createElementNS("http://www.w3.org/2000/svg", "circle");
            c0.setAttribute("cx", p0.u);
            c0.setAttribute("cy", p0.v);
            c0.setAttribute("r", "20");
            c0.setAttribute("fill", "#22c55e");
            c0.setAttribute("stroke", "#ffffff");
            c0.setAttribute("stroke-width", "4");
            annotations.appendChild(c0);

            // WP 270
            const p270 = waypoints[270];
            const c270 = document.createElementNS("http://www.w3.org/2000/svg", "circle");
            c270.setAttribute("cx", p270.u);
            c270.setAttribute("cy", p270.v);
            c270.setAttribute("r", "22");
            c270.setAttribute("fill", "#ef4444");
            c270.setAttribute("stroke", "#ffffff");
            c270.setAttribute("stroke-width", "4");
            annotations.appendChild(c270);

            // Milestones
            for (let i = 100; i < waypoints.length; i += 100) {{
                const pt = waypoints[i];
                const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
                c.setAttribute("cx", pt.u);
                c.setAttribute("cy", pt.v);
                c.setAttribute("r", "10");
                c.setAttribute("fill", "#ffffff");
                c.setAttribute("stroke", "#0f172a");
                c.setAttribute("stroke-width", "3");
                waypointLayer.appendChild(c);
            }}

            updateViewBox();
        }}

        function highlightSegment(startWp, endWp, color, label) {{
            let d = "";
            for (let i = startWp; i <= endWp; i++) {{
                const pt = waypoints[i];
                if (i === startWp) d += `M ${{pt.u}} ${{pt.v}} `;
                else d += `L ${{pt.u}} ${{pt.v}} `;
            }}
            highlightRoute.setAttribute("d", d);
            highlightRoute.setAttribute("stroke", color);
            highlightRoute.style.display = "block";

            const mid = waypoints[Math.floor((startWp + endWp) / 2)];
            panTo(mid.u, mid.v, 800);
        }}

        function focusWP(idx) {{
            const p = waypoints[idx];
            highlightSegment(Math.max(0, idx - 15), Math.min(waypoints.length - 1, idx + 15),
                             idx === 0 ? "#22c55e" : "#ef4444", `WP ${{idx}}`);
            panTo(p.u, p.v, 700);
        }}

        function panTo(cx, cy, targetW) {{
            viewBox.w = targetW;
            viewBox.h = targetW * (imgH / imgW);
            viewBox.x = Math.max(0, Math.min(imgW - viewBox.w, cx - viewBox.w / 2));
            viewBox.y = Math.max(0, Math.min(imgH - viewBox.h, cy - viewBox.h / 2));
            updateViewBox();
        }}

        function zoom(factor) {{
            const newW = viewBox.w * factor;
            const newH = viewBox.h * factor;
            if (newW > 300 && newW < imgW * 1.5) {{
                viewBox.x += (viewBox.w - newW) / 2;
                viewBox.y += (viewBox.h - newH) / 2;
                viewBox.w = newW;
                viewBox.h = newH;
                updateViewBox();
            }}
        }}

        function resetView() {{
            viewBox = {{ x: 0, y: 0, w: imgW, h: imgH }};
            highlightRoute.style.display = "none";
            updateViewBox();
        }}

        // Mouse Drag & Tooltip
        const container = document.getElementById('map-container');
        container.addEventListener('mousedown', (e) => {{
            isDragging = true;
            startX = e.clientX;
            startY = e.clientY;
        }});

        window.addEventListener('mousemove', (e) => {{
            if (isDragging) {{
                const dx = (e.clientX - startX) * (viewBox.w / container.clientWidth);
                const dy = (e.clientY - startY) * (viewBox.h / container.clientHeight);
                viewBox.x -= dx;
                viewBox.y -= dy;
                startX = e.clientX;
                startY = e.clientY;
                updateViewBox();
            }} else {{
                // Tooltip
                const rect = svg.getBoundingClientRect();
                const screenX = e.clientX - rect.left;
                const screenY = e.clientY - rect.top;
                const svgX = viewBox.x + (screenX / rect.width) * viewBox.w;
                const svgY = viewBox.y + (screenY / rect.height) * viewBox.h;

                let nearest = null;
                let minDist = 1e9;
                for (let i = 0; i < waypoints.length; i += 2) {{
                    const d = Math.hypot(waypoints[i].u - svgX, waypoints[i].v - svgY);
                    if (d < minDist) {{
                        minDist = d;
                        nearest = waypoints[i];
                    }}
                }}

                if (nearest && minDist < 35 * (viewBox.w / imgW)) {{
                    tooltip.style.display = 'block';
                    tooltip.style.left = (e.clientX + 15) + 'px';
                    tooltip.style.top = (e.clientY + 15) + 'px';
                    tooltip.innerHTML = `
                        <div style="font-weight:bold; color:#38bdf8; margin-bottom:2px;">航点 Waypoint #${{nearest.i}}</div>
                        <div>CARLA X: <b>${{nearest.x}}m</b>, Y: <b>${{nearest.y}}m</b></div>
                        <div>航向角 (Yaw): <b>${{nearest.yaw}}°</b></div>
                    `;
                }} else {{
                    tooltip.style.display = 'none';
                }}
            }}
        }});

        window.addEventListener('mouseup', () => {{ isDragging = false; }});
        container.addEventListener('wheel', (e) => {{
            e.preventDefault();
            zoom(e.deltaY < 0 ? 0.85 : 1.15);
        }});

        initMap();
    </script>
</body>
</html>
"""

with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"Generated master interactive HTML at: {OUT_HTML}")
