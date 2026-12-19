import json
import os

ROUTE_FILE = "a0_modern/reproduction/routes/route-cycles.json"
OUTPUT_HTML = "图表/Town07_课程路标交互式地图.html"

with open(ROUTE_FILE, "r", encoding="utf-8") as f:
    route_data = json.load(f)

wps = route_data["towns"]["Town07"]["cycle"]["waypoints"]
waypoints_compact = [
    {
        "i": idx,
        "x": round(p["x"], 2),
        "y": round(p["y"], 2),
        "z": round(p["z"], 2),
        "yaw": round(p["yaw"], 1)
    }
    for idx, p in enumerate(wps)
]

html_template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CARLA Town07 课程路标全景交互式地图</title>
    <style>
        :root {
            --bg-primary: #0f172a;
            --bg-secondary: #1e293b;
            --bg-card: #334155;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --accent-green: #22c55e;
            --accent-red: #ef4444;
            --accent-orange: #fb923c;
            --accent-cyan: #38bdf8;
            --accent-purple: #c084fc;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Microsoft YaHei", sans-serif; }
        body { background: var(--bg-primary); color: var(--text-primary); display: flex; height: 100vh; overflow: hidden; }
        
        /* Sidebar */
        #sidebar {
            width: 380px;
            background: var(--bg-secondary);
            border-right: 1px solid #334155;
            display: flex;
            flex-direction: column;
            z-index: 10;
            box-shadow: 4px 0 16px rgba(0,0,0,0.4);
        }
        #sidebar-header {
            padding: 18px 20px;
            background: #090d16;
            border-bottom: 1px solid #334155;
        }
        #sidebar-header h1 { font-size: 1.15rem; font-weight: 700; color: #38bdf8; display: flex; align-items: center; gap: 8px; }
        #sidebar-header p { font-size: 0.8rem; color: var(--text-secondary); margin-top: 5px; }
        #sidebar-content {
            flex: 1;
            overflow-y: auto;
            padding: 15px;
            display: flex;
            flex-direction: column;
            gap: 14px;
        }
        
        .card {
            background: rgba(30, 41, 59, 0.7);
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 12px;
        }
        .card-title {
            font-size: 0.88rem;
            font-weight: 600;
            color: #cbd5e1;
            margin-bottom: 8px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        
        .btn-group { display: flex; flex-direction: column; gap: 6px; }
        .nav-btn {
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
        }
        .nav-btn:hover {
            background: #334155;
            border-color: #38bdf8;
            transform: translateX(2px);
        }
        .nav-btn.active {
            border-color: #38bdf8;
            background: #0369a1;
            color: #ffffff;
            font-weight: 600;
        }
        .badge {
            font-size: 0.7rem;
            padding: 2px 6px;
            border-radius: 4px;
            font-weight: bold;
        }
        .badge-red { background: #7f1d1d; color: #fca5a5; }
        .badge-orange { background: #7c2d12; color: #fdba74; }
        .badge-cyan { background: #0c4a6e; color: #7dd3fc; }
        .badge-green { background: #14532d; color: #86efac; }
        
        /* Map Area */
        #map-container {
            flex: 1;
            position: relative;
            background: radial-gradient(circle at center, #1e293b 0%, #0f172a 100%);
            overflow: hidden;
            cursor: grab;
        }
        #map-container:active { cursor: grabbing; }
        svg { width: 100%; height: 100%; user-select: none; }
        
        /* Tooltip */
        #tooltip {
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
        }
        
        /* Controls */
        #controls {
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
        }
        .ctrl-btn {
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
        }
        .ctrl-btn:hover { background: #475569; border-color: #38bdf8; }
        
        /* Legend */
        #legend {
            position: absolute;
            top: 20px;
            right: 20px;
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 12px 16px;
            font-size: 0.8rem;
            display: flex;
            flex-direction: column;
            gap: 8px;
            backdrop-filter: blur(4px);
        }
        .legend-item { display: flex; align-items: center; gap: 8px; }
        .legend-dot { width: 12px; height: 12px; border-radius: 50%; }
        .legend-line { width: 16px; height: 4px; border-radius: 2px; }
    </style>
</head>
<body>
    <div id="sidebar">
        <div id="sidebar-header">
            <h1>🗺️ Town07 课程路标地图</h1>
            <p>全长 1150 个 Waypoints | 坐标跨度 ~200m × 360m</p>
        </div>
        <div id="sidebar-content">
            <div class="card">
                <div class="card-title">📌 关键节点定位</div>
                <div class="btn-group">
                    <button class="nav-btn" onclick="focusWP(0)">
                        <span>🚩 起跑点 (WP 0)</span>
                        <span class="badge badge-green">起点</span>
                    </button>
                    <button class="nav-btn" onclick="focusWP(270)">
                        <span>★ 纯PPO受阻瓶颈 (WP 270)</span>
                        <span class="badge badge-red">南端急弯</span>
                    </button>
                </div>
            </div>

            <div class="card">
                <div class="card-title">🔥 课程第一阶段：高难弯道 (0~120k步)</div>
                <div class="btn-group">
                    <button class="nav-btn" onclick="highlightSegment(440, 530, '#fb923c', 'WP 440-530 S弯过渡')">
                        <span>1. WP 440-530 S弯过渡攻坚区</span>
                        <span class="badge badge-orange">弯道</span>
                    </button>
                    <button class="nav-btn" onclick="highlightSegment(600, 665, '#fb923c', 'WP 600-665 640弯道')">
                        <span>2. WP 600-665 640大角度弯</span>
                        <span class="badge badge-orange">弯道</span>
                    </button>
                    <button class="nav-btn" onclick="highlightSegment(820, 875, '#fb923c', 'WP 820-875 857急弯')">
                        <span>3. WP 820-875 857连续弯</span>
                        <span class="badge badge-orange">弯道</span>
                    </button>
                    <button class="nav-btn" onclick="highlightSegment(885, 935, '#fb923c', 'WP 885-935 914弯道')">
                        <span>4. WP 885-935 914外环弯</span>
                        <span class="badge badge-orange">弯道</span>
                    </button>
                    <button class="nav-btn" onclick="highlightSegment(980, 1030, '#fb923c', 'WP 980-1030 1010转弯')">
                        <span>5. WP 980-1030 1010转弯</span>
                        <span class="badge badge-orange">弯道</span>
                    </button>
                    <button class="nav-btn" onclick="highlightSegment(1040, 1090, '#fb923c', 'WP 1040-1090 1070转弯')">
                        <span>6. WP 1040-1090 1070转弯</span>
                        <span class="badge badge-orange">弯道</span>
                    </button>
                    <button class="nav-btn" onclick="highlightSegment(1100, 1145, '#fb923c', 'WP 1100-1145 收尾回环')">
                        <span>7. WP 1100-1145 回环收尾弯</span>
                        <span class="badge badge-orange">弯道</span>
                    </button>
                </div>
            </div>

            <div class="card">
                <div class="card-title">⚡ 课程第二阶段：直道与整合 (120k~432k步)</div>
                <div class="btn-group">
                    <button class="nav-btn" onclick="highlightSegment(280, 480, '#38bdf8', 'WP 280-480 长直道一')">
                        <span>WP 280-480 长直道一 (通关率100%)</span>
                        <span class="badge badge-cyan">直道</span>
                    </button>
                    <button class="nav-btn" onclick="highlightSegment(740, 840, '#38bdf8', 'WP 740-840 中段直道')">
                        <span>WP 740-840 中段直道 (通关率100%)</span>
                        <span class="badge badge-cyan">直道</span>
                    </button>
                    <button class="nav-btn" onclick="highlightSegment(930, 1000, '#38bdf8', 'WP 930-1000 后段直道')">
                        <span>WP 930-1000 后段直道 (通关率100%)</span>
                        <span class="badge badge-cyan">直道</span>
                    </button>
                    <button class="nav-btn" onclick="highlightSegment(1020, 1055, '#38bdf8', 'WP 1020-1055 终点直道')">
                        <span>WP 1020-1055 终点直道 (通关率100%)</span>
                        <span class="badge badge-cyan">直道</span>
                    </button>
                </div>
            </div>

            <div class="card" style="font-size:0.8rem; color:#94a3b8; line-height:1.5;">
                <div class="card-title" style="color:#e2e8f0;">💡 实验对照洞察</div>
                <p>• <b>纯 PPO (基线 G1)</b>：在 WP 0 起步后可高速稳定行驶至 WP 266-269，但无法应对 WP 270 处的极端 90 度右向切弯而冲出路面。</p>
                <p style="margin-top:6px;">• <b>分支 B (双流引导)</b>：借助模仿流先验与平滑融合，成功攻克 WP 270 并持续向前探索进入 WP 280+ 长直道！</p>
            </div>
        </div>
    </div>

    <div id="map-container">
        <svg id="map-svg">
            <g id="viewport">
                <!-- Grid lines -->
                <g id="grid" stroke="#1e293b" stroke-width="1" stroke-dasharray="4"></g>
                <!-- Base route -->
                <path id="base-route" fill="none" stroke="#475569" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"></path>
                <!-- Highlight path -->
                <path id="highlight-route" fill="none" stroke="#fb923c" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round" style="display:none;"></path>
                <!-- Waypoint dots -->
                <g id="waypoint-layer"></g>
                <!-- Annotations -->
                <g id="annotations"></g>
            </g>
        </svg>

        <div id="tooltip"></div>

        <div id="legend">
            <div class="legend-item"><div class="legend-dot" style="background:#22c55e;"></div><span>发车起点 (WP 0)</span></div>
            <div class="legend-item"><div class="legend-dot" style="background:#ef4444;"></div><span>出界瓶颈 (WP 270)</span></div>
            <div class="legend-item"><div class="legend-line" style="background:#fb923c;"></div><span>高难弯道攻坚段</span></div>
            <div class="legend-item"><div class="legend-line" style="background:#38bdf8;"></div><span>直道巩固加速段</span></div>
            <div class="legend-item"><div class="legend-line" style="background:#475569;"></div><span>Town07 循环主道路</span></div>
        </div>

        <div id="controls">
            <button class="ctrl-btn" onclick="zoom(1.25)">+</button>
            <button class="ctrl-btn" onclick="zoom(0.8)">-</button>
            <button class="ctrl-btn" onclick="resetView()">⟲</button>
        </div>
    </div>

    <script>
        const waypoints = """ + json.dumps(waypoints_compact) + """;

        // SVG transformation parameters
        let scale = 2.2;
        let panX = 400;
        let panY = 550;
        let isDragging = false;
        let startX, startY;

        const svg = document.getElementById('map-svg');
        const viewport = document.getElementById('viewport');
        const baseRoute = document.getElementById('base-route');
        const highlightRoute = document.getElementById('highlight-route');
        const waypointLayer = document.getElementById('waypoint-layer');
        const annotations = document.getElementById('annotations');
        const tooltip = document.getElementById('tooltip');

        // Coordinate projection CARLA -> SVG
        // CARLA coords: X in [-106.7, 82.4], Y in [-241.4, 121.1]
        // Center around (0, -60)
        function worldToScreen(x, y) {
            return {
                x: (x + 20) * scale + panX,
                y: (y + 60) * scale + panY
            };
        }
        function screenToWorld(sx, sy) {
            return {
                x: (sx - panX) / scale - 20,
                y: (sy - panY) / scale - 60
            };
        }

        function renderTrack() {
            // Build base path d
            let d = "";
            waypoints.forEach((p, idx) => {
                const pt = worldToScreen(p.x, p.y);
                if (idx === 0) d += `M ${pt.x} ${pt.y} `;
                else d += `L ${pt.x} ${pt.y} `;
            });
            d += "Z";
            baseRoute.setAttribute("d", d);

            // Clear and draw milestones & waypoints
            waypointLayer.innerHTML = "";
            annotations.innerHTML = "";

            waypoints.forEach((p, idx) => {
                const pt = worldToScreen(p.x, p.y);

                // Milestone points every 50
                if (idx % 50 === 0) {
                    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
                    circle.setAttribute("cx", pt.x);
                    circle.setAttribute("cy", pt.y);
                    circle.setAttribute("r", idx % 100 === 0 ? "5" : "3.5");
                    circle.setAttribute("fill", "#64748b");
                    circle.setAttribute("stroke", "#0f172a");
                    circle.setAttribute("stroke-width", "1.5");
                    waypointLayer.appendChild(circle);

                    if (idx % 100 === 0) {
                        const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
                        text.setAttribute("x", pt.x + 8);
                        text.setAttribute("y", pt.y + 4);
                        text.setAttribute("fill", "#94a3b8");
                        text.setAttribute("font-size", "11px");
                        text.setAttribute("font-weight", "500");
                        text.textContent = `WP ${idx}`;
                        annotations.appendChild(text);
                    }
                }
            });

            // Start point WP 0
            const p0 = worldToScreen(waypoints[0].x, waypoints[0].y);
            const c0 = document.createElementNS("http://www.w3.org/2000/svg", "circle");
            c0.setAttribute("cx", p0.x);
            c0.setAttribute("cy", p0.y);
            c0.setAttribute("r", "9");
            c0.setAttribute("fill", "#22c55e");
            c0.setAttribute("stroke", "#ffffff");
            c0.setAttribute("stroke-width", "2.5");
            annotations.appendChild(c0);

            const t0 = document.createElementNS("http://www.w3.org/2000/svg", "text");
            t0.setAttribute("x", p0.x - 70);
            t0.setAttribute("y", p0.y - 12);
            t0.setAttribute("fill", "#4ade80");
            t0.setAttribute("font-size", "13px");
            t0.setAttribute("font-weight", "bold");
            t0.textContent = "🚩 起点 (WP 0)";
            annotations.appendChild(t0);

            // Bottleneck WP 270
            const p270 = worldToScreen(waypoints[270].x, waypoints[270].y);
            const c270 = document.createElementNS("http://www.w3.org/2000/svg", "circle");
            c270.setAttribute("cx", p270.x);
            c270.setAttribute("cy", p270.y);
            c270.setAttribute("r", "10");
            c270.setAttribute("fill", "#ef4444");
            c270.setAttribute("stroke", "#ffffff");
            c270.setAttribute("stroke-width", "2.5");
            annotations.appendChild(c270);

            const t270 = document.createElementNS("http://www.w3.org/2000/svg", "text");
            t270.setAttribute("x", p270.x + 14);
            t270.setAttribute("y", p270.y + 6);
            t270.setAttribute("fill", "#f87171");
            t270.setAttribute("font-size", "13px");
            t270.setAttribute("font-weight", "bold");
            t270.textContent = "★ WP 270 纯PPO瓶颈急弯";
            annotations.appendChild(t270);
        }

        // Segment highlighting
        let currentHighlight = null;
        function highlightSegment(startWp, endWp, color, label) {
            currentHighlight = { startWp, endWp, color, label };
            let d = "";
            for (let i = startWp; i <= endWp; i++) {
                const pt = worldToScreen(waypoints[i].x, waypoints[i].y);
                if (i === startWp) d += `M ${pt.x} ${pt.y} `;
                else d += `L ${pt.x} ${pt.y} `;
            }
            highlightRoute.setAttribute("d", d);
            highlightRoute.setAttribute("stroke", color);
            highlightRoute.style.display = "block";

            // Center view on midpoint
            const midIdx = Math.floor((startWp + endWp) / 2);
            panToWP(midIdx);
        }

        function focusWP(wpIdx) {
            panToWP(wpIdx);
            highlightSegment(Math.max(0, wpIdx - 15), Math.min(waypoints.length - 1, wpIdx + 15),
                             wpIdx === 0 ? "#22c55e" : "#ef4444", `WP ${wpIdx}`);
        }

        function panToWP(wpIdx) {
            const p = waypoints[wpIdx];
            const container = document.getElementById('map-container');
            const targetX = container.clientWidth / 2;
            const targetY = container.clientHeight / 2;
            panX = targetX - (p.x + 20) * scale;
            panY = targetY - (p.y + 60) * scale;
            renderTrack();
            if (currentHighlight) {
                highlightSegment(currentHighlight.startWp, currentHighlight.endWp, currentHighlight.color, currentHighlight.label);
            }
        }

        function zoom(factor) {
            scale *= factor;
            renderTrack();
            if (currentHighlight) {
                highlightSegment(currentHighlight.startWp, currentHighlight.endWp, currentHighlight.color, currentHighlight.label);
            }
        }

        function resetView() {
            scale = 2.2;
            const container = document.getElementById('map-container');
            panX = container.clientWidth / 2;
            panY = container.clientHeight / 2;
            currentHighlight = null;
            highlightRoute.style.display = "none";
            renderTrack();
        }

        // Mouse Drag & Zoom interactions
        const mapContainer = document.getElementById('map-container');
        mapContainer.addEventListener('mousedown', (e) => {
            isDragging = true;
            startX = e.clientX - panX;
            startY = e.clientY - panY;
        });

        window.addEventListener('mousemove', (e) => {
            if (isDragging) {
                panX = e.clientX - startX;
                panY = e.clientY - startY;
                renderTrack();
                if (currentHighlight) {
                    highlightSegment(currentHighlight.startWp, currentHighlight.endWp, currentHighlight.color, currentHighlight.label);
                }
            } else {
                // Find nearest waypoint for tooltip
                const rect = mapContainer.getBoundingClientRect();
                const mouseX = e.clientX - rect.left;
                const mouseY = e.clientY - rect.top;
                const world = screenToWorld(mouseX, mouseY);

                let nearest = null;
                let minDist = 1e9;
                for (let i = 0; i < waypoints.length; i += 2) {
                    const d = Math.hypot(waypoints[i].x - world.x, waypoints[i].y - world.y);
                    if (d < minDist) {
                        minDist = d;
                        nearest = waypoints[i];
                    }
                }

                if (nearest && minDist < 15 / scale) {
                    tooltip.style.display = 'block';
                    tooltip.style.left = (e.clientX + 15) + 'px';
                    tooltip.style.top = (e.clientY + 15) + 'px';
                    tooltip.innerHTML = `
                        <div style="font-weight:bold; color:#38bdf8; margin-bottom:2px;">Waypoint #${nearest.i}</div>
                        <div>CARLA X: <b>${nearest.x}m</b></div>
                        <div>CARLA Y: <b>${nearest.y}m</b></div>
                        <div>航向角 (Yaw): <b>${nearest.yaw}°</b></div>
                    `;
                } else {
                    tooltip.style.display = 'none';
                }
            }
        });

        window.addEventListener('mouseup', () => { isDragging = false; });
        mapContainer.addEventListener('wheel', (e) => {
            e.preventDefault();
            const factor = e.deltaY < 0 ? 1.15 : 0.85;
            zoom(factor);
        });

        window.addEventListener('resize', () => {
            resetView();
        });

        // Initial setup
        resetView();
    </script>
</body>
</html>
"""

os.makedirs("图表", exist_ok=True)
with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
    f.write(html_template)

print(f"Generated interactive map HTML at: {OUTPUT_HTML}")
