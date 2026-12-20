"""Self-contained zero-CDN offline interactive 3D HTML viewer for hlrir.viz.

Public entry point: `export_interactive_html(env, out, ...)`

Works directly from `file://` in any modern browser with ZERO external script,
stylesheet, or font dependencies:
  - Smooth 3D orbit / zoom / pan + camera presets (Isometric, Top, XZ, YZ, Robot)
  - Smart auto-cutaway / Wireframe / Solid wall toggles + Absorption/Role coloring
  - Interactive click & hover Surface / Obstacle Material Inspector with octave-band α chart
  - Interactive 3D animated wavefront & specular reflection time-scrubber synced
    live with the RIR waveform & Schroeder Energy Decay Curve!
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .acoustics import (
    compute_acoustic_metrics,
    sabine_rt60_estimate,
    synthetic_echogram_rir,
    trace_specular_paths,
    trace_wavefront_rays,
)
from .palette import absorption_to_hex, obstacle_colors
from .scene import VizScene, normalize_scene


def _round_list(arr: np.ndarray, decimals: int = 4) -> list[Any]:
    return np.round(np.asarray(arr, dtype=float), decimals).tolist()


def _serialize_scene_payload(
    scene: VizScene,
    *,
    source_idx: int = 0,
    n_rays_3d: int = 64,
    n_rays_ring: int = 64,
    max_bounces: int = 3,
    duration_s: float | None = None,
) -> dict[str, Any]:
    """Serialize geometry, materials, specular paths, wavefront rays, and RIRs to JSON."""
    c = scene.sound_speed
    paths = trace_specular_paths(scene, source_idx=source_idx, max_order=2, max_paths_per_mic=14)
    diag = float(np.linalg.norm(scene.dims))

    if duration_s is None:
        refl_arrs = [p.arrival_time_s for p in paths if p.order > 0]
        dir_arrs = [p.arrival_time_s for p in paths if p.order == 0]
        t_ref = max(refl_arrs) if refl_arrs else (max(dir_arrs) * 2.5 if dir_arrs else diag / c * 1.5)
        t_max = min(max(t_ref * 1.25, (diag / c) * 1.45, 0.030), 0.35)
    else:
        t_max = max(float(duration_s), 0.005)

    max_dist = c * t_max * 1.05
    rays_ring = trace_wavefront_rays(
        scene, source_idx=source_idx, n_rays=n_rays_ring, max_bounces=max_bounces,
        mode_3d=False, max_dist_m=max_dist,
    )
    rays_3d = trace_wavefront_rays(
        scene, source_idx=source_idx, n_rays=n_rays_3d, max_bounces=max(max_bounces - 1, 1),
        mode_3d=True, max_dist_m=max_dist,
    )

    # Walls & pre-triangulated faces
    walls_json = []
    for wi, w in enumerate(scene.walls):
        if len(w.triangles) == 0:
            continue
        col_abs = absorption_to_hex(w.mean_absorption, role=w.role, material_tag=w.material_tag)
        if w.is_obstacle:
            col_role, edge_col = obstacle_colors(w.role, w.material_tag)
        elif w.role == "floor":
            col_role, edge_col = "#E2E8F0", "#334155"
        elif w.role == "ceiling":
            col_role, edge_col = "#CBD5E1", "#475569"
        elif w.role == "open_boundary":
            col_role, edge_col = "#BAE6FD", "#0284C7"
        else:
            col_role, edge_col = "#CBD5E1", "#334155"

        walls_json.append(
            dict(
                id=wi,
                name=w.name,
                role=w.role,
                is_shell=w.is_shell,
                is_obstacle=w.is_obstacle,
                group=w.group_id or w.name,
                material=w.material_tag or w.role,
                area=round(float(w.area), 3),
                mean_alpha=round(w.mean_absorption, 3),
                mean_scatter=round(w.mean_scattering, 3),
                alpha_bands=_round_list(w.absorption, 3),
                normal=_round_list(w.normal, 4),
                vertices=_round_list(w.vertices, 4),
                triangles=w.triangles.tolist(),
                col_abs=col_abs,
                col_role=col_role,
                edge_col=edge_col,
            )
        )

    # Sources & Mics
    sources_json = [
        dict(name=s.name, role=s.role, pos=_round_list(s.position, 4), color=s.color)
        for s in scene.sources
    ]
    mics_json = [
        dict(label=scene.mics.labels[i], pos=_round_list(scene.mics.positions[i], 4))
        for i in range(scene.mics.count)
    ]

    # Specular paths (keep all direct + mic 0 reflections for crisp 3D clarity)
    paths_json = []
    for p in paths:
        if p.order == 0 or p.mic_idx == 0:
            cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p.points, axis=0), axis=1))])
            paths_json.append(
                dict(
                    mic=p.mic_idx,
                    order=p.order,
                    pts=_round_list(p.points, 4),
                    cum=_round_list(cum, 4),
                    t_arr=round(float(p.arrival_time_s), 6),
                    amp=round(float(p.amplitude), 4),
                    occluded=bool(p.occluded),
                )
            )

    def _pack_rays(rlist: list[Any]) -> list[dict[str, Any]]:
        return [
            dict(
                pts=_round_list(r.points, 3),
                cum=_round_list(r.cum_dist_m, 3),
                amps=_round_list(r.amplitudes, 3),
            )
            for r in rlist
        ]

    # RIR waveform & acoustic metrics
    rir = scene.rir_for_source(source_idx)
    if rir is not None and rir.size > 0 and scene.rirs is not None:
        fs = scene.rirs.fs
        h = np.asarray(rir, dtype=np.float64)
        if h.ndim == 1:
            h = h[None, :]
        is_real_rir = True
    else:
        fs = 16000
        h = synthetic_echogram_rir(paths, max(scene.mics.count, 1), fs=fs, duration_s=max(t_max * 1.2, 0.08)).astype(np.float64)
        is_real_rir = False

    metrics = compute_acoustic_metrics(
        h, fs,
        mic_positions=scene.mics.positions if scene.mics.count == h.shape[0] else None,
        sound_speed=c,
    )

    direct_t0 = min((p.arrival_time_s for p in paths if p.order == 0), default=0.0)
    rir_t0 = float(metrics.onset_times_s.min())
    rir_offset_s = (rir_t0 - direct_t0) if (is_real_rir and direct_t0 > 0.004 and rir_t0 < 0.35 * direct_t0) else 0.0

    # Downsample RIR over [0 .. t_max] cleanly (peak-preserving envelope blocks so impulses never vanish!)
    n_win = min(h.shape[1], max(int(round((t_max + max(rir_offset_s, 0.0)) * fs)), 64))
    pk = float(np.max(np.abs(h[:, :n_win]))) or 1.0
    h0 = h[0, :n_win] / pk
    n_bins = min(n_win, 750)
    bin_edges = np.linspace(0, n_win, n_bins + 1, dtype=int)
    wv_t = []
    wv_y = []
    for bi in range(n_bins):
        seg = h0[bin_edges[bi] : max(bin_edges[bi + 1], bin_edges[bi] + 1)]
        idx_pk = int(np.argmax(np.abs(seg)))
        sample_i = bin_edges[bi] + idx_pk
        wv_t.append(round((sample_i / float(fs) - rir_offset_s) * 1000.0, 3))
        wv_y.append(round(float(seg[idx_pk]), 4))

    edc_t = [round(float((t - rir_offset_s) * 1000.0), 3) for t in metrics.edc_time_s]
    edc_y = [round(float(v), 2) for v in metrics.edc_db[0]]

    rt_show = metrics.rt60_s
    if rt_show is None and scene.rirs is not None:
        rt_show = scene.rirs.rt60_reported
    if rt_show is None:
        rt_show = sabine_rt60_estimate(scene)

    robot_json = None
    if scene.robot is not None:
        robot_json = dict(
            center=_round_list(scene.robot.center_xy, 4),
            lwh=[round(float(v), 3) for v in scene.robot.chassis_lwh],
            yaw_deg=round(float(scene.robot.yaw_deg), 1),
            layout=scene.robot.layout,
        )

    return dict(
        title=scene.title,
        subtitle=scene.subtitle,
        env_type=scene.env_type,
        bbox=_round_list(scene.bbox, 4),
        center=_round_list(scene.center, 4),
        dims=_round_list(scene.dims, 4),
        volume=round(float(scene.volume_m3), 2),
        sound_speed=round(float(c), 2),
        t_max_ms=round(float(t_max * 1000.0), 2),
        octave_freqs=[int(f) for f in scene.octave_freqs],
        walls=walls_json,
        n_obstacles=len([o for o in scene.obstacles if o.kind not in ("robot_chassis", "robot_turret")]),
        sources=sources_json,
        mics=mics_json,
        robot=robot_json,
        paths=paths_json,
        rays_ring=_pack_rays(rays_ring),
        rays_3d=_pack_rays(rays_3d),
        rir=dict(
            is_real=is_real_rir,
            fs=fs,
            t_ms=wv_t,
            y=wv_y,
            edc_t_ms=edc_t,
            edc_db=edc_y,
            rt60_s=round(float(rt_show), 3) if rt_show is not None else None,
            edt_s=round(float(metrics.edt_s), 3) if metrics.edt_s is not None else None,
            drr_db=round(float(metrics.drr_db), 2) if metrics.drr_db is not None else None,
            c50_db=round(float(metrics.c50_db), 2) if metrics.c50_db is not None else None,
            itd_us=[round(float(v), 1) for v in metrics.itd_us],
            ild_db=[round(float(v), 2) for v in metrics.ild_db],
        ),
    )


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__PAGE_TITLE__</title>
<style>
:root {
  --bg: #f1f5f9; --surface: #ffffff; --surface2: #f8fafc; --ink: #0f172a;
  --muted: #475569; --subtle: #64748b; --border: #cbd5e1; --accent: #0d9488;
  --accent-bg: #ccfbf1; --danger: #dc2626; --canvas-bg: #ffffff;
}
body.dark {
  --bg: #0b1120; --surface: #111827; --surface2: #1e293b; --ink: #f1f5f9;
  --muted: #cbd5e1; --subtle: #94a3b8; --border: #334155; --accent: #2dd4bf;
  --accent-bg: #134e4a; --danger: #f87171; --canvas-bg: #0f172a;
}
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; background: var(--bg); color: var(--ink);
  font: 13.5px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
.app { display: grid; grid-template-rows: auto 1fr; height: 100vh; min-height: 640px; }
header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 10px 18px; padding: 10px 16px; background: var(--surface); border-bottom: 1px solid var(--border); }
.brand h1 { margin: 0; font-size: 16.5px; font-weight: 700; letter-spacing: -0.01em; }
.brand .sub { font-size: 12px; color: var(--muted); }
.pills { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.pill { background: var(--surface2); border: 1px solid var(--border); border-radius: 999px;
  padding: 3px 9px; font-size: 11.5px; font-weight: 600; color: var(--accent); white-space: nowrap; }
.main { display: grid; grid-template-columns: 1fr 310px; gap: 10px; padding: 10px; min-height: 0; }
.left-col { display: grid; grid-template-rows: 1fr 185px; gap: 10px; min-height: 0; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  overflow: hidden; display: flex; flex-direction: column; min-height: 0; position: relative; }
.viewport-wrap { flex: 1; position: relative; min-height: 260px; background: var(--canvas-bg); }
#gl3d { width: 100%; height: 100%; display: block; cursor: grab; touch-action: none; }
#gl3d:active { cursor: grabbing; }
.overlay-top { position: absolute; top: 8px; left: 10px; display: flex; flex-wrap: wrap; gap: 5px; pointer-events: none; }
.overlay-top button { pointer-events: auto; background: var(--surface); color: var(--ink);
  border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 11.5px;
  font-weight: 600; cursor: pointer; opacity: 0.92; }
.overlay-top button:hover { border-color: var(--accent); color: var(--accent); }
.overlay-hint { position: absolute; bottom: 8px; left: 10px; font-size: 11px; color: var(--subtle);
  background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; opacity: 0.88; pointer-events: none; }
.overlay-hud { position: absolute; top: 8px; right: 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11.5px; font-weight: 600; color: var(--accent); background: var(--surface);
  border: 1px solid var(--border); border-radius: 6px; padding: 4px 9px; opacity: 0.93; pointer-events: none; }
.scrubber-bar { display: flex; align-items: center; gap: 8px; padding: 7px 12px;
  border-bottom: 1px solid var(--border); background: var(--surface2); flex-wrap: wrap; }
.btn { background: var(--surface); color: var(--ink); border: 1px solid var(--border);
  border-radius: 6px; padding: 4px 10px; font-size: 12px; font-weight: 600; cursor: pointer; }
.btn.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
.btn:hover { filter: brightness(0.96); }
#timeSlider { flex: 1; min-width: 140px; accent-color: var(--accent); cursor: pointer; }
.time-readout { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
  font-weight: 600; min-width: 150px; text-align: right; color: var(--ink); }
.rir-wrap { flex: 1; position: relative; background: var(--canvas-bg); }
#rirCanvas { width: 100%; height: 100%; display: block; cursor: ew-resize; }
.sidebar { display: flex; flex-direction: column; gap: 10px; overflow-y: auto; min-height: 0; padding-right: 2px; }
.sec { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
.sec h2 { margin: 0 0 8px; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
.ctrl-row { display: flex; align-items: center; justify-content: space-between; margin: 5px 0; font-size: 12.5px; gap: 8px; }
.ctrl-row select { background: var(--surface2); color: var(--ink); border: 1px solid var(--border);
  border-radius: 5px; padding: 3px 6px; font-size: 12px; }
.ctrl-row input[type=checkbox] { accent-color: var(--accent); width: 15px; height: 15px; cursor: pointer; }
.kv { display: grid; grid-template-columns: auto 1fr; gap: 3px 10px; font-size: 12px; }
.kv .k { color: var(--subtle); }
.kv .v { font-weight: 600; text-align: right; word-break: break-word; }
.band-chart { width: 100%; height: 76px; display: block; margin-top: 8px; background: var(--surface2); border-radius: 6px; border: 1px solid var(--border); }
.mic-table { width: 100%; border-collapse: collapse; font-size: 11.5px; margin-top: 6px; }
.mic-table th, .mic-table td { padding: 3px 4px; border-bottom: 1px solid var(--border); text-align: right; }
.mic-table th:first-child, .mic-table td:first-child { text-align: left; }
.legend-list { display: flex; flex-wrap: wrap; gap: 6px 10px; font-size: 11.5px; color: var(--muted); margin-top: 6px; }
.sw { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
@media (max-width: 920px) { .main { grid-template-columns: 1fr; } .sidebar { max-height: 360px; } }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <h1 id="hdrTitle"></h1>
      <div class="sub" id="hdrSub"></div>
    </div>
    <div class="pills" id="hdrPills"></div>
  </header>
  <div class="main">
    <div class="left-col">
      <div class="card">
        <div class="viewport-wrap">
          <canvas id="gl3d"></canvas>
          <div class="overlay-top">
            <button data-view="iso">Isometric</button>
            <button data-view="top">Top-Down</button>
            <button data-view="front">Front XZ</button>
            <button data-view="side">Side YZ</button>
            <button data-view="robot" id="btnRobotView">Mic / Robot</button>
          </div>
          <div class="overlay-hud" id="viewHud">Azim -54° · Elev 26°</div>
          <div class="overlay-hint">Drag: Orbit · Scroll: Zoom · Shift+Drag: Pan · Click surface: Inspect</div>
        </div>
      </div>
      <div class="card">
        <div class="scrubber-bar">
          <button class="btn primary" id="btnPlay">Play</button>
          <button class="btn" id="btnResetTime">0 ms</button>
          <select id="speedSel" class="btn" style="padding:3px 6px;">
            <option value="0.15">0.15× slow</option>
            <option value="0.35" selected>0.35× slow</option>
            <option value="0.75">0.75×</option>
            <option value="1.5">1.5×</option>
          </select>
          <input id="timeSlider" type="range" min="0" max="1000" value="280">
          <div class="time-readout" id="timeReadout">t = 0.0 ms</div>
        </div>
        <div class="rir-wrap"><canvas id="rirCanvas"></canvas></div>
      </div>
    </div>
    <div class="sidebar">
      <div class="sec">
        <h2>Display Controls</h2>
        <div class="ctrl-row">
          <label for="cutawaySel">Wall Cutaway</label>
          <select id="cutawaySel">
            <option value="smart" selected>Smart Auto-Cutaway</option>
            <option value="wire">Wireframe Shell</option>
            <option value="solid">Solid Enclosure</option>
          </select>
        </div>
        <div class="ctrl-row">
          <label for="colorSel">Surface Shading</label>
          <select id="colorSel">
            <option value="absorption" selected>By Absorption α</option>
            <option value="role">By Semantic Role</option>
          </select>
        </div>
        <div class="ctrl-row"><label for="chkObs">Show Obstacles / Robot</label><input id="chkObs" type="checkbox" checked></div>
        <div class="ctrl-row"><label for="chkPaths">Show Specular Paths</label><input id="chkPaths" type="checkbox" checked></div>
        <div class="ctrl-row"><label for="chkWave">Show 3D Wavefront Rays</label><input id="chkWave" type="checkbox" checked></div>
        <div class="ctrl-row"><label for="chkGrid">Show Floor Metric Grid</label><input id="chkGrid" type="checkbox" checked></div>
        <div class="ctrl-row"><label for="chkDark">Dark CAD Theme</label><input id="chkDark" type="checkbox"></div>
        <div class="legend-list">
          <span><i class="sw" style="background:#dc2626"></i>Event / Direct</span>
          <span><i class="sw" style="background:#0d9488"></i>Mics</span>
          <span><i class="sw" style="background:#ea580c"></i>1st Refl</span>
          <span><i class="sw" style="background:#0284c7"></i>2nd Refl</span>
          <span><i class="sw" style="background:#d97706"></i>Obstacles</span>
        </div>
      </div>
      <div class="sec">
        <h2>Surface &amp; Material Inspector</h2>
        <div id="inspEmpty" style="font-size:12px;color:var(--subtle);">Hover or click any wall or obstacle in 3D to inspect its material absorption spectrum.</div>
        <div id="inspBody" style="display:none;">
          <div class="kv" id="inspKV"></div>
          <canvas id="bandCanvas" class="band-chart"></canvas>
        </div>
      </div>
      <div class="sec">
        <h2>Acoustic Diagnostics</h2>
        <div class="kv" id="acKV"></div>
        <div id="micTableWrap"></div>
      </div>
    </div>
  </div>
</div>

<script>
"use strict";
const SCENE = __SCENE_JSON__;

// --- Vector helpers ---
const vSub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const vAdd = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
const vScale = (a, s) => [a[0]*s, a[1]*s, a[2]*s];
const vDot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const vCross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const vNorm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1e-12; return [a[0]/l, a[1]/l, a[2]/l]; };

function hexToRgb(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex || "#94a3b8");
  if (!m) return [148, 163, 184];
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function shadeHex(hex, normal, alpha) {
  const [r, g, b] = hexToRgb(hex);
  const ld = vNorm([0.45, -0.55, 0.72]);
  const ndotl = Math.abs(vDot(normal, ld));
  const f = 0.62 + 0.38 * (0.35 + 0.65 * ndotl);
  return `rgba(${Math.round(r*f)},${Math.round(g*f)},${Math.round(b*f)},${alpha.toFixed(3)})`;
}

// --- State ---
const diag = Math.hypot(SCENE.dims[0], SCENE.dims[1], SCENE.dims[2]) || 5.0;
const state = {
  azim: -54 * Math.PI / 180,
  elev: 26 * Math.PI / 180,
  dist: diag * 1.55,
  target: [...SCENE.center],
  cutaway: "smart",
  colorMode: "absorption",
  showObs: true,
  showPaths: true,
  showWave: true,
  showGrid: true,
  playing: false,
  speed: 0.35,
  tMs: Math.min(SCENE.t_max_ms * 0.28, SCENE.t_max_ms),
  selectedWallId: null,
  hoverWallId: null,
  lastTick: performance.now(),
  projectedTris: [],
};

// --- Populate header & diagnostics ---
document.getElementById("hdrTitle").textContent = SCENE.title;
document.getElementById("hdrSub").textContent = SCENE.subtitle;
const pillsEl = document.getElementById("hdrPills");
const pills = [
  `${SCENE.dims[0].toFixed(1)}×${SCENE.dims[1].toFixed(1)}×${SCENE.dims[2].toFixed(1)} m`,
  `${SCENE.volume.toFixed(0)} m³`,
  `${SCENE.mics.length} mic${SCENE.mics.length === 1 ? "" : "s"}`,
];
if (SCENE.n_obstacles > 0) pills.push(`${SCENE.n_obstacles} obstacles`);
if (SCENE.rir.rt60_s !== null) pills.push(`RT60 ${SCENE.rir.rt60_s.toFixed(2)} s`);
if (SCENE.rir.drr_db !== null) pills.push(`DRR ${SCENE.rir.drr_db >= 0 ? "+" : ""}${SCENE.rir.drr_db.toFixed(1)} dB`);
pills.forEach(p => { const s = document.createElement("span"); s.className = "pill"; s.textContent = p; pillsEl.appendChild(s); });

const acKV = document.getElementById("acKV");
const acRows = [
  ["Environment", SCENE.env_type],
  ["Volume", `${SCENE.volume.toFixed(1)} m³`],
  ["Surfaces", `${SCENE.walls.length}`],
  ["RT60", SCENE.rir.rt60_s !== null ? `${SCENE.rir.rt60_s.toFixed(2)} s` : "N/A"],
  ["EDT", SCENE.rir.edt_s !== null ? `${SCENE.rir.edt_s.toFixed(2)} s` : "N/A"],
  ["DRR / C50", (SCENE.rir.drr_db !== null ? `${SCENE.rir.drr_db.toFixed(1)}` : "—") + " / " + (SCENE.rir.c50_db !== null ? `${SCENE.rir.c50_db.toFixed(1)} dB` : "—")],
  ["RIR Source", SCENE.rir.is_real ? `Measured (${SCENE.rir.fs/1000} kHz)` : "Geometric echogram"],
];
if (SCENE.robot) acRows.push(["Robot", `${SCENE.robot.layout || "array"} (yaw ${SCENE.robot.yaw_deg}°)`]);
acKV.innerHTML = acRows.map(([k, v]) => `<div class="k">${k}</div><div class="v">${v}</div>`).join("");

if (SCENE.mics.length >= 2 && SCENE.rir.itd_us.length === SCENE.mics.length) {
  let tbl = `<table class="mic-table"><thead><tr><th>Ch</th><th>ITD (µs)</th><th>ILD (dB)</th></tr></thead><tbody>`;
  for (let i = 0; i < Math.min(SCENE.mics.length, 10); i++) {
    tbl += `<tr><td>${SCENE.mics[i].label}</td><td>${SCENE.rir.itd_us[i].toFixed(0)}</td><td>${SCENE.rir.ild_db[i] >= 0 ? "+" : ""}${SCENE.rir.ild_db[i].toFixed(1)}</td></tr>`;
  }
  tbl += `</tbody></table>`;
  document.getElementById("micTableWrap").innerHTML = tbl;
}

// --- 3D Camera & Projection ---
const canvas3d = document.getElementById("gl3d");
const ctx3d = canvas3d.getContext("2d");
const rirCanvas = document.getElementById("rirCanvas");
const rirCtx = rirCanvas.getContext("2d");
const bandCanvas = document.getElementById("bandCanvas");
const bandCtx = bandCanvas.getContext("2d");

function getCamera() {
  const ce = Math.cos(state.elev), se = Math.sin(state.elev);
  const ca = Math.cos(state.azim), sa = Math.sin(state.azim);
  const eyeDir = [ce * ca, ce * sa, se];
  const eye = vAdd(state.target, vScale(eyeDir, state.dist));
  const fwd = vScale(eyeDir, -1);
  let right = vCross(fwd, [0, 0, 1]);
  if (Math.hypot(right[0], right[1], right[2]) < 1e-6) right = [1, 0, 0];
  right = vNorm(right);
  const up = vNorm(vCross(right, fwd));
  return { eye, eyeDir, fwd, right, up };
}

function projectPoint(p, cam, W, H, focal) {
  const rel = vSub(p, cam.eye);
  const z = vDot(rel, cam.fwd);
  if (z <= 0.05) return null;
  const x = vDot(rel, cam.right);
  const y = vDot(rel, cam.up);
  const scale = focal / z;
  return [W * 0.5 + x * scale, H * 0.5 - y * scale, z];
}

function evalPolyline(pts, cum, dist) {
  if (dist <= 0) return { pos: pts[0], seg: 0 };
  const last = cum.length - 1;
  if (dist >= cum[last]) return { pos: pts[last], seg: last - 1 };
  let seg = 0;
  while (seg < last - 1 && cum[seg + 1] < dist) seg++;
  const denom = Math.max(cum[seg + 1] - cum[seg], 1e-6);
  const f = (dist - cum[seg]) / denom;
  return {
    pos: [
      pts[seg][0] + f * (pts[seg+1][0] - pts[seg][0]),
      pts[seg][1] + f * (pts[seg+1][1] - pts[seg][1]),
      pts[seg][2] + f * (pts[seg+1][2] - pts[seg][2]),
    ],
    seg,
  };
}

function pointInTri2D(px, py, a, b, c) {
  const d1 = (px - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (py - b[1]);
  const d2 = (px - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (py - c[1]);
  const d3 = (px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1]);
  const hasNeg = (d1 < 0) || (d2 < 0) || (d3 < 0);
  const hasPos = (d1 > 0) || (d2 > 0) || (d3 > 0);
  return !(hasNeg && hasPos);
}

function render3D() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = canvas3d.clientWidth || 640;
  const H = canvas3d.clientHeight || 420;
  if (canvas3d.width !== Math.round(W * dpr) || canvas3d.height !== Math.round(H * dpr)) {
    canvas3d.width = Math.round(W * dpr);
    canvas3d.height = Math.round(H * dpr);
  }
  ctx3d.setTransform(dpr, 0, 0, dpr, 0, 0);
  const dark = document.body.classList.contains("dark");
  ctx3d.fillStyle = dark ? "#0f172a" : "#ffffff";
  ctx3d.fillRect(0, 0, W, H);

  const cam = getCamera();
  const focal = Math.min(W, H) * 1.12;
  const activeId = state.selectedWallId !== null ? state.selectedWallId : state.hoverWallId;

  // Floor metric grid
  if (state.showGrid) {
    const z0 = SCENE.bbox[0][2];
    const x0 = Math.floor(SCENE.bbox[0][0]), x1 = Math.ceil(SCENE.bbox[1][0]);
    const y0 = Math.floor(SCENE.bbox[0][1]), y1 = Math.ceil(SCENE.bbox[1][1]);
    const gStep = Math.max(1, Math.round(Math.max(x1 - x0, y1 - y0) / 12));
    ctx3d.strokeStyle = dark ? "rgba(148,163,184,0.14)" : "rgba(148,163,184,0.28)";
    ctx3d.lineWidth = 0.8;
    ctx3d.beginPath();
    for (let x = x0; x <= x1; x += gStep) {
      const a = projectPoint([x, y0, z0], cam, W, H, focal);
      const b = projectPoint([x, y1, z0], cam, W, H, focal);
      if (a && b) { ctx3d.moveTo(a[0], a[1]); ctx3d.lineTo(b[0], b[1]); }
    }
    for (let y = y0; y <= y1; y += gStep) {
      const a = projectPoint([x0, y, z0], cam, W, H, focal);
      const b = projectPoint([x1, y, z0], cam, W, H, focal);
      if (a && b) { ctx3d.moveTo(a[0], a[1]); ctx3d.lineTo(b[0], b[1]); }
    }
    ctx3d.stroke();
  }

  // Collect & Z-sort triangles
  const drawTris = [];
  const frontWireWalls = [];
  const hitTris = [];

  for (const w of SCENE.walls) {
    if (w.is_obstacle && !state.showObs) continue;
    const isFrontShell = w.is_shell && (vDot(w.normal, cam.eyeDir) > 0.10);
    if (w.role === "open_boundary" || (w.is_shell && state.cutaway === "wire") || (isFrontShell && state.cutaway === "smart")) {
      frontWireWalls.push(w);
      continue;
    }
    const baseHex = state.colorMode === "absorption" ? w.col_abs : w.col_role;
    const alpha = w.is_obstacle ? 0.88 : (w.role === "floor" ? 0.78 : (state.cutaway === "solid" && isFrontShell ? 0.32 : 0.62));
    const fill = shadeHex(baseHex, w.normal, alpha);
    const isSel = (w.id === activeId);

    const projV = w.vertices.map(v => projectPoint(v, cam, W, H, focal));
    for (const tri of w.triangles) {
      const pa = projV[tri[0]], pb = projV[tri[1]], pc = projV[tri[2]];
      if (!pa || !pb || !pc) continue;
      const depth = (pa[2] + pb[2] + pc[2]) / 3;
      const item = { w, pa, pb, pc, depth, fill, isSel };
      drawTris.push(item);
      hitTris.push(item);
    }
  }

  drawTris.sort((a, b) => b.depth - a.depth);
  state.projectedTris = hitTris.sort((a, b) => a.depth - b.depth);

  // Paint sorted triangles
  for (const t of drawTris) {
    ctx3d.beginPath();
    ctx3d.moveTo(t.pa[0], t.pa[1]);
    ctx3d.lineTo(t.pb[0], t.pb[1]);
    ctx3d.lineTo(t.pc[0], t.pc[1]);
    ctx3d.closePath();
    ctx3d.fillStyle = t.isSel ? "rgba(13,148,136,0.48)" : t.fill;
    ctx3d.fill();
    if (t.w.is_obstacle || t.isSel) {
      ctx3d.strokeStyle = t.isSel ? "#0d9488" : (dark ? "rgba(15,23,42,0.75)" : t.w.edge_col);
      ctx3d.lineWidth = t.isSel ? 1.8 : 0.6;
      ctx3d.stroke();
    }
  }

  // Crisp outer polygon edges for back shell walls
  for (const w of SCENE.walls) {
    if (!w.is_shell || w.role === "open_boundary") continue;
    const isFront = vDot(w.normal, cam.eyeDir) > 0.10;
    if (state.cutaway === "smart" && isFront) continue;
    if (state.cutaway === "wire") continue;
    const pts = w.vertices.map(v => projectPoint(v, cam, W, H, focal));
    if (pts.some(p => !p)) continue;
    ctx3d.beginPath();
    pts.forEach((p, idx) => idx === 0 ? ctx3d.moveTo(p[0], p[1]) : ctx3d.lineTo(p[0], p[1]));
    ctx3d.closePath();
    ctx3d.strokeStyle = (w.id === activeId) ? "#0d9488" : (dark ? "rgba(148,163,184,0.48)" : "rgba(51,65,85,0.52)");
    ctx3d.lineWidth = (w.id === activeId) ? 2.2 : 1.0;
    ctx3d.stroke();
  }

  // Front cutaway & open boundary subtle outlines
  for (const w of frontWireWalls) {
    const pts = w.vertices.map(v => projectPoint(v, cam, W, H, focal));
    if (pts.some(p => !p)) continue;
    ctx3d.beginPath();
    pts.forEach((p, idx) => idx === 0 ? ctx3d.moveTo(p[0], p[1]) : ctx3d.lineTo(p[0], p[1]));
    ctx3d.closePath();
    if (w.role === "open_boundary") {
      ctx3d.setLineDash([5, 4]);
      ctx3d.strokeStyle = "rgba(2,132,199,0.55)";
      ctx3d.lineWidth = 1.2;
    } else {
      ctx3d.setLineDash(state.cutaway === "wire" ? [] : [3, 4]);
      ctx3d.strokeStyle = dark ? "rgba(148,163,184,0.28)" : "rgba(100,116,139,0.32)";
      ctx3d.lineWidth = 0.85;
    }
    ctx3d.stroke();
    ctx3d.setLineDash([]);
  }

  // Current acoustic propagation distance
  const dNow = SCENE.sound_speed * (state.tMs / 1000.0);
  const orderCols = ["#dc2626", "#ea580c", "#0284c7", "#7c3aed"];

  // Animated 3D wavefront rays & expanding direct ring
  if (state.showWave && dNow > 0.005) {
    const tailM = Math.max(diag * 0.08, 0.4);
    const drawRaySet = (rays, isRing) => {
      const directRingPts = [];
      for (const r of rays) {
        if (dNow > r.cum[r.cum.length - 1]) { directRingPts.push(null); continue; }
        const ev = evalPolyline(r.pts, r.cum, dNow);
        if (isRing && ev.seg === 0) directRingPts.push(ev.pos);
        else directRingPts.push(null);
        const dBack = Math.max(dNow - tailM, r.cum[ev.seg]);
        const evB = evalPolyline(r.pts, r.cum, dBack);
        const pA = projectPoint(evB.pos, cam, W, H, focal);
        const pB = projectPoint(ev.pos, cam, W, H, focal);
        if (pA && pB) {
          const amp = r.amps[Math.min(ev.seg, r.amps.length - 1)] || 0.5;
          const [rr, gg, bb] = hexToRgb(orderCols[Math.min(ev.seg, 3)]);
          const al = Math.min(0.9, Math.max(0.15, (isRing ? 0.78 : 0.46) * amp));
          ctx3d.strokeStyle = `rgba(${rr},${gg},${bb},${al.toFixed(2)})`;
          ctx3d.lineWidth = ev.seg === 0 ? (isRing ? 1.5 : 1.1) : 1.25;
          ctx3d.beginPath(); ctx3d.moveTo(pA[0], pA[1]); ctx3d.lineTo(pB[0], pB[1]); ctx3d.stroke();
          ctx3d.fillStyle = `rgba(${rr},${gg},${bb},${Math.min(0.95, al + 0.15).toFixed(2)})`;
          ctx3d.beginPath(); ctx3d.arc(pB[0], pB[1], isRing ? 2.4 : 1.9, 0, Math.PI * 2); ctx3d.fill();
        }
      }
      if (isRing) {
        ctx3d.strokeStyle = "rgba(220,38,38,0.86)";
        ctx3d.lineWidth = 2.2;
        const maxGap = Math.max(2 * Math.PI * dNow / Math.max(rays.length, 8) * 2.2, 0.3);
        for (let i = 0; i < directRingPts.length; i++) {
          const a = directRingPts[i], b = directRingPts[(i + 1) % directRingPts.length];
          if (!a || !b) continue;
          if (Math.hypot(b[0]-a[0], b[1]-a[1], b[2]-a[2]) > maxGap) continue;
          const pa = projectPoint(a, cam, W, H, focal), pb = projectPoint(b, cam, W, H, focal);
          if (pa && pb) { ctx3d.beginPath(); ctx3d.moveTo(pa[0], pa[1]); ctx3d.lineTo(pb[0], pb[1]); ctx3d.stroke(); }
        }
      }
    };
    drawRaySet(SCENE.rays_3d, false);
    drawRaySet(SCENE.rays_ring, true);
  }

  // Specular paths (progressive illumination with dNow)
  if (state.showPaths) {
    for (const p of SCENE.paths) {
      const col = orderCols[Math.min(p.order, 3)];
      const maxD = state.showWave && dNow > 0.005 ? Math.min(dNow, p.cum[p.cum.length - 1]) : p.cum[p.cum.length - 1];
      ctx3d.strokeStyle = col;
      ctx3d.globalAlpha = p.order === 0 ? 0.90 : (p.order === 1 ? 0.65 : 0.38);
      ctx3d.lineWidth = p.order === 0 ? 2.1 : (p.order === 1 ? 1.35 : 0.9);
      if (p.occluded) ctx3d.setLineDash([5, 4]);
      ctx3d.beginPath();
      let started = false;
      for (let k = 0; k < p.pts.length - 1; k++) {
        if (maxD <= p.cum[k]) break;
        const p0 = p.pts[k];
        const segEnd = (maxD >= p.cum[k + 1]) ? p.pts[k + 1] : evalPolyline(p.pts, p.cum, maxD).pos;
        const a = projectPoint(p0, cam, W, H, focal);
        const b = projectPoint(segEnd, cam, W, H, focal);
        if (a && b) {
          if (!started) { ctx3d.moveTo(a[0], a[1]); started = true; }
          ctx3d.lineTo(b[0], b[1]);
        }
      }
      ctx3d.stroke();
      ctx3d.setLineDash([]);
      ctx3d.globalAlpha = 1.0;
    }
  }

  // Draw sources & elevation stems
  const zMin = SCENE.bbox[0][2];
  for (const s of SCENE.sources) {
    const pb = projectPoint([s.pos[0], s.pos[1], zMin], cam, W, H, focal);
    const pt = projectPoint(s.pos, cam, W, H, focal);
    if (pb && pt) {
      ctx3d.strokeStyle = s.color; ctx3d.globalAlpha = 0.45; ctx3d.setLineDash([2, 3]); ctx3d.lineWidth = 1;
      ctx3d.beginPath(); ctx3d.moveTo(pb[0], pb[1]); ctx3d.lineTo(pt[0], pt[1]); ctx3d.stroke();
      ctx3d.setLineDash([]); ctx3d.globalAlpha = 1;
    }
    if (pt) {
      ctx3d.fillStyle = s.color; ctx3d.strokeStyle = "#fff"; ctx3d.lineWidth = 1.5;
      ctx3d.beginPath(); ctx3d.arc(pt[0], pt[1], s.role === "event" ? 7 : 5.5, 0, Math.PI * 2); ctx3d.fill(); ctx3d.stroke();
      ctx3d.fillStyle = dark ? "#f8fafc" : "#0f172a"; ctx3d.font = "bold 11px sans-serif";
      ctx3d.fillText(s.name, pt[0] + 9, pt[1] + 4);
    }
  }

  // Draw microphones + live arrival pulse
  const tSec = state.tMs / 1000.0;
  for (let i = 0; i < SCENE.mics.length; i++) {
    const m = SCENE.mics[i];
    const pt = projectPoint(m.pos, cam, W, H, focal);
    if (!pt) continue;
    // Arrival pulse ring
    if (state.showWave) {
      const dp = SCENE.paths.find(p => p.order === 0 && p.mic === i);
      if (dp && tSec >= dp.t_arr && tSec <= dp.t_arr + 0.018) {
        const frac = (tSec - dp.t_arr) / 0.018;
        ctx3d.strokeStyle = `rgba(13,148,136,${(1 - frac).toFixed(2)})`;
        ctx3d.lineWidth = 2.2;
        ctx3d.beginPath(); ctx3d.arc(pt[0], pt[1], 6 + 18 * frac, 0, Math.PI * 2); ctx3d.stroke();
      }
    }
    ctx3d.fillStyle = "#0d9488"; ctx3d.strokeStyle = "#fff"; ctx3d.lineWidth = 1.4;
    ctx3d.beginPath(); ctx3d.arc(pt[0], pt[1], 4.8, 0, Math.PI * 2); ctx3d.fill(); ctx3d.stroke();
    if (SCENE.mics.length <= 8) {
      ctx3d.fillStyle = dark ? "#5eead4" : "#0f766e"; ctx3d.font = "bold 10px sans-serif";
      ctx3d.fillText(m.label, pt[0] + 7, pt[1] - 5);
    }
  }

  const azDeg = ((state.azim * 180 / Math.PI) % 360 + 360) % 360;
  const elDeg = state.elev * 180 / Math.PI;
  document.getElementById("viewHud").textContent = `Azim ${azDeg.toFixed(0)}° · Elev ${elDeg.toFixed(0)}°`;
}

// --- Synced RIR Waveform & EDC Canvas ---
function renderRIR() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = rirCanvas.clientWidth || 640;
  const H = rirCanvas.clientHeight || 135;
  if (rirCanvas.width !== Math.round(W * dpr) || rirCanvas.height !== Math.round(H * dpr)) {
    rirCanvas.width = Math.round(W * dpr);
    rirCanvas.height = Math.round(H * dpr);
  }
  rirCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const dark = document.body.classList.contains("dark");
  rirCtx.fillStyle = dark ? "#0f172a" : "#ffffff";
  rirCtx.fillRect(0, 0, W, H);

  const padL = 44, padR = 46, padT = 16, padB = 22;
  const plotW = Math.max(W - padL - padR, 40);
  const plotH = Math.max(H - padT - padB, 30);
  const tMax = Math.max(SCENE.t_max_ms, 1.0);
  const xOf = (t) => padL + (Math.max(0, Math.min(t, tMax)) / tMax) * plotW;

  // Grid & axes
  rirCtx.strokeStyle = dark ? "#1e293b" : "#e2e8f0";
  rirCtx.lineWidth = 1;
  rirCtx.beginPath();
  rirCtx.moveTo(padL, padT + plotH * 0.5); rirCtx.lineTo(padL + plotW, padT + plotH * 0.5);
  for (let i = 0; i <= 5; i++) {
    const gx = padL + (plotW * i) / 5;
    rirCtx.moveTo(gx, padT); rirCtx.lineTo(gx, padT + plotH);
  }
  rirCtx.stroke();

  // Waveform (dim future, bright arrived)
  const wvT = SCENE.rir.t_ms, wvY = SCENE.rir.y;
  const drawWv = (maxT, col, lw) => {
    rirCtx.strokeStyle = col; rirCtx.lineWidth = lw;
    rirCtx.beginPath();
    let started = false;
    for (let i = 0; i < wvT.length; i++) {
      if (wvT[i] < 0 || wvT[i] > maxT) continue;
      const x = xOf(wvT[i]);
      const y = padT + plotH * (0.5 - 0.45 * wvY[i]);
      if (!started) { rirCtx.moveTo(x, y); started = true; } else rirCtx.lineTo(x, y);
    }
    rirCtx.stroke();
  };
  drawWv(tMax, dark ? "#334155" : "#cbd5e1", 1.0);
  drawWv(state.tMs, "#0d9488", 1.35);

  // Schroeder EDC overlay (right axis 0 to -60 dB)
  const eT = SCENE.rir.edc_t_ms, eY = SCENE.rir.edc_db;
  rirCtx.strokeStyle = "rgba(234,88,12,0.75)";
  rirCtx.lineWidth = 1.4;
  rirCtx.beginPath();
  let eStart = false;
  for (let i = 0; i < eT.length; i++) {
    if (eT[i] < 0 || eT[i] > tMax) continue;
    const x = xOf(eT[i]);
    const y = padT + plotH * (Math.min(60, Math.max(0, -eY[i])) / 60.0);
    if (!eStart) { rirCtx.moveTo(x, y); eStart = true; } else rirCtx.lineTo(x, y);
  }
  rirCtx.stroke();

  // Active time cursor
  const cx = xOf(state.tMs);
  rirCtx.strokeStyle = "#dc2626";
  rirCtx.lineWidth = 1.8;
  rirCtx.beginPath(); rirCtx.moveTo(cx, padT); rirCtx.lineTo(cx, padT + plotH); rirCtx.stroke();

  // Axis labels
  rirCtx.fillStyle = dark ? "#94a3b8" : "#64748b";
  rirCtx.font = "10.5px sans-serif";
  rirCtx.textAlign = "center";
  for (let i = 0; i <= 5; i++) {
    const tv = (tMax * i) / 5;
    rirCtx.fillText(`${tv.toFixed(0)} ms`, padL + (plotW * i) / 5, H - 6);
  }
  rirCtx.textAlign = "right";
  rirCtx.fillText("+1", padL - 5, padT + 8);
  rirCtx.fillText("0", padL - 5, padT + plotH * 0.5 + 3);
  rirCtx.fillText("-1", padL - 5, padT + plotH);
  rirCtx.textAlign = "left";
  rirCtx.fillStyle = "#ea580c";
  rirCtx.fillText("0 dB", padL + plotW + 4, padT + 8);
  rirCtx.fillText("-60 dB", padL + plotW + 4, padT + plotH);
  rirCtx.fillStyle = dark ? "#cbd5e1" : "#334155";
  rirCtx.font = "bold 10.5px sans-serif";
  rirCtx.fillText("RIR Waveform (teal) + Schroeder EDC (orange) — click/drag to scrub", padL, 11);

  const rM = SCENE.sound_speed * state.tMs / 1000.0;
  document.getElementById("timeReadout").textContent = `t = ${state.tMs.toFixed(1)} ms · r = ${rM.toFixed(2)} m`;
}

// --- Material Inspector ---
function updateInspector(wallId) {
  const empty = document.getElementById("inspEmpty");
  const body = document.getElementById("inspBody");
  const w = SCENE.walls.find(x => x.id === wallId);
  if (!w) { empty.style.display = "block"; body.style.display = "none"; return; }
  empty.style.display = "none"; body.style.display = "block";
  document.getElementById("inspKV").innerHTML = [
    ["Name", w.name],
    ["Role / Group", `${w.role} (${w.group})`],
    ["Material", w.material],
    ["Area", `${w.area.toFixed(2)} m²`],
    ["Mean α / s", `${w.mean_alpha.toFixed(2)} / ${w.mean_scatter.toFixed(2)}`],
  ].map(([k, v]) => `<div class="k">${k}</div><div class="v">${v}</div>`).join("");

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = bandCanvas.clientWidth || 260, H = bandCanvas.clientHeight || 76;
  bandCanvas.width = Math.round(W * dpr); bandCanvas.height = Math.round(H * dpr);
  bandCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const dark = document.body.classList.contains("dark");
  bandCtx.clearRect(0, 0, W, H);
  const bands = w.alpha_bands.length ? w.alpha_bands : [w.mean_alpha];
  const freqs = SCENE.octave_freqs;
  const padL = 24, padB = 18, padT = 10, padR = 8;
  const bw = (W - padL - padR) / bands.length;
  for (let i = 0; i < bands.length; i++) {
    const val = Math.max(0, Math.min(1, bands[i]));
    const bh = val * (H - padT - padB);
    const x = padL + i * bw + 3;
    bandCtx.fillStyle = "#0d9488";
    bandCtx.fillRect(x, H - padB - bh, Math.max(bw - 6, 4), bh);
    bandCtx.fillStyle = dark ? "#94a3b8" : "#64748b";
    bandCtx.font = "9px sans-serif"; bandCtx.textAlign = "center";
    const fl = i < freqs.length ? (freqs[i] >= 1000 ? `${freqs[i]/1000}k` : `${freqs[i]}`) : `b${i+1}`;
    bandCtx.fillText(fl, x + (bw - 6) * 0.5, H - 5);
  }
  bandCtx.fillStyle = dark ? "#94a3b8" : "#64748b";
  bandCtx.font = "9px sans-serif"; bandCtx.textAlign = "right";
  bandCtx.fillText("1.0", padL - 3, padT + 4);
  bandCtx.fillText("0.0", padL - 3, H - padB);
}

// --- Mouse & Touch Interactions ---
let dragMode = null, lastX = 0, lastY = 0, moved = false;
canvas3d.addEventListener("pointerdown", e => {
  canvas3d.setPointerCapture(e.pointerId);
  dragMode = (e.shiftKey || e.button === 2) ? "pan" : "orbit";
  lastX = e.clientX; lastY = e.clientY; moved = false;
});
canvas3d.addEventListener("contextmenu", e => e.preventDefault());
canvas3d.addEventListener("pointermove", e => {
  const rect = canvas3d.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  if (dragMode) {
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    if (Math.hypot(dx, dy) > 2) moved = true;
    lastX = e.clientX; lastY = e.clientY;
    if (dragMode === "orbit") {
      state.azim -= dx * 0.0085;
      state.elev = Math.max(-1.48, Math.min(1.48, state.elev + dy * 0.0085));
    } else {
      const cam = getCamera();
      const s = state.dist * 0.0016;
      state.target = vAdd(state.target, vAdd(vScale(cam.right, -dx * s), vScale(cam.up, dy * s)));
    }
    render3D();
    return;
  }
  // Hover hit-test
  let hit = null;
  for (const t of state.projectedTris) {
    if (pointInTri2D(mx, my, t.pa, t.pb, t.pc)) { hit = t.w.id; break; }
  }
  if (hit !== state.hoverWallId) {
    state.hoverWallId = hit;
    if (state.selectedWallId === null) updateInspector(hit);
    render3D();
  }
});
canvas3d.addEventListener("pointerup", e => {
  if (!moved && dragMode === "orbit") {
    const rect = canvas3d.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let hit = null;
    for (const t of state.projectedTris) {
      if (pointInTri2D(mx, my, t.pa, t.pb, t.pc)) { hit = t.w.id; break; }
    }
    state.selectedWallId = (hit === state.selectedWallId) ? null : hit;
    updateInspector(state.selectedWallId !== null ? state.selectedWallId : state.hoverWallId);
    render3D();
  }
  dragMode = null;
});
canvas3d.addEventListener("wheel", e => {
  e.preventDefault();
  const factor = Math.exp(e.deltaY * 0.0012);
  state.dist = Math.max(diag * 0.18, Math.min(diag * 6.0, state.dist * factor));
  render3D();
}, { passive: false });

// Camera view presets
document.querySelectorAll("[data-view]").forEach(btn => {
  btn.addEventListener("click", () => {
    const v = btn.dataset.view;
    state.target = [...SCENE.center];
    state.dist = diag * 1.55;
    if (v === "iso") { state.azim = -54 * Math.PI / 180; state.elev = 26 * Math.PI / 180; }
    else if (v === "top") { state.azim = -90 * Math.PI / 180; state.elev = 88 * Math.PI / 180; }
    else if (v === "front") { state.azim = -90 * Math.PI / 180; state.elev = 5 * Math.PI / 180; }
    else if (v === "side") { state.azim = 0; state.elev = 5 * Math.PI / 180; }
    else if (v === "robot") {
      if (SCENE.robot) {
        state.target = [SCENE.robot.center[0], SCENE.robot.center[1], SCENE.robot.lwh[2] * 0.5];
        state.dist = Math.max(SCENE.robot.lwh[0], SCENE.robot.lwh[1], 0.5) * 3.2;
      } else if (SCENE.mics.length > 0) {
        const mc = [0, 0, 0];
        SCENE.mics.forEach(m => { mc[0]+=m.pos[0]; mc[1]+=m.pos[1]; mc[2]+=m.pos[2]; });
        state.target = mc.map(x => x / SCENE.mics.length);
        state.dist = Math.max(diag * 0.35, 1.5);
      }
      state.azim = -48 * Math.PI / 180; state.elev = 32 * Math.PI / 180;
    }
    render3D();
  });
});

// Controls & Time Scrubber
const slider = document.getElementById("timeSlider");
const btnPlay = document.getElementById("btnPlay");
function setTimeMs(t) {
  state.tMs = Math.max(0, Math.min(SCENE.t_max_ms, t));
  slider.value = Math.round((state.tMs / Math.max(SCENE.t_max_ms, 1e-4)) * 1000);
  render3D(); renderRIR();
}
slider.addEventListener("input", () => { state.playing = false; btnPlay.textContent = "Play"; setTimeMs((slider.value / 1000) * SCENE.t_max_ms); });
btnPlay.addEventListener("click", () => {
  state.playing = !state.playing;
  btnPlay.textContent = state.playing ? "Pause" : "Play";
  if (state.playing && state.tMs >= SCENE.t_max_ms * 0.99) state.tMs = 0;
  state.lastTick = performance.now();
});
document.getElementById("btnResetTime").addEventListener("click", () => { state.playing = false; btnPlay.textContent = "Play"; setTimeMs(0); });
document.getElementById("speedSel").addEventListener("change", e => { state.speed = parseFloat(e.target.value); });

// Click/drag on RIR canvas to scrub time
let rirScrubbing = false;
function scrubRir(e) {
  const rect = rirCanvas.getBoundingClientRect();
  const padL = 44, padR = 46;
  const frac = (e.clientX - rect.left - padL) / Math.max(rect.width - padL - padR, 20);
  state.playing = false; btnPlay.textContent = "Play";
  setTimeMs(frac * SCENE.t_max_ms);
}
rirCanvas.addEventListener("pointerdown", e => { rirScrubbing = true; rirCanvas.setPointerCapture(e.pointerId); scrubRir(e); });
rirCanvas.addEventListener("pointermove", e => { if (rirScrubbing) scrubRir(e); });
rirCanvas.addEventListener("pointerup", () => { rirScrubbing = false; });

// Sidebar toggles
document.getElementById("cutawaySel").addEventListener("change", e => { state.cutaway = e.target.value; render3D(); });
document.getElementById("colorSel").addEventListener("change", e => { state.colorMode = e.target.value; render3D(); });
document.getElementById("chkObs").addEventListener("change", e => { state.showObs = e.target.checked; render3D(); });
document.getElementById("chkPaths").addEventListener("change", e => { state.showPaths = e.target.checked; render3D(); });
document.getElementById("chkWave").addEventListener("change", e => { state.showWave = e.target.checked; render3D(); });
document.getElementById("chkGrid").addEventListener("change", e => { state.showGrid = e.target.checked; render3D(); });
document.getElementById("chkDark").addEventListener("change", e => {
  document.body.classList.toggle("dark", e.target.checked);
  render3D(); renderRIR();
  if (state.selectedWallId !== null) updateInspector(state.selectedWallId);
});
window.addEventListener("keydown", e => {
  if (e.code === "Space" && document.activeElement.tagName !== "INPUT" && document.activeElement.tagName !== "SELECT") {
    e.preventDefault(); btnPlay.click();
  }
});
window.addEventListener("resize", () => { render3D(); renderRIR(); });

// Animation loop (1 second wall-clock = speed * 25 ms acoustic time)
function tick(now) {
  const dt = Math.min((now - state.lastTick) / 1000.0, 0.1);
  state.lastTick = now;
  if (state.playing) {
    let nextT = state.tMs + dt * 25.0 * state.speed;
    if (nextT > SCENE.t_max_ms) nextT = 0;
    setTimeMs(nextT);
  }
  requestAnimationFrame(tick);
}

setTimeMs(state.tMs);
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def export_interactive_html(
    env: Any,
    out: str | Path,
    *,
    source_idx: int = 0,
    n_rays_3d: int = 64,
    n_rays_ring: int = 64,
    max_bounces: int = 3,
    duration_s: float | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    npz_path: str | Path | None = None,
) -> Path:
    """Export a single self-contained offline 3D interactive HTML viewer.

    Zero external CDN dependencies — opens cleanly from `file://`.
    """
    scene = normalize_scene(env, npz_path=npz_path, title=title, subtitle=subtitle)
    payload = _serialize_scene_payload(
        scene,
        source_idx=source_idx,
        n_rays_3d=n_rays_3d,
        n_rays_ring=n_rays_ring,
        max_bounces=max_bounces,
        duration_s=duration_s,
    )
    safe_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    page_title = html.escape(f"{scene.title} — Interactive 3D Acoustic Viewer")
    html_out = (
        _HTML_TEMPLATE
        .replace("__PAGE_TITLE__", page_title)
        .replace("__SCENE_JSON__", safe_json)
    )
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_out, encoding="utf-8")
    return out_path
