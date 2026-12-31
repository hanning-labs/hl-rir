#!/usr/bin/env python
"""Standalone verification test suite for `hlrir.viz`.

Run inside `/Users/adam/projects/hanning_labs/hl-rir`:
    .venv/bin/python tests/test_viz.py

Verifies (100% standalone, zero external repo dependencies):
  1. Geometry & ear-clipping triangulation on convex and non-convex polygons.
  2. Acoustic signal metrics (RT60, DRR, ITD, ILD, sparse outdoor RT60 guard,
     pairwise physical ITD lag bound) on calibrated synthetic RIRs.
  3. 3D specular path tracing & obstacle occlusion detection.
  4. Universal scene normalization across:
       - raw ShoeBox (with & without RIRs, 0 mics, 1 mic, N mics)
       - raw non-convex polygonal Room with custom internal baffle wall
       - raw 2D Room (extruded gracefully)
       - `hlrir.envs.EnvironmentScene` (non-convex, cluttered, semi-outdoor,
         vertical stairwell, robot N-mic arrays)
       - saved manifest row `dict` & `.npz` bank artifacts (synthesized in tmp)
  5. `visualize_env`: valid non-blank PNG outputs across all input types.
  6. `animate_wavefront` (XY + auto-XZ stairwell elevation) & `animate_orbit`:
     valid MP4 & multi-frame non-static GIFs.
  7. `export_interactive_html`: offline zero-CDN HTML, valid embedded JSON,
     and clean JS syntax validated via `node --check` (when node is installed).
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import hlrir
from hlrir.viz import (
    animate_orbit,
    animate_wavefront,
    compute_acoustic_metrics,
    export_interactive_html,
    load_manifest_scene,
    normalize_scene,
    trace_specular_paths,
    trace_wavefront_rays,
    visualize_env,
)
from hlrir.viz.geometry import polygon_area_3d, triangulate_polygon_3d

all_passed = True


def check(label: str, condition: bool, detail: str = "") -> None:
    global all_passed
    status = "PASS" if condition else "FAIL"
    if not condition:
        all_passed = False
    print(f"  [{status}] {label}" + (f" — {detail}" if detail else ""))


def assert_non_blank_png(path: Path) -> tuple[int, int, float]:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    std = float(np.std(arr))
    return img.width, img.height, std


def make_custom_l_baffle_room(compute_rir: bool = True) -> pra.Room:
    corners = np.array([[0, 0], [8, 0], [8, 3.5], [4, 3.5], [4, 6.5], [0, 6.5]], dtype=float).T
    room = pra.Room.from_corners(corners, fs=16000, materials=pra.Material(0.25, 0.15), max_order=2, ray_tracing=True)
    room.extrude(3.0, materials=pra.Material(0.30, 0.10))
    n_b = len(room.walls[0].absorption)
    # Place baffle directly between source [1.2, 1.5, 1.4] and mic [3.2, 1.5, 1.4]
    baffle = pra.wall_factory(
        np.array([[2.2, 2.2, 2.2, 2.2], [0.5, 2.8, 2.8, 0.5], [0.0, 0.0, 2.4, 2.4]]),
        np.full(n_b, 0.10),
        np.full(n_b, 0.20),
        name="center_baffle",
    )
    room.walls.append(baffle)
    room.add_source([1.2, 1.5, 1.4])
    room.add_microphone_array([[3.2, 3.45, 3.2], [1.5, 1.5, 1.75], [1.4, 1.4, 1.4]])
    if compute_rir:
        room.compute_rir()
    return room


def make_synthetic_bank_fixture(dirpath: Path) -> tuple[Path, Path]:
    """Create a standalone synthetic bank `manifest.jsonl` + `.npz` inside `dirpath`."""
    rng = np.random.default_rng(99)
    fs = 16000
    t = np.arange(int(0.8 * fs)) / float(fs)
    decay = np.exp(-3.0 * math.log(10.0) * t / 0.65)
    ev_rir = np.zeros((3, len(t)), dtype=np.float32)
    nz_rir = np.zeros((3, len(t)), dtype=np.float32)
    eg_rir = np.zeros((3, int(0.3 * fs)), dtype=np.float32)
    for m in range(3):
        ev_rir[m] = (rng.normal(0.0, 0.12, len(t)) * decay).astype(np.float32)
        ev_rir[m, 80 + 4 * m] += 1.0 - 0.1 * m
        nz_rir[m] = (rng.normal(0.0, 0.10, len(t)) * decay).astype(np.float32)
        nz_rir[m, 110 + 2 * m] += 0.8
        eg_rir[m] = (rng.normal(0.0, 0.08, eg_rir.shape[1]) * np.exp(-15.0 * t[: eg_rir.shape[1]])).astype(np.float32)
        eg_rir[m, 20] += 0.9

    npz_dir = dirpath / "npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    npz_path = npz_dir / "robot_00001.npz"
    room_dim = np.array([32.0, 2.4, 2.9], dtype=np.float32)
    mic_coords = np.array([[10.2, 1.0, 0.42], [10.5, 1.35, 0.42], [9.95, 1.35, 0.42]], dtype=np.float32)
    ev_src = np.array([28.5, 1.2, 1.6], dtype=np.float32)
    nz_src = np.array([12.1, 1.7, 2.1], dtype=np.float32)
    eg_src = np.array([10.2, 1.22, 0.12], dtype=np.float32)
    robot_center = np.array([10.2, 1.22], dtype=np.float32)

    np.savez(
        npz_path,
        event_rir=ev_rir,
        noise_rir=nz_rir,
        ego_rir=eg_rir,
        room_dim=room_dim,
        mic_coords=mic_coords,
        event_src=ev_src,
        noise_src=nz_src,
        ego_src=eg_src,
        robot_center=robot_center,
    )
    row = {
        "id": "robot_00001",
        "env": "corridor",
        "npz": "npz/robot_00001.npz",
        "fs": fs,
        "n_mics": 3,
        "array_layout": "perimeter_faces",
        "chassis_lwh": [0.65, 0.48, 0.50],
        "yaw_deg": 225.0,
        "materials": {"floor": "vinyl_tile", "wall": "rough_concrete", "ceiling": "plasterboard"},
        "room_dim": room_dim.tolist(),
        "mic_coords": mic_coords.tolist(),
        "robot_center": robot_center.tolist(),
        "event_src": ev_src.tolist(),
        "noise_src": nz_src.tolist(),
        "ego_src": eg_src.tolist(),
        "rt60_s": 0.65,
    }
    manifest_path = dirpath / "manifest.jsonl"
    manifest_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return manifest_path, npz_path


def run_tests() -> None:
    # ── 0. Top-level package re-exports ──────────────────────────────
    print("\n[0] Top-level hlrir re-exports")
    check(
        "hlrir re-exports viz API",
        all(hasattr(hlrir, fn) for fn in ("visualize_env", "animate_wavefront", "animate_orbit", "export_interactive_html")),
    )

    # ── 1. Non-convex polygon triangulation ──────────────────────────
    print("\n[1] Non-convex ear-clipping triangulation")
    l_poly = np.array([[0, 0, 0], [6, 0, 0], [6, 2, 0], [2, 2, 0], [2, 5, 0], [0, 5, 0]], dtype=float)
    tris = triangulate_polygon_3d(l_poly)
    area = polygon_area_3d(l_poly, tris)
    expected_area = 6 * 2 + 2 * 3  # 18.0 m^2
    check("L-polygon produces 4 triangles", len(tris) == 4, f"got {len(tris)}")
    check("L-polygon exact area == 18.0 m²", abs(area - expected_area) < 1e-6, f"area={area:.6f}")

    c_poly = np.array(
        [[0, 0, 0], [5, 0, 0], [5, 1, 0], [1, 1, 0], [1, 4, 0], [5, 4, 0], [5, 5, 0], [0, 5, 0]],
        dtype=float,
    )
    tris_c = triangulate_polygon_3d(c_poly)
    area_c = polygon_area_3d(c_poly, tris_c)
    check("C-polygon exact area == 13.0 m²", abs(area_c - 13.0) < 1e-6, f"area={area_c:.6f}")

    # ── 2. Acoustic signal metrics calibration ───────────────────────
    print("\n[2] Acoustic metrics (RT60, ITD, ILD)")
    fs = 16000
    rng = np.random.default_rng(123)
    target_rt60 = 0.80
    t = np.arange(int(1.6 * fs)) / float(fs)
    decay = np.exp(-3.0 * math.log(10.0) * t / target_rt60)
    noise = rng.normal(0.0, 1.0, len(t))
    base_rir = noise * decay
    base_rir[160] += 8.0  # crisp direct spike at 10.0 ms
    ch1 = np.zeros_like(base_rir)
    ch1[10:] = 0.5 * base_rir[:-10]
    syn_rir = np.vstack([base_rir, ch1]).astype(np.float32)

    m = compute_acoustic_metrics(syn_rir, fs)
    check("RT60 within 12% of 0.80 s", m.rt60_s is not None and abs(m.rt60_s - target_rt60) < 0.10, f"got {m.rt60_s}")
    expected_itd_us = 10.0 / fs * 1e6  # 625 µs
    check("ITD recovers +625 µs lag", abs(m.itd_us[1] - expected_itd_us) < 40.0, f"got {m.itd_us[1]:.1f} µs")
    check("ILD captures ~-6 dB drop on ch1 vs ch0", (m.ild_db[0] - m.ild_db[1]) > 4.5, f"diff={m.ild_db[0]-m.ild_db[1]:.2f} dB")

    # Regression: sparse semi-outdoor RIR (3 discrete echoes dying by 170 ms) must not extrapolate > 1s RT60
    sparse = np.zeros((1, int(0.4 * fs)), dtype=np.float32)
    sparse[0, int(0.025 * fs)] = 1.0
    sparse[0, int(0.060 * fs)] = 0.25
    sparse[0, int(0.165 * fs)] = 0.35
    m_sp = compute_acoustic_metrics(sparse, fs)
    check(
        "sparse outdoor RIR RT60 stays physically bounded (< 0.40 s)",
        m_sp.rt60_s is not None and m_sp.rt60_s < 0.40,
        f"rt60={m_sp.rt60_s} ({m_sp.rt60_method}), edt={m_sp.edt_s}",
    )

    # Regression: pairwise ITD lag obeys physical ||p_m - p_0|| / c bound even with strong late echoes
    mic_pos = np.array([[0.0, 0.0, 1.0], [0.30, 0.0, 1.0]], dtype=float)
    echo_rir = np.zeros((2, int(0.1 * fs)), dtype=np.float32)
    echo_rir[0, 100] = 1.0
    echo_rir[1, 105] = 0.25
    echo_rir[1, 180] = 0.95
    m_pair = compute_acoustic_metrics(echo_rir, fs, mic_positions=mic_pos)
    phys_cap_us = (0.30 / 343.0 * 1.15 + 1.5 / fs) * 1e6
    check(
        "pairwise ITD obeys physical ||p_m - p_0||/c bound",
        abs(m_pair.itd_us[1]) <= phys_cap_us,
        f"itd={m_pair.itd_us[1]:.1f} µs <= cap {phys_cap_us:.1f} µs",
    )

    # ── 3. Specular path tracing & occlusion detection ───────────────
    print("\n[3] 3D Specular ray tracing & occlusion")
    l_room = make_custom_l_baffle_room(compute_rir=True)
    l_scene = normalize_scene(l_room)
    check("custom baffle auto-classified as obstacle", len(l_scene.obstacles) >= 1, f"obstacles={[o.name for o in l_scene.obstacles]}")
    paths = trace_specular_paths(l_scene, source_idx=0, max_order=2)
    direct0 = [p for p in paths if p.order == 0 and p.mic_idx == 0]
    refls = [p for p in paths if p.order >= 1]
    check("direct path detected as OCCLUDED by baffle", len(direct0) == 1 and direct0[0].occluded)
    check("valid 1st/2nd-order reflections found", len(refls) >= 2, f"n_refls={len(refls)}")
    rays = trace_wavefront_rays(l_scene, n_rays=36, max_bounces=2)
    check("wavefront rays traced with bounces", len(rays) == 36 and any(len(r.points) >= 3 for r in rays), f"n_rays={len(rays)}")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # ── 4. Raw PRA rooms (ShoeBox, empty/0-mic, 2D, non-convex) ──
        print("\n[4] Raw pyroomacoustics rooms (ShoeBox, 0-mic, 2D, L-room)")
        sb_empty = pra.ShoeBox([5.0, 4.0, 2.8], fs=16000, materials=pra.Material(0.2))
        p_empty = tmp / "sb_empty.png"
        visualize_env(sb_empty, p_empty, dpi=100)
        w, h, std = assert_non_blank_png(p_empty)
        check("geometry-only ShoeBox (0 src, 0 mic) renders cleanly", w > 500 and std > 5.0, f"{w}x{h} std={std:.1f}")

        r2d = pra.Room.from_corners(np.array([[0, 0], [6, 0], [6, 4], [0, 4]], dtype=float).T, fs=16000, materials=pra.Material(0.25))
        r2d.add_source([1.5, 1.5])
        r2d.add_microphone_array([[4.5], [2.5]])
        p_2d = tmp / "room_2d.png"
        visualize_env(r2d, p_2d, dpi=100)
        w, h, std = assert_non_blank_png(p_2d)
        check("2D Room auto-extrudes & renders cleanly", w > 500 and std > 5.0, f"{w}x{h} std={std:.1f}")

        p_l_pre = tmp / "l_pre.png"
        visualize_env(make_custom_l_baffle_room(compute_rir=False), p_l_pre, dpi=100)
        w, h, std = assert_non_blank_png(p_l_pre)
        check("non-convex L-room (pre-RIR) renders cleanly", w > 500 and std > 5.0, f"{w}x{h} std={std:.1f}")

        p_l_full = tmp / "l_full.png"
        visualize_env(l_room, p_l_full, dpi=100)
        w, h, std = assert_non_blank_png(p_l_full)
        check("non-convex L-room (full RIR) renders cleanly", w > 500 and std > 5.0, f"{w}x{h} std={std:.1f}")

        # ── 5. Animations (MP4 & GIF) ────────────────────────────────
        print("\n[5] Wavefront & 3D Orbit animations (MP4 + GIF)")
        wf_mp4 = tmp / "wf.mp4"
        wf_prev = tmp / "wf_prev.png"
        animate_wavefront(l_room, wf_mp4, n_frames=16, fps=12, dpi=80, preview_out=wf_prev)
        mp4_hdr = wf_mp4.read_bytes()[:16]
        check("wavefront MP4 created with ISO ftyp header", wf_mp4.stat().st_size > 10_000 and b"ftyp" in mp4_hdr, f"size={wf_mp4.stat().st_size}")
        _, _, std_wf = assert_non_blank_png(wf_prev)
        check("wavefront preview frame non-blank", std_wf > 10.0, f"std={std_wf:.1f}")

        # Blit vs non-blit pixel parity + packed wavefront evaluation parity
        from hlrir.viz.acoustics import evaluate_packed_wavefront, evaluate_polyline_at_dist, pack_wavefront_rays

        packed_l = pack_wavefront_rays(rays, 0, 1)
        st_l = evaluate_packed_wavefront(packed_l, 3.5, tail_m=0.4)
        pos_ok = True
        for ri, r_obj in enumerate(rays):
            if 3.5 <= r_obj.cum_dist_m[-1]:
                p_ref, s_ref = evaluate_polyline_at_dist(r_obj.points, r_obj.cum_dist_m, 3.5)
                if (not st_l.active[ri]) or (int(st_l.seg[ri]) != s_ref) or (not np.allclose(st_l.pos[ri], p_ref[:2], atol=1e-9)):
                    pos_ok = False
                    break
        check("packed vectorized wavefront matches polyline evaluator", pos_ok and int(np.max(packed_l.chain_id)) >= 1)

        wf_nb_prev = tmp / "wf_nb_prev.png"
        animate_wavefront(l_room, tmp / "wf_nb.mp4", n_frames=16, fps=12, dpi=80, preview_out=wf_nb_prev, blit=False)
        b_img = np.asarray(Image.open(wf_prev), dtype=np.int16)
        nb_img = np.asarray(Image.open(wf_nb_prev), dtype=np.int16)
        blit_mad = float(np.mean(np.abs(b_img - nb_img)))
        check("blitted wavefront matches full draw", blit_mad < 0.05, f"mad={blit_mad:.4f}")

        # 3D cutaway spherical wavefront MP4 + blit parity
        wf3_mp4 = tmp / "wf3d.mp4"
        wf3_prev = tmp / "wf3d_prev.png"
        animate_wavefront(l_room, wf3_mp4, view="3d", n_frames=12, fps=12, n_rays=120, dpi=80, preview_out=wf3_prev)
        _, _, std_wf3 = assert_non_blank_png(wf3_prev)
        check("3D cutaway wavefront MP4 renders cleanly", wf3_mp4.stat().st_size > 10_000 and b"ftyp" in wf3_mp4.read_bytes()[:16] and std_wf3 > 10.0, f"size={wf3_mp4.stat().st_size} std={std_wf3:.1f}")

        # Continuous FDTD wavefield in both 2D XY and 3D cutaway
        wf_fdtd_2d = tmp / "wf_fdtd_2d.mp4"
        wf_fdtd_2d_p = tmp / "wf_fdtd_2d.png"
        animate_wavefront(l_room, wf_fdtd_2d, view="xy", style="wavefield", n_frames=12, fps=12, grid_res=100, dpi=80, preview_out=wf_fdtd_2d_p)
        _, _, std_f2 = assert_non_blank_png(wf_fdtd_2d_p)
        check("2D continuous FDTD wavefield MP4 renders cleanly", wf_fdtd_2d.stat().st_size > 10_000 and std_f2 > 10.0, f"size={wf_fdtd_2d.stat().st_size} std={std_f2:.1f}")

        wf_fdtd_3d = tmp / "wf_fdtd_3d.mp4"
        wf_fdtd_3d_p = tmp / "wf_fdtd_3d.png"
        animate_wavefront(l_room, wf_fdtd_3d, view="3d", style="wavefield", n_frames=12, fps=12, grid_res=100, dpi=80, preview_out=wf_fdtd_3d_p)
        _, _, std_f3 = assert_non_blank_png(wf_fdtd_3d_p)
        check("3D cutaway continuous FDTD wavefield MP4 renders cleanly", wf_fdtd_3d.stat().st_size > 10_000 and std_f3 > 10.0, f"size={wf_fdtd_3d.stat().st_size} std={std_f3:.1f}")

        wf_gif = tmp / "wf.gif"
        animate_wavefront(make_custom_l_baffle_room(compute_rir=False), wf_gif, n_frames=10, fps=10, dpi=72)
        im_wf = Image.open(wf_gif)
        im_wf.seek(0)
        f0 = np.asarray(im_wf.convert("RGB"), dtype=np.float32)
        im_wf.seek(im_wf.n_frames - 1)
        f1 = np.asarray(im_wf.convert("RGB"), dtype=np.float32)
        diff_wf = float(np.mean(np.abs(f1 - f0)))
        check("wavefront GIF (pre-RIR echogram) multi-frame & dynamic", im_wf.n_frames == 10 and diff_wf > 0.2, f"frames={im_wf.n_frames} diff={diff_wf:.2f}")

        orb_gif = tmp / "orb.gif"
        animate_orbit(l_room, orb_gif, n_frames=12, fps=12, dpi=72)
        im_orb = Image.open(orb_gif)
        im_orb.seek(0)
        o0 = np.asarray(im_orb.convert("RGB"), dtype=np.float32)
        im_orb.seek(im_orb.n_frames // 2)
        o1 = np.asarray(im_orb.convert("RGB"), dtype=np.float32)
        diff_orb = float(np.mean(np.abs(o1 - o0)))
        check("orbit GIF multi-frame & rotates cleanly", im_orb.n_frames == 12 and diff_orb > 1.0, f"frames={im_orb.n_frames} diff={diff_orb:.2f}")

        orb_mp4 = tmp / "orb.mp4"
        animate_orbit(l_room, orb_mp4, n_frames=12, fps=12, dpi=72)
        check("orbit MP4 created with ISO ftyp header", orb_mp4.stat().st_size > 10_000 and b"ftyp" in orb_mp4.read_bytes()[:16], f"size={orb_mp4.stat().st_size}")

        # ── 6. Self-contained interactive HTML ───────────────────────
        print("\n[6] Self-contained interactive 3D HTML")
        html_p = tmp / "viewer.html"
        export_interactive_html(l_room, html_p)
        html_txt = html_p.read_text(encoding="utf-8")
        check("HTML file valid & substantial", html_txt.startswith("<!DOCTYPE html>") and len(html_txt) > 15_000, f"{len(html_txt)//1024} KB")
        check("ZERO external http/https CDN URLs", ("http://" not in html_txt) and ("https://" not in html_txt))
        m_json = re.search(r"const SCENE = (\{.*?\});\n", html_txt, re.S)
        parsed = json.loads(m_json.group(1).replace("<\\/", "</")) if m_json else {}
        check("embedded SCENE JSON parses cleanly", len(parsed.get("walls", [])) >= 8 and len(parsed.get("mics", [])) == 3, f"walls={len(parsed.get('walls', []))}")
        if shutil.which("node"):
            m_js = re.search(r"<script>(.*)</script>", html_txt, re.S)
            js_file = tmp / "check.js"
            js_file.write_text(m_js.group(1), encoding="utf-8")
            rn = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
            check("embedded JS passes `node --check`", rn.returncode == 0, rn.stderr.strip() or "clean")

        # ── 7. Standalone synthetic bank manifest & .npz artifacts ───
        print("\n[7] Standalone bank manifest row & .npz artifacts")
        manifest_p, npz_p = make_synthetic_bank_fixture(tmp / "bank_fixture")
        sc_corr = load_manifest_scene(manifest_p, "corridor")
        p_corr = tmp / "manifest_corridor.png"
        visualize_env(sc_corr, p_corr, dpi=100)
        w, h, std = assert_non_blank_png(p_corr)
        check("manifest extreme 32m corridor renders cleanly", w > 500 and std > 5.0, f"{w}x{h} dims={sc_corr.dims.round(1)}")

        p_npz = tmp / "npz_robot_00001.png"
        visualize_env(npz_p, p_npz, dpi=100)
        w, h, std = assert_non_blank_png(p_npz)
        check("saved .npz + sibling manifest renders with RIRs", w > 500 and std > 5.0, f"{w}x{h} std={std:.1f}")

        # ── 8. Integration with hlrir.envs ───────────────────────────
        print("\n[8] Integration with hlrir.envs (EnvironmentScene)")
        from hlrir.envs import build_scene

        for env_name, robot, layout, n_mics in (
            ("l_shaped_apartment", True, "head_ring", 4),
            ("warehouse_aisles", True, "perimeter", 4),
            ("urban_street_canyon", True, "front_linear", 4),
            ("stairwell_atrium", False, None, None),
        ):
            sc_env = build_scene(env_name, seed=42, fs=16000, robot=robot, n_mics=n_mics, layout=layout, compute_rir=True)
            vs = normalize_scene(sc_env)
            p_e = tmp / f"env_{env_name}.png"
            visualize_env(sc_env, p_e, dpi=90)
            w, h, std = assert_non_blank_png(p_e)
            walls_ok = (
                (len(vs.walls) > len(sc_env.room.walls) and any(wl.role in ("robot_chassis", "robot_turret") for wl in vs.walls))
                if robot
                else (len(vs.walls) == len(sc_env.room.walls))
            )
            check(f"hlrir.envs `{env_name}` sheet + metadata", w > 500 and std > 5.0 and walls_ok, f"walls={len(vs.walls)} obs={len(vs.obstacles)}")

        h_env = tmp / "env_apt.html"
        export_interactive_html(
            build_scene("l_shaped_apartment", seed=42, fs=16000, robot=True, n_mics=4, compute_rir=True),
            h_env,
        )
        check("hlrir.envs interactive HTML zero-CDN", h_env.exists() and "http://" not in h_env.read_text())

        sc_st = build_scene("stairwell_atrium", seed=505, fs=16000, robot=False, compute_rir=True)
        st_mp4 = tmp / "st_wf.mp4"
        st_prev = tmp / "st_wf_prev.png"
        animate_wavefront(sc_st, st_mp4, n_frames=12, fps=12, dpi=72, preview_out=st_prev)
        _, _, std_st = assert_non_blank_png(st_prev)
        check(
            "tall stairwell auto-XZ elevation wavefront MP4",
            st_mp4.stat().st_size > 10_000 and b"ftyp" in st_mp4.read_bytes()[:16] and std_st > 10.0,
            f"size={st_mp4.stat().st_size} std={std_st:.1f}",
        )

    print("\n" + ("ALL TESTS PASSED" if all_passed else "SOME TESTS FAILED"))
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    run_tests()
