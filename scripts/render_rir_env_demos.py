#!/usr/bin/env python
"""Generate showcase visualizations, wavefront animations, orbits, and 3D HTML viewers.

Renders a complete portfolio under `docs/figures/rir_viz/` exercising ALL input
modes supported by `hlrir.viz`:
  (a) Raw arbitrary `pyroomacoustics.Room` (custom pentagonal room with baffle)
  (b) ALL 10 realistic `hlrir.envs` scenes — diagnostic sheets AND synchronized
      wavefront propagation MP4s + preview PNGs for all 10!
  (c) Saved bank `.npz` + `manifest.jsonl` loading (auto-uses `--bank_dir` or
      `data/rir_robot_v2` if present, or synthesizes a standalone sample `.npz`
      + manifest in a temp directory when no pre-built bank exists on disk)

Usage:
    .venv/bin/python scripts/render_rir_env_demos.py
    .venv/bin/python scripts/render_rir_env_demos.py --quick --out_dir /tmp/rir_viz_smoke
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyroomacoustics as pra

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hlrir.viz import (
    animate_orbit,
    animate_wavefront,
    export_interactive_html,
    visualize_env,
)

# Curated showcase configs for ALL 10 realistic architectural environments:
# (env_name, seed, robot, layout, n_mics, wf_duration_s, preview_frac, sheet_desc, wf_desc)
ALL_ENV_DEMOS: tuple[tuple[str, int, bool, str | None, int | None, float, float, str, str], ...] = (
    (
        "l_shaped_apartment", 101, True, "top_ring_turret", 6, 0.055, 0.42,
        "Non-convex coupled rooms + doorway partition + 6-mic top-ring robot",
        "Wavefront shoots through open doorway into study wing synced with 6-mic RIR & EDC.",
    ),
    (
        "domestic_kitchen", 707, True, "top_ring_turret", 4, 0.036, 0.34,
        "Hard reflective tiled kitchen with L-counter, fridge block & central island",
        "Dense early wavefront wraps tightly around kitchen island & cabinetry.",
    ),
    (
        "hospital_corridor", 606, True, "perimeter_faces", 4, 0.095, 0.38,
        "Non-convex T-junction hospital corridor + nurse alcove & medical carts",
        "Wavefront turns the T-junction corner past nurse alcove & carts (around-the-corner NLOS).",
    ),
    (
        "warehouse_aisles", 202, True, "perimeter_faces", 4, 0.135, 0.60,
        "High-bay warehouse with 6 stocked pallet racks + 4-mic perimeter robot",
        "Wavefront channels down parallel pallet-rack aisles & casts deep shadows behind racks.",
    ),
    (
        "open_plan_office", 808, True, "perimeter_faces", 6, 0.090, 0.44,
        "Open-plan office with glass conference room & fabric cubicle partitions",
        "Wavefront propagates from conference zone & scatters across mid-height cubicle partitions.",
    ),
    (
        "retail_supermarket", 909, True, "top_ring_turret", 6, 0.115, 0.40,
        "Supermarket floor with parallel shelving gondolas, checkouts & glass storefront",
        "Wavefront weaves between parallel shelving gondolas & checkout counters.",
    ),
    (
        "parking_deck_pillars", 407, True, "top_ring_turret", 6, 0.130, 0.48,
        "Underground concrete parking deck with pillar grid & parked vehicles",
        "Cross-garage wavefront scatters off concrete structural columns & parked vehicles.",
    ),
    (
        "transit_concourse", 1012, True, "front_linear_bar", 4, 0.125, 0.40,
        "Long hard transit concourse with colonnade pillars, ticket kiosk & open track portal",
        "Concourse wavefront scatters off colonnade & kiosk while escaping through the open track portal.",
    ),
    (
        "stairwell_atrium", 505, False, None, None, 0.130, 0.60,
        "18 m vertical concrete stairwell shaft with 4 staggered landing slabs",
        "Side-elevation (XZ) wavefront cascades down the 18 m chimney across staggered landings.",
    ),
    (
        "urban_street_canyon", 303, True, "front_linear_bar", 4, 0.125, 0.40,
        "Semi-outdoor street canyon + anechoic sky + loading canopy + parked truck",
        "Semi-outdoor wavefront reflects off facades & parked truck while escaping open street portals.",
    ),
)

QUICK_ENV_NAMES = frozenset({
    "l_shaped_apartment",
    "warehouse_aisles",
    "stairwell_atrium",
    "urban_street_canyon",
})


def build_custom_pentagon_baffle_room(compute_rir: bool = True) -> pra.Room:
    """Build an arbitrary raw pyroomacoustics pentagonal room + internal baffle."""
    corners = np.array(
        [
            [0.0, 0.0],
            [8.2, 0.0],
            [9.4, 4.0],
            [4.8, 6.8],
            [0.0, 5.2],
        ]
    ).T
    room = pra.Room.from_corners(
        corners,
        fs=16000,
        materials=pra.Material(
            energy_absorption={
                "coeffs": [0.12, 0.16, 0.22, 0.28, 0.34, 0.38, 0.42],
                "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
            },
            scattering=0.18,
        ),
        max_order=2,
        ray_tracing=True,
    )
    room.extrude(
        3.2,
        materials=pra.Material(
            energy_absorption={
                "coeffs": [0.20, 0.28, 0.36, 0.44, 0.50, 0.54, 0.56],
                "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
            },
            scattering=0.15,
        ),
    )
    n_bands = len(room.walls[0].absorption)
    baffle = pra.wall_factory(
        np.array([[4.3, 4.3, 4.3, 4.3], [1.4, 4.1, 4.1, 1.4], [0.0, 0.0, 2.4, 2.4]]),
        np.full(n_bands, 0.14),
        np.full(n_bands, 0.25),
        name="custom_acoustic_baffle",
    )
    room.walls.append(baffle)
    room.add_source([1.7, 2.2, 1.5])
    room.add_microphone_array(
        [
            [6.7, 7.0, 7.0, 6.7],
            [2.4, 2.4, 2.7, 2.7],
            [1.15, 1.15, 1.15, 1.15],
        ]
    )
    if compute_rir:
        room.compute_rir()
    return room


def _render_media_cards(items: list[tuple[str, str, str, str]]) -> str:
    cards = []
    for title, fname, prev_name, desc in items:
        if fname.endswith(".gif"):
            media = f'<img src="{html.escape(fname)}" alt="{html.escape(title)}">'
        else:
            poster = f' poster="{html.escape(prev_name)}"' if prev_name else ""
            media = (
                f'<video controls loop muted playsinline{poster} '
                f'src="{html.escape(fname)}" style="width:100%;border-radius:6px;background:#0f172a;"></video>'
            )
        cards.append(
            f'<div class="card">{media}'
            f'<div class="cap"><b>{html.escape(title)}</b> '
            f'(<a href="{html.escape(fname)}">{html.escape(fname)}</a>)<br>'
            f'<span>{html.escape(desc)}</span></div></div>'
        )
    return "\n".join(cards)


def _write_gallery_index(
    out_dir: Path,
    sheets: list[tuple[str, str, str]],
    wavefronts: list[tuple[str, str, str, str]],
    orbits: list[tuple[str, str, str, str]],
    htmls: list[tuple[str, str, str]],
) -> Path:
    """Write a clean zero-CDN offline HTML index linking all generated demos."""
    sheet_cards = "\n".join(
        f'<div class="card"><a href="{html.escape(fname)}" target="_blank">'
        f'<img src="{html.escape(fname)}" alt="{html.escape(title)}"></a>'
        f'<div class="cap"><b>{html.escape(title)}</b><br><span>{html.escape(desc)}</span></div></div>'
        for title, fname, desc in sheets
    )
    html_links = "\n".join(
        f'<li><a href="{html.escape(fname)}" target="_blank"><b>{html.escape(title)}</b></a> '
        f'— {html.escape(desc)}</li>'
        for title, fname, desc in htmls
    )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>HL-RIR Acoustic Environment Visualizer Showcase</title>
<style>
body {{ margin:0; background:#f1f5f9; color:#0f172a; font:14.5px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
.wrap {{ max-width:1280px; margin:0 auto; padding:28px 20px 60px; }}
h1 {{ margin:0 0 6px; font-size:24px; }}
h2 {{ margin:34px 0 12px; font-size:18px; border-bottom:2px solid #cbd5e1; padding-bottom:5px; }}
.sub {{ color:#475569; margin:0 0 18px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:16px; }}
.card {{ background:#fff; border:1px solid #cbd5e1; border-radius:10px; padding:12px; }}
.card img {{ width:100%; height:auto; border-radius:6px; display:block; border:1px solid #e2e8f0; }}
.cap {{ margin-top:8px; font-size:13px; }}
.cap span {{ color:#475569; font-size:12.5px; }}
a {{ color:#0f766e; text-decoration:none; }}
a:hover {{ text-decoration:underline; }}
ul.viewers {{ background:#fff; border:1px solid #cbd5e1; border-radius:10px; padding:14px 28px; }}
ul.viewers li {{ margin:6px 0; }}
</style>
</head>
<body><div class="wrap">
<h1>HL-RIR Acoustic Environment Visualizer Showcase</h1>
<p class="sub">Generated by <code>scripts/render_rir_env_demos.py</code> using <code>hlrir.viz</code>. Zero external CDN dependencies — works offline from <code>file://</code>.</p>

<h2>Interactive 3D Viewers (Orbit · Cutaway · Material Inspector · Wavefront Scrubber)</h2>
<ul class="viewers">{html_links}</ul>

<h2>Acoustic Wavefront Propagation Animations ({len(wavefronts)} Scenes)</h2>
<div class="grid">{_render_media_cards(wavefronts)}</div>

<h2>3D Architectural Cutaway Orbit Animations ({len(orbits)} Scenes)</h2>
<div class="grid">{_render_media_cards(orbits)}</div>

<h2>Publication-Grade Architectural &amp; Acoustic Diagnostic Sheets ({len(sheets)} Scenes)</h2>
<div class="grid">{sheet_cards}</div>
</div></body></html>
"""
    idx = out_dir / "index.html"
    idx.write_text(doc, encoding="utf-8")
    return idx


def _render_standalone_bank_sample(out_dir: Path, fs: int) -> tuple[str, str, str]:
    """Synthesize a self-contained bank `.npz` + `manifest.jsonl` sample and render it."""
    from hlrir.envs import build_scene

    sc = build_scene(
        "domestic_kitchen", seed=777, fs=fs, robot=True,
        n_mics=4, layout="perimeter_faces", compute_rir=True,
    )
    ma = sc.spec.mic_array
    assert ma is not None and ma.robot_center_xy is not None and ma.chassis_lwh is not None
    # Pack raw room RIRs into standard bank npz format
    def _stack_src(si: int) -> np.ndarray:
        chs = [np.asarray(sc.room.rir[m][si], dtype=np.float32) for m in range(ma.n_mics)]
        ml = max(len(c) for c in chs)
        arr = np.zeros((ma.n_mics, ml), dtype=np.float32)
        for m, c in enumerate(chs):
            arr[m, : len(c)] = c
        return arr

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        npz_dir = td_p / "npz"
        npz_dir.mkdir(parents=True, exist_ok=True)
        npz_p = npz_dir / "robot_sample_00001.npz"
        ev_pos = np.asarray(sc.spec.sources[0].position, dtype=np.float32)
        nz_pos = np.asarray(sc.spec.sources[1].position, dtype=np.float32)
        eg_pos = np.asarray(sc.spec.sources[2].position, dtype=np.float32)
        np.savez(
            npz_p,
            event_rir=_stack_src(0),
            noise_rir=_stack_src(1),
            ego_rir=_stack_src(2),
            room_dim=np.asarray(sc.spec.room_dim, dtype=np.float32),
            mic_coords=np.asarray(ma.positions, dtype=np.float32),
            event_src=ev_pos,
            noise_src=nz_pos,
            ego_src=eg_pos,
            robot_center=np.asarray(ma.robot_center_xy, dtype=np.float32),
        )
        row = {
            "id": "robot_sample_00001",
            "env": sc.spec.env_name,
            "npz": "npz/robot_sample_00001.npz",
            "fs": fs,
            "n_mics": ma.n_mics,
            "array_layout": ma.layout,
            "chassis_lwh": list(ma.chassis_lwh),
            "yaw_deg": float(np.degrees(ma.yaw_rad or 0.0)),
            "materials": sc.spec.materials_used,
            "room_dim": sc.spec.room_dim,
            "mic_coords": ma.positions.tolist(),
            "robot_center": list(ma.robot_center_xy),
            "event_src": ev_pos.tolist(),
            "noise_src": nz_pos.tolist(),
            "ego_src": eg_pos.tolist(),
            "rt60_s": sc.spec.acoustics.rt60_s or 0.8,
        }
        (td_p / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        fname = "sheet_bank_sample.png"
        visualize_env(npz_p, out_dir / fname)
        return (
            "Saved Bank NPZ + Manifest Sample (robot_sample_00001)",
            fname,
            "Demonstrates loading a saved `.npz` + sibling `manifest.jsonl` directly into `visualize_env`.",
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Render hlrir.viz showcase demos.")
    ap.add_argument("--out_dir", type=str, default="docs/figures/rir_viz")
    ap.add_argument("--bank_dir", type=str, default="", help="Optional bank directory with npz/ & manifest.jsonl")
    ap.add_argument("--quick", action="store_true", help="Faster reduced-frame smoke render (4 representative envs)")
    ap.add_argument("--fs", type=int, default=16000, help="Sample rate for live demo scenes")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    n_wf = 28 if args.quick else 84
    n_orb = 20 if args.quick else 64
    fps = 16 if args.quick else 24

    sheets: list[tuple[str, str, str]] = []
    wavefronts: list[tuple[str, str, str, str]] = []
    orbits: list[tuple[str, str, str, str]] = []
    htmls: list[tuple[str, str, str]] = []

    # --- 1. Arbitrary custom raw pyroomacoustics.Room ---
    print("[1/4] Rendering custom raw pyroomacoustics pentagonal room + baffle...")
    custom_room_pre = build_custom_pentagon_baffle_room(compute_rir=False)
    visualize_env(
        custom_room_pre,
        out_dir / "sheet_custom_pentagon_pre_rir.png",
        title="Custom Raw pra.Room — Pentagon + Internal Baffle (Pre-RIR)",
    )
    sheets.append((
        "Custom Raw pra.Room (Pre-RIR)",
        "sheet_custom_pentagon_pre_rir.png",
        "Ad-hoc pentagonal room + custom internal baffle rendered before compute_rir().",
    ))

    custom_room = build_custom_pentagon_baffle_room(compute_rir=True)
    visualize_env(
        custom_room,
        out_dir / "sheet_custom_pentagon_full.png",
        title="Custom Raw pra.Room — Pentagon + Internal Baffle (4-Mic Array)",
    )
    sheets.append((
        "Custom Raw pra.Room (Full RIR)",
        "sheet_custom_pentagon_full.png",
        "Same arbitrary room after compute_rir(): occlusion, Schroeder EDC, ITD/ILD.",
    ))
    export_interactive_html(
        custom_room,
        out_dir / "viewer_custom_pentagon.html",
        title="Custom Raw pra.Room — Pentagon + Baffle",
    )
    htmls.append((
        "Custom Raw pra.Room (Pentagon + Baffle)",
        "viewer_custom_pentagon.html",
        "Interactive 3D cutaway & wavefront scrubber for an ad-hoc pyroomacoustics.Room.",
    ))
    animate_wavefront(
        custom_room,
        out_dir / "wavefront_custom_pentagon.mp4",
        n_frames=n_wf,
        fps=fps,
        title="Custom Pentagon + Baffle",
        preview_out=out_dir / "preview_wavefront_custom_pentagon.png",
        preview_fraction=0.40,
    )
    wavefronts.append((
        "Custom Pentagon + Baffle (Raw pra.Room)",
        "wavefront_custom_pentagon.mp4",
        "preview_wavefront_custom_pentagon.png",
        "Direct wavefront shadows behind the custom baffle & bounces around the pentagon.",
    ))

    # --- 2. Realistic environments from hlrir.envs (ALL 10 in full run) ---
    selected_demos = [
        d for d in ALL_ENV_DEMOS
        if (not args.quick) or (d[0] in QUICK_ENV_NAMES)
    ]
    print(f"[2/4] Rendering {len(selected_demos)} realistic environments (sheets + wavefront MP4s)...")
    try:
        from hlrir.envs import build_scene

        built_scenes = {}
        for env_name, seed, robot, layout, n_mics, wf_dur, prev_frac, sheet_desc, wf_desc in selected_demos:
            t0 = time.time()
            sc = build_scene(
                env_name, seed=seed, fs=args.fs, robot=robot,
                n_mics=n_mics, layout=layout, compute_rir=True,
            )
            built_scenes[env_name] = sc

            sheet_fname = f"sheet_{env_name}.png"
            visualize_env(sc, out_dir / sheet_fname)
            sheets.append((sc.title, sheet_fname, sheet_desc))

            wf_fname = f"wavefront_{env_name}.mp4"
            prev_fname = f"preview_wavefront_{env_name}.png"
            animate_wavefront(
                sc,
                out_dir / wf_fname,
                duration_s=wf_dur,
                n_frames=n_wf,
                fps=fps,
                preview_out=out_dir / prev_fname,
                preview_fraction=prev_frac,
            )
            wavefronts.append((sc.title, wf_fname, prev_fname, wf_desc))
            print(f"  [env] {env_name:22s} sheet + wavefront MP4 ({time.time() - t0:.2f}s)")

        # Interactive HTML viewers for hero environments
        for env_name, desc in (
            ("l_shaped_apartment", "Coupled non-convex L-shaped apartment with doorway & 6-mic robot."),
            ("warehouse_aisles", "High-bay cluttered warehouse with pallet rack aisles & 4-mic robot."),
            ("urban_street_canyon", "Semi-outdoor street canyon with open sky, canopy & parked truck."),
        ):
            if env_name in built_scenes:
                sc = built_scenes[env_name]
                hname = f"viewer_{env_name}.html"
                export_interactive_html(sc, out_dir / hname)
                htmls.append((sc.title, hname, desc))

        # --- 3. Hero 3D Architectural Orbit Animations (GIF + MP4) ---
        print("[3/4] Rendering hero 3D architectural orbit animations (MP4 + GIF)...")
        if "l_shaped_apartment" in built_scenes:
            sc_apt = built_scenes["l_shaped_apartment"]
            animate_orbit(
                sc_apt,
                out_dir / "orbit_l_shaped_apartment.gif",
                n_frames=n_orb,
                fps=min(fps, 18),
                preview_out=out_dir / "preview_orbit_l_shaped_apartment.png",
                preview_fraction=0.22,
            )
            orbits.append((
                "L-Shaped Apartment (GIF)",
                "orbit_l_shaped_apartment.gif",
                "preview_orbit_l_shaped_apartment.png",
                "360° cutaway turntable showing doorway lintel, furniture, robot & specular paths.",
            ))

        if "warehouse_aisles" in built_scenes:
            sc_wh = built_scenes["warehouse_aisles"]
            animate_orbit(
                sc_wh,
                out_dir / "orbit_warehouse_aisles.mp4",
                n_frames=n_orb,
                fps=fps,
                preview_out=out_dir / "preview_orbit_warehouse_aisles.png",
                preview_fraction=0.18,
            )
            orbits.append((
                "Warehouse Fulfillment Aisles (MP4)",
                "orbit_warehouse_aisles.mp4",
                "preview_orbit_warehouse_aisles.png",
                "Smooth 360° cutaway orbit around 6 stocked pallet racks & occluded direct ray.",
            ))

        if (not args.quick) and ("stairwell_atrium" in built_scenes):
            sc_st = built_scenes["stairwell_atrium"]
            animate_orbit(
                sc_st,
                out_dir / "orbit_stairwell_atrium.mp4",
                n_frames=n_orb,
                fps=fps,
                preview_out=out_dir / "preview_orbit_stairwell_atrium.png",
                preview_fraction=0.25,
            )
            orbits.append((
                "Vertical Stairwell Atrium (MP4)",
                "orbit_stairwell_atrium.mp4",
                "preview_orbit_stairwell_atrium.png",
                "360° orbit of the 18 m concrete shaft & staggered landings.",
            ))
    except ImportError as exc:
        print(f"  [warn] hlrir.envs not available ({exc}); skipping env demos.")

    # --- 4. Saved bank .npz + manifest demos (standalone) ---
    print("[4/4] Rendering saved bank .npz + manifest demo...")
    bank_candidates = [Path(args.bank_dir)] if args.bank_dir else [REPO_ROOT / "data" / "rir_robot_v2"]
    rendered_bank = False
    for bdir in bank_candidates:
        npz_dir = bdir / "npz"
        if npz_dir.exists():
            npzs = sorted(npz_dir.glob("*.npz"))[:2]
            for npz_p in npzs:
                fname = f"sheet_bank_{npz_p.stem}.png"
                visualize_env(npz_p, out_dir / fname)
                sheets.append((
                    f"Saved Bank NPZ ({npz_p.stem})",
                    fname,
                    f"Loaded directly from `{npz_p.name}` + paired `manifest.jsonl`.",
                ))
                rendered_bank = True
            if rendered_bank:
                break
    if not rendered_bank:
        try:
            sheets.append(_render_standalone_bank_sample(out_dir, args.fs))
        except Exception as exc:
            print(f"  [warn] standalone bank sample skipped ({exc})")

    idx_path = _write_gallery_index(out_dir, sheets, wavefronts, orbits, htmls)
    elapsed = time.time() - t_start
    print(
        f"[done] Rendered {len(sheets)} sheets, {len(wavefronts)} wavefront MP4s, "
        f"{len(orbits)} 3D orbits, {len(htmls)} interactive viewers -> {idx_path} ({elapsed:.1f}s)"
    )


if __name__ == "__main__":
    main()
