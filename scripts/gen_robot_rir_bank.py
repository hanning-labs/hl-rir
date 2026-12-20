#!/usr/bin/env python
"""Generate a robot mic-array RIR bank (N-channel, spatially coherent).

Backed by `hlrir.envs` — operates across the 10 realistic architectural
environments (`l_shaped_apartment`, `domestic_kitchen`, `hospital_corridor`,
`warehouse_aisles`, `open_plan_office`, `retail_supermarket`,
`parking_deck_pillars`, `transit_concourse`, `stairwell_atrium`,
`urban_street_canyon`) with full physics & DSP safeguards:
  - Rotated 3D chassis & turret boxes aligned with `yaw_rad` and mic layouts.
  - Closed 6-face inward-into-solid (= air-outward) normals on all obstacles,
    chassis, and turret for accurate polygonal ISM visibility/reflections and RT
    scattering/ILD.
  - Raised chassis wheel clearance (`0.06..0.10 m`) with open-air underbody
    `ego_src` coupling naturally into room reverberation.
  - Shared per-robot `CavityFilterSpec` applied identically to `event_rir`,
    `noise_rir`, and `ego_rir`.
  - Deterministic geometric earliest-arrival onset alignment (`t_min_s`)
    preserving full `fdl2` pre-ringing, deep-NLOS normalization guard, optical-
    shadow low-pass diffraction bypass, and `9.0 ms` direct RMS window.
  - Calibrated RT60s, dynamic `time_thres`, robot `receiver_radius <= 0.20 m`,
    flat 16 kHz material clamping, exact yaw-aware polygon/OBB clearance, and
    true anechoic `alpha=1.0` semi-outdoor hybrid RT+ISM.

Output layout (100% compatible with `hlsed.spatial.augment_mono_with_n_ch_rir`
and `hlsed.onthe_fly.OpenEndedSEDataset`):

    <out_dir>/
      npz/robot_<idx:05d>.npz     event_rir (N, L_e), noise_rir (N, L_n),
                                  ego_rir (N, L_g), room/mic/source geometry
      manifest.jsonl              one row per room (all metadata)
      README.md                   provenance (rewritten from full manifest)

Usage:
    .venv/bin/python scripts/gen_robot_rir_bank.py \
        --out_dir data/rir_robot_v2 --rooms 2000 --fs 32000 \
        --workers 8 --seed 2027
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyroomacoustics as pra

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hlrir.envs import (  # noqa: E402
    ALL_ENVS,
    CENTER_FREQS,
    ENV_CATEGORIES,
    ENV_INFOS,
    build_scene,
    list_envs,
    process_n_ch_rir,
    sample_cavity_filter,
    sample_perimeter_points,
)

DESIGN_VERSION = 2
GENERATOR_TAG = "robot_v2"

# All 10 realistic architectural environments (including ray-traced semi-outdoor)
ROBOT_ENVS: tuple[str, ...] = ALL_ENVS

# Helper alias
_sample_perimeter_points = sample_perimeter_points


def generate_task(task):
    """One robot-room task: (rid, idx, fs, out_dir, base_seed, envs) -> manifest row."""
    rid, idx, fs, out_dir, base_seed, envs = task
    seed_used = int(base_seed) + int(idx)
    rng = np.random.default_rng(seed=seed_used)

    env = str(rng.choice(list(envs)))
    n_mics = int(rng.integers(2, 9))

    scene = build_scene(
        env,
        seed=seed_used,
        fs=fs,
        robot=True,
        n_mics=n_mics,
        compute_rir=True,
        rng=rng,
    )
    room = scene.room
    spec = scene.spec
    mic_arr = spec.mic_array
    assert mic_arr is not None

    mic_coords = np.asarray(mic_arr.positions, dtype=float)
    event_src = list(spec.sources[0].position)
    noise_src = list(spec.sources[1].position)
    ego_src = list(spec.sources[2].position)

    event_raw = [room.rir[m][0] for m in range(n_mics)]
    noise_raw = [room.rir[m][1] for m in range(n_mics)]
    ego_raw = [room.rir[m][2] for m in range(n_mics)]

    # Sample ONE physical per-mic cavity/mesh filter bank per robot and reuse across all paths
    cavity_spec = sample_cavity_filter(n_mics, fs, rng)

    t_ev = scene.min_propagation_time_s(0)
    t_nz = scene.min_propagation_time_s(1)
    t_eg = scene.min_propagation_time_s(2)

    event_rir = process_n_ch_rir(
        event_raw, fs, apply_cavity=True, cavity_spec=cavity_spec, t_min_s=t_ev
    ).astype(np.float32)
    noise_rir = process_n_ch_rir(
        noise_raw, fs, apply_cavity=True, cavity_spec=cavity_spec, t_min_s=t_nz
    ).astype(np.float32)
    ego_rir = process_n_ch_rir(
        ego_raw, fs, apply_cavity=True, cavity_spec=cavity_spec, t_min_s=t_eg
    ).astype(np.float32)

    rt60 = float(spec.acoustics.rt60_s or 0.0)
    room_dim = spec.room_dim
    robot_center = list(mic_arr.robot_center_xy or (0.0, 0.0))

    npz_rel = os.path.join("npz", f"{rid}.npz")
    np.savez_compressed(
        os.path.join(out_dir, npz_rel),
        event_rir=event_rir,
        noise_rir=noise_rir,
        ego_rir=ego_rir,
        room_dim=np.array(room_dim, dtype=np.float32),
        footprint_xy=np.array(spec.footprint_xy, dtype=np.float32),
        mic_coords=np.array(mic_coords, dtype=np.float32),
        event_src=np.array(event_src, dtype=np.float32),
        noise_src=np.array(noise_src, dtype=np.float32),
        ego_src=np.array(ego_src, dtype=np.float32),
        robot_center=np.array(robot_center, dtype=np.float32),
        array_layout=np.array(mic_arr.layout),
    )

    def dist(src):
        d = np.linalg.norm(mic_coords - np.asarray(src, dtype=float)[None, :], axis=1)
        return round(float(np.min(d)), 2), round(float(np.median(d)), 2)

    ev_dmin, ev_dmed = dist(event_src)
    return {
        "id": rid,
        "generator": GENERATOR_TAG,
        "design_version": DESIGN_VERSION,
        "env": env,
        "category": spec.category,
        "npz": npz_rel,
        "fs": fs,
        "n_mics": n_mics,
        "array_layout": mic_arr.layout,
        "chassis_lwh": [round(float(v), 3) for v in (mic_arr.chassis_lwh or (0.0, 0.0, 0.0))],
        "chassis_z_clearance": (
            round(float(mic_arr.chassis_z_clearance), 3)
            if mic_arr.chassis_z_clearance is not None
            else None
        ),
        "turret_w": round(float(mic_arr.turret_w), 3) if mic_arr.turret_w is not None else None,
        "turret_h": round(float(mic_arr.turret_h), 3) if mic_arr.turret_h is not None else None,
        "ring_radius": (
            round(float(mic_arr.ring_radius), 3) if mic_arr.ring_radius is not None else None
        ),
        "yaw_deg": round(float(np.degrees(mic_arr.yaw_rad or 0.0)), 1),
        "materials": spec.materials_used,
        "room_dim": [round(float(v), 2) for v in room_dim],
        "is_convex": bool(spec.is_convex),
        "n_obstacles": len(spec.obstacles),
        "mic_coords": [[round(float(v), 3) for v in m] for m in mic_coords],
        "robot_center": [round(float(v), 3) for v in robot_center],
        "event_src": [round(float(v), 3) for v in event_src],
        "noise_src": [round(float(v), 3) for v in noise_src],
        "ego_src": [round(float(v), 3) for v in ego_src],
        "event_dist_m": {"min": ev_dmin, "median": ev_dmed},
        "rt60_s": round(rt60, 3),
        "rir_lengths": {
            "event": int(event_rir.shape[1]),
            "noise": int(noise_rir.shape[1]),
            "ego": int(ego_rir.shape[1]),
        },
        "seed": seed_used,
    }


def _task_wrapper(task):
    try:
        return generate_task(task), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"


def _check_design_version(out_dir):
    manifest_path = os.path.join(out_dir, "manifest.jsonl")
    if not os.path.exists(manifest_path):
        return
    with open(manifest_path) as f:
        line = f.readline().strip()
    if not line:
        return
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        row = {}
    if row.get("generator") != GENERATOR_TAG:
        raise SystemExit(
            f"ERROR: {manifest_path} exists but its manifest rows are "
            f"generator={row.get('generator')!r} (not {GENERATOR_TAG!r}). "
            f"Do not mix generator designs in one bank; point --out_dir at a fresh directory."
        )


def write_readme(rows, out_dir, seed, fs):
    """Write provenance README.md from the full manifest (all rows, incl. resumed)."""
    layouts = Counter(r["array_layout"] for r in rows)
    nmics = Counter(r["n_mics"] for r in rows)
    envs = Counter(r["env"] for r in rows)
    ev_len = [r["rir_lengths"]["event"] for r in rows]
    a = np.asarray(ev_len, dtype=float)
    length_str = (
        f"min {int(a.min())}, median {int(np.median(a))}, max {int(a.max())}"
        if len(a)
        else "n/a"
    )
    lines = [
        f"# Robot mic-array RIR bank (`{GENERATOR_TAG}`)",
        "",
        f"- **Generated**: {time.strftime('%Y-%m-%d %H:%M', time.localtime())} "
        "(rewritten from full manifest on every run)",
        "- **Generator**: `scripts/gen_robot_rir_bank.py` via `hlrir.envs` "
        "(10 realistic architectural environments; rotated oriented-box chassis/turret "
        "with inward air-outward normals, raised underbody clearance for open-air ego "
        "radiation, shared per-robot cavity/mesh filter bank, geometric onset alignment "
        "preserving full `fdl2` pre-ringing).",
        f"- **pyroomacoustics**: {pra.__version__} (polygonal `libroom.Room` hybrid "
        "ISM + ray tracing: both ISM visibility/reflections and RT scattering see "
        "oriented room obstacles, robot chassis, and turret).",
        f"- **fs**: {fs} Hz | **base seed**: {seed} (per-room seed = seed + idx)",
        f"- **Rooms**: {len(rows)}",
        "",
        "## Contents",
        "",
        "Each `npz/robot_<idx:05d>.npz` contains:",
        "",
        "- `event_rir` (N, L_e), `noise_rir` (N, L_n), `ego_rir` (N, L_g): "
        "processed RIRs for ALL N mics (shared per-robot housing cavity resonance + "
        "mesh low-pass with ±4% per-channel tolerance; deterministic geometric onset "
        "alignment preserving ITDs and `fdl2` pre-ringing; array-wide 9 ms direct RMS "
        "normalization preserving ILDs; -60 dB trailing trim).",
        "- Geometry: `room_dim`, `footprint_xy`, `mic_coords` (N, 3), `event_src`, "
        "`noise_src`, `ego_src`, `robot_center`, `array_layout`.",
        "",
        "Consume with `hlsed.spatial.augment_mono_with_n_ch_rir`.",
        "",
        "## Distributions",
        "",
        "- **Layouts**: " + ", ".join(f"{k}: {v}" for k, v in sorted(layouts.items())),
        "- **n_mics**: " + ", ".join(f"{k}: {v}" for k, v in sorted(nmics.items())),
        "- **Envs**: " + ", ".join(f"{k}: {v}" for k, v in sorted(envs.items())),
        f"- **Event RIR length** (samples): {length_str}",
        "",
    ]
    with open(os.path.join(out_dir, "README.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"[readme] wrote {os.path.join(out_dir, 'README.md')}")


def _parse_envs_arg(envs_arg: str | None) -> tuple[str, ...]:
    if not envs_arg or envs_arg == "all":
        return ROBOT_ENVS
    if envs_arg in ENV_CATEGORIES:
        return tuple(list_envs(envs_arg))
    return tuple(e.strip() for e in envs_arg.split(",") if e.strip())


def main():
    parser = argparse.ArgumentParser(
        description=(
            f"Generate robot mic-array RIR bank ({GENERATOR_TAG}) across the 10 "
            "realistic architectural environments."
        )
    )
    parser.add_argument("--out_dir", type=str, default="data/rir_robot_v2")
    parser.add_argument("--fs", type=int, default=32000)
    parser.add_argument(
        "--rooms",
        type=int,
        default=200,
        help="Total rooms (env sampled uniformly per room; default 200)",
    )
    parser.add_argument(
        "--envs",
        type=str,
        default=None,
        help=(
            "Comma-separated env subset, 'all' (default: all 10 realistic envs), "
            f"or a category ({', '.join(ENV_CATEGORIES)})"
        ),
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--idx_start",
        type=int,
        default=0,
        help="First room id index for disjoint multi-batch runs",
    )
    args = parser.parse_args()

    envs = _parse_envs_arg(args.envs)
    unknown = [e for e in envs if e not in ENV_INFOS]
    if unknown:
        parser.error(f"unknown envs: {unknown}")
    if args.rooms <= 0:
        parser.error("--rooms must be > 0")

    _check_design_version(args.out_dir)
    os.makedirs(os.path.join(args.out_dir, "npz"), exist_ok=True)

    tasks = []
    skipped = 0
    for idx in range(args.idx_start, args.idx_start + args.rooms):
        rid = f"robot_{idx:05d}"
        if os.path.exists(os.path.join(args.out_dir, "npz", f"{rid}.npz")):
            skipped += 1
            continue
        tasks.append((rid, idx, args.fs, args.out_dir, args.seed, envs))

    print(
        f"[start] pra {pra.__version__} generator {GENERATOR_TAG} | rooms={args.rooms} "
        f"to_generate={len(tasks)} already_present={skipped} workers={args.workers} "
        f"fs={args.fs} seed={args.seed} envs={len(envs)}"
    )

    manifest_path = os.path.join(args.out_dir, "manifest.jsonl")
    done = 0
    failures = []
    t0 = time.time()
    with open(manifest_path, "a") as mf, ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_task_wrapper, t): t for t in tasks}
        for fut in as_completed(futures):
            row, err = fut.result()
            done += 1
            if row is None:
                t = futures[fut]
                failures.append((t[0], err))
                print(f"[fail] {t[0]}: {err.splitlines()[0]}", file=sys.stderr)
            else:
                mf.write(json.dumps(row) + "\n")
            if done % 10 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-9)
                print(
                    f"[progress] {done}/{len(tasks)} done, {len(failures)} failures, "
                    f"{rate:.2f} rooms/s",
                    flush=True,
                )
        mf.flush()
        os.fsync(mf.fileno())

    rows = []
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    write_readme(rows, args.out_dir, args.seed, args.fs)

    elapsed = time.time() - t0
    print(
        f"[done] generated={done - len(failures)} skipped={skipped} "
        f"failures={len(failures)} wall={elapsed / 60:.1f} min"
    )
    if failures:
        fail_path = os.path.join(args.out_dir, "failures.log")
        with open(fail_path, "a") as f:
            for rid, err in failures:
                f.write(f"=== {rid} ===\n{err}\n")
        print(f"[done] failure details appended to {fail_path}")


if __name__ == "__main__":
    main()
