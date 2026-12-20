#!/usr/bin/env python
"""Generate a synthetic multi-environment mono RIR bank for SED augmentation.

Backed by `hlrir.envs` — generates RIRs across the 10 realistic architectural
environments (`l_shaped_apartment`, `domestic_kitchen`, `hospital_corridor`,
`warehouse_aisles`, `open_plan_office`, `retail_supermarket`,
`parking_deck_pillars`, `transit_concourse`, `stairwell_atrium`,
`urban_street_canyon`) with full physics & DSP safeguards:
  - Non-convex polygonal rooms, doorways, partitions, racks, pillars, vehicles,
    landings, and semi-outdoor canopies with inward (= air-outward) normals.
  - Deterministic geometric onset alignment preserving full `fdl2` pre-ringing
    plus deep-NLOS normalization guard.
  - Realistic calibrated RT60s, dynamic `time_thres`, flat 16 kHz material
    padding + `[0.01, 0.98]` post-resample clipping, true anechoic `alpha=1.0`
    open sky, min source-mic clearance, and full-manifest `summary.csv` on resume.

Output layout:

    <out_dir>/
      wav/<env_type>/<env_type>_<idx:05d>.wav   event-path RIR, 32 kHz mono float32 WAV
      npz/<env_type>/<env_type>_<idx:05d>.npz   sidecar: noise-path RIR + geometry
      manifest.jsonl                            one row per RIR (all metadata)
      summary.csv                               per-env aggregate stats (full manifest)

Usage:
    # All 10 realistic architectural environments (default counts):
    .venv/bin/python scripts/gen_synth_rir_bank.py --out_dir data/rir_synth_v3

    # Subset by category or explicit list:
    .venv/bin/python scripts/gen_synth_rir_bank.py --out_dir /tmp/rir_smoke \
        --only_envs l_shaped_apartment,warehouse_aisles --l_shaped_apartment 2 --warehouse_aisles 2
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyroomacoustics as pra

# Allow direct script execution without editable install on sys.path.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hlrir.envs import (  # noqa: E402
    ALL_ENVS,
    CENTER_FREQS,
    DB_ABSORPTION,
    DB_SCATTER_KEYS,
    DB_SCATTERING,
    DEFAULT_ROLE_POOLS,
    ENV_BUILDERS,
    ENV_CATEGORIES,
    ENV_INFOS,
    ENV_OFFSETS,
    SURFACE_PRESETS,
    build_scene,
    list_envs,
    make_material,
    pick,
    process_mono_rir,
)

DESIGN_VERSION = 3

# Export for callers inspecting BUILDERS
BUILDERS = ENV_BUILDERS

# Per-env default counts across all 10 realistic architectural environments
ENV_DEFAULT_COUNTS: dict[str, int] = {
    env: int(ENV_INFOS[env].default_count) for env in ALL_ENVS
}


def write_float_wav(path: str, fs: int, x: np.ndarray) -> None:
    """Minimal deterministic 32-bit-IEEE-float mono WAV writer (zero timestamp chunks)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    data = x.tobytes()
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + len(data)))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<IHHIIHH", 16, 3, 1, fs, fs * 4, 4, 32))
        f.write(b"data")
        f.write(struct.pack("<I", len(data)))
        f.write(data)


def process_rir(
    raw_rir: np.ndarray, fs: int, *, t_min_s: float | None = None
) -> tuple[np.ndarray, float]:
    """Process a single-channel RIR with geometric onset alignment when `t_min_s` is given."""
    return process_mono_rir(raw_rir, fs, t_min_s=t_min_s)


def generate_task(task):
    """One mono RIR task: (rid, env_type, idx, fs, out_dir, base_seed) -> manifest row."""
    rid, env_type, idx, fs, out_dir, base_seed = task
    seed_used = int(base_seed) + int(ENV_OFFSETS[env_type]) + int(idx)

    scene = build_scene(
        env_type,
        seed=seed_used,
        fs=fs,
        robot=False,
        compute_rir=True,
    )
    room = scene.room
    spec = scene.spec
    room_dim = spec.room_dim
    mic_pos = spec.mic_array.positions[0].tolist()
    event_src = list(spec.sources[0].position)
    noise_src = list(spec.sources[1].position)

    t_event_s = scene.min_propagation_time_s(0)
    t_noise_s = scene.min_propagation_time_s(1)
    event_rir, event_drr_db = process_rir(room.rir[0][0], fs, t_min_s=t_event_s)
    noise_rir, noise_drr_db = process_rir(room.rir[0][1], fs, t_min_s=t_noise_s)

    rt60 = float(spec.acoustics.rt60_s or 0.0)

    wav_rel = os.path.join("wav", env_type, f"{env_type}_{idx:05d}.wav")
    wav_path = os.path.join(out_dir, wav_rel)
    write_float_wav(wav_path, fs, event_rir)

    no_npz = bool(os.environ.get("HLSED_NO_NPZ"))
    npz_rel = os.path.join("npz", env_type, f"{env_type}_{idx:05d}.npz")
    npz_path = os.path.join(out_dir, npz_rel)
    if not no_npz:
        np.savez_compressed(
            npz_path,
            noise_rir=noise_rir,
            room_dim=np.array(room_dim, dtype=np.float32),
            footprint_xy=np.array(spec.footprint_xy, dtype=np.float32),
            mic_pos=np.array(mic_pos, dtype=np.float32),
            event_src=np.array(event_src, dtype=np.float32),
            noise_src=np.array(noise_src, dtype=np.float32),
        )
        npz_rel_out = os.path.relpath(npz_path, out_dir)
    else:
        npz_rel_out = None

    event_dist = float(np.linalg.norm(np.array(mic_pos) - np.array(event_src)))
    return {
        "id": f"{env_type}_{idx:05d}",
        "design_version": DESIGN_VERSION,
        "env": env_type,
        "category": spec.category,
        "wav": wav_rel,
        "npz": npz_rel_out,
        "fs": fs,
        "materials": spec.materials_used,
        "length_m": round(room_dim[0], 2),
        "width_m": round(room_dim[1], 2),
        "height_m": round(room_dim[2], 2),
        "is_convex": bool(spec.is_convex),
        "n_obstacles": len(spec.obstacles),
        "mic_pos": [round(float(v), 3) for v in mic_pos],
        "event_src": [round(float(v), 3) for v in event_src],
        "noise_src": [round(float(v), 3) for v in noise_src],
        "event_dist_m": round(event_dist, 2),
        "rt60_s": round(rt60, 3),
        "event_drr_db": round(event_drr_db, 2),
        "noise_drr_db": round(noise_drr_db, 2),
        "n_samples": len(event_rir),
        "duration_s": round(len(event_rir) / fs, 3),
        "seed": seed_used,
    }


def _task_wrapper(task):
    try:
        return generate_task(task), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"


def _percentile_stats(values):
    a = np.asarray(values, dtype=float)
    if len(a) == 0:
        return {"min": "", "p50": "", "max": ""}
    return {
        "min": round(float(np.min(a)), 3),
        "p50": round(float(np.median(a)), 3),
        "max": round(float(np.max(a)), 3),
    }


def _load_manifest_rows(manifest_path: str) -> list[dict]:
    rows: list[dict] = []
    if not os.path.exists(manifest_path):
        return rows
    with open(manifest_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_summary(rows, out_dir):
    """Write summary.csv with per-env aggregate stats across the full manifest."""
    envs = sorted({r["env"] for r in rows})
    path = os.path.join(out_dir, "summary.csv")
    fields = [
        "env",
        "n",
        "rt60_s_min",
        "rt60_s_p50",
        "rt60_s_max",
        "event_drr_db_min",
        "event_drr_db_p50",
        "event_drr_db_max",
        "event_dist_m_min",
        "event_dist_m_p50",
        "event_dist_m_max",
        "duration_s_min",
        "duration_s_p50",
        "duration_s_max",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for env in envs:
            env_rows = [r for r in rows if r["env"] == env]
            rt60 = _percentile_stats([r["rt60_s"] for r in env_rows])
            drr = _percentile_stats([r["event_drr_db"] for r in env_rows])
            dist = _percentile_stats([r["event_dist_m"] for r in env_rows])
            dur = _percentile_stats([r["duration_s"] for r in env_rows])
            w.writerow(
                {
                    "env": env,
                    "n": len(env_rows),
                    "rt60_s_min": rt60["min"],
                    "rt60_s_p50": rt60["p50"],
                    "rt60_s_max": rt60["max"],
                    "event_drr_db_min": drr["min"],
                    "event_drr_db_p50": drr["p50"],
                    "event_drr_db_max": drr["max"],
                    "event_dist_m_min": dist["min"],
                    "event_dist_m_p50": dist["p50"],
                    "event_dist_m_max": dist["max"],
                    "duration_s_min": dur["min"],
                    "duration_s_p50": dur["p50"],
                    "duration_s_max": dur["max"],
                }
            )
    print(f"[summary] wrote {path}")
    for env in envs:
        env_rows = [r for r in rows if r["env"] == env]
        rt60 = _percentile_stats([r["rt60_s"] for r in env_rows])
        drr = _percentile_stats([r["event_drr_db"] for r in env_rows])
        dur = _percentile_stats([r["duration_s"] for r in env_rows])
        print(f"[summary] {env}: n={len(env_rows)} rt60={rt60} drr={drr} dur={dur}")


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
    if row.get("design_version") != DESIGN_VERSION:
        raise SystemExit(
            f"ERROR: {manifest_path} exists but its manifest rows are "
            f"design_version={row.get('design_version')} (not {DESIGN_VERSION}). "
            f"Point --out_dir at a fresh directory."
        )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate multi-environment mono RIR bank across the 10 realistic "
            "architectural environments."
        )
    )
    parser.add_argument("--out_dir", type=str, default="data/rir_synth_v3")
    parser.add_argument(
        "--fs",
        type=int,
        default=32000,
        help="Sample rate (default 32000: repo pipeline runs at 32 kHz)",
    )
    parser.add_argument(
        "--only_envs",
        type=str,
        default=None,
        help=(
            "Optional comma-separated subset of envs, 'all', or a category "
            f"({', '.join(ENV_CATEGORIES)})"
        ),
    )
    for env, default in ENV_DEFAULT_COUNTS.items():
        parser.add_argument(
            f"--{env}",
            type=int,
            default=None,
            help=f"Number of {env.replace('_', ' ')} rooms (default {default}; 0 disables)",
        )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    allowed: set[str] | None = None
    if args.only_envs:
        if args.only_envs == "all":
            allowed = set(ALL_ENVS)
        elif args.only_envs in ENV_CATEGORIES:
            allowed = set(list_envs(args.only_envs))
        else:
            req = [e.strip() for e in args.only_envs.split(",") if e.strip()]
            bad = [e for e in req if e not in ENV_INFOS]
            if bad:
                parser.error(f"unknown envs in --only_envs: {bad}")
            allowed = set(req)

    counts: dict[str, int] = {}
    for env in ALL_ENVS:
        cli_val = getattr(args, env)
        n = int(cli_val) if cli_val is not None else int(ENV_DEFAULT_COUNTS[env])
        if allowed is not None and env not in allowed:
            n = 0
        if n > 0:
            counts[env] = n

    if not counts:
        parser.error("no envs selected: every count is 0")

    _check_design_version(args.out_dir)

    tasks = []
    skipped = 0
    for env_type, count in counts.items():
        wav_sub = os.path.join(args.out_dir, "wav", env_type)
        npz_sub = os.path.join(args.out_dir, "npz", env_type)
        os.makedirs(wav_sub, exist_ok=True)
        os.makedirs(npz_sub, exist_ok=True)
        for idx in range(count):
            rid = f"{env_type}_{idx:05d}"
            wav_path = os.path.join(wav_sub, f"{rid}.wav")
            npz_path = os.path.join(npz_sub, f"{rid}.npz")
            wav_ok = os.path.exists(wav_path)
            npz_ok = bool(os.environ.get("HLSED_NO_NPZ")) or os.path.exists(npz_path)
            if wav_ok and npz_ok:
                skipped += 1
                continue
            tasks.append((rid, env_type, idx, args.fs, args.out_dir, args.seed))

    total = sum(counts.values())
    print(
        f"[start] pra {pra.__version__} design v{DESIGN_VERSION} | total={total} "
        f"to_generate={len(tasks)} already_present={skipped} workers={args.workers} "
        f"fs={args.fs} seed={args.seed} envs={len(counts)}"
    )

    manifest_path = os.path.join(args.out_dir, "manifest.jsonl")
    new_rows = []
    failures = []
    done = 0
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
                new_rows.append(row)
            if done % 25 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-9)
                eta = (len(tasks) - done) / max(rate, 1e-9)
                print(
                    f"[progress] {done}/{len(tasks)} done, {len(failures)} failures, "
                    f"{rate:.2f} RIR/s, ETA {eta / 60:.1f} min",
                    flush=True,
                )
        mf.flush()
        os.fsync(mf.fileno())

    elapsed = time.time() - t0
    print(
        f"[done] generated={len(new_rows)} skipped={skipped} failures={len(failures)} "
        f"wall={elapsed / 60:.1f} min"
    )
    if failures:
        fail_path = os.path.join(args.out_dir, "failures.log")
        with open(fail_path, "a") as f:
            for rid, err in failures:
                f.write(f"=== {rid} ===\n{err}\n")
        print(f"[done] failure details appended to {fail_path}")

    all_rows = _load_manifest_rows(manifest_path)
    if all_rows:
        write_summary(all_rows, args.out_dir)


if __name__ == "__main__":
    main()
