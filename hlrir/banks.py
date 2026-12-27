"""Packaged mono (`v3`) and robot N-mic (`robot_v2`) RIR bank generators.

Deterministic per `(seed, idx)` (or `(seed, env, idx)`), resumable by output
file existence, and emitting WAV/NPZ/manifest schemas directly consumable by
`hl-sed`'s `hlsed.spatial` and `hlsed.onthe_fly`.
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
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Sequence

import numpy as np
import pyroomacoustics as pra

from hlrir.envs import (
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
    ROBOT_FORM_FACTORS,
    ROBOT_PROFILES,
    SURFACE_PRESETS,
    build_scene,
    compute_source_doa,
    list_envs,
    make_material,
    pick,
    process_mono_rir,
    process_n_ch_rir,
    sample_housing_filter,
    sample_perimeter_points,
)

# ---------------------------------------------------------------------------
# Mono synthetic RIR bank generator (DESIGN_VERSION = 3)
# ---------------------------------------------------------------------------

SYNTH_DESIGN_VERSION = 3
BUILDERS = ENV_BUILDERS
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


def generate_synth_task(task):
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
    ev_doa = compute_source_doa(event_src, np.asarray([mic_pos], dtype=float), yaw_rad=0.0)
    nz_doa = compute_source_doa(noise_src, np.asarray([mic_pos], dtype=float), yaw_rad=0.0)
    if not no_npz:
        np.savez_compressed(
            npz_path,
            noise_rir=noise_rir,
            room_dim=np.array(room_dim, dtype=np.float32),
            footprint_xy=np.array(spec.footprint_xy, dtype=np.float32),
            mic_pos=np.array(mic_pos, dtype=np.float32),
            event_src=np.array(event_src, dtype=np.float32),
            noise_src=np.array(noise_src, dtype=np.float32),
            event_doa_xyz=np.array(ev_doa["xyz"], dtype=np.float32),
            event_az_el_rad=np.array(
                [ev_doa["azimuth_rad"], ev_doa["elevation_rad"]], dtype=np.float32
            ),
            noise_doa_xyz=np.array(nz_doa["xyz"], dtype=np.float32),
            noise_az_el_rad=np.array(
                [nz_doa["azimuth_rad"], nz_doa["elevation_rad"]], dtype=np.float32
            ),
        )
        npz_rel_out = os.path.relpath(npz_path, out_dir)
    else:
        npz_rel_out = None

    def _mono_doa_dict(d: dict) -> dict:
        return {
            "azimuth_deg": round(float(d["azimuth_deg"]), 2),
            "elevation_deg": round(float(d["elevation_deg"]), 2),
            "azimuth_rad": round(float(d["azimuth_rad"]), 6),
            "elevation_rad": round(float(d["elevation_rad"]), 6),
            "xyz": [round(float(v), 6) for v in d["xyz"]],
            "distance_m": round(float(d["distance_m"]), 4),
        }

    event_dist = float(np.linalg.norm(np.array(mic_pos) - np.array(event_src)))
    return {
        "id": f"{env_type}_{idx:05d}",
        "design_version": SYNTH_DESIGN_VERSION,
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
        "event_doa": _mono_doa_dict(ev_doa),
        "noise_doa": _mono_doa_dict(nz_doa),
        "event_dist_m": round(event_dist, 2),
        "rt60_s": round(rt60, 3),
        "event_drr_db": round(event_drr_db, 2),
        "noise_drr_db": round(noise_drr_db, 2),
        "n_samples": len(event_rir),
        "duration_s": round(len(event_rir) / fs, 3),
        "seed": seed_used,
    }


def _synth_task_wrapper(task):
    try:
        return generate_synth_task(task), None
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


def _check_synth_design_version(out_dir: str) -> None:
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
    if row.get("design_version") != SYNTH_DESIGN_VERSION:
        raise SystemExit(
            f"ERROR: {manifest_path} exists but its manifest rows are "
            f"design_version={row.get('design_version')} (not {SYNTH_DESIGN_VERSION}). "
            f"Point --out_dir at a fresh directory."
        )


def add_synth_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out_dir", "--out-dir", dest="out_dir", type=str, default="data/rir_synth_v3")
    parser.add_argument(
        "--fs",
        type=int,
        default=32000,
        help="Sample rate in Hz (default 32000)",
    )
    parser.add_argument(
        "--only_envs",
        "--only-envs",
        dest="only_envs",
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
    parser.add_argument(
        "--form-factors",
        "--form_factors",
        dest="form_factors",
        type=str,
        default="unitree_g1",
        help=(
            "Comma-separated built-in robot models, STL/MJCF paths, or 'all' "
            f"(built-in: {', '.join(ROBOT_FORM_FACTORS)}; default: unitree_g1)"
        ),
    )
    parser.add_argument(
        "--n-mics",
        "--n_mics",
        dest="n_mics",
        type=str,
        default=None,
        help=(
            "Override mic count for all form factors: single integer (e.g. '6'), "
            "inclusive range (e.g. '1-8'), or comma-separated list (e.g. '2,4,6,8'). "
            "When omitted, samples from each form factor's default range."
        ),
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=2026)


def run_synth(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> None:
    def _err(msg: str) -> None:
        if parser is not None:
            parser.error(msg)
        raise SystemExit(f"ERROR: {msg}")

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
                _err(f"unknown envs in --only_envs: {bad}")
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
        _err("no envs selected: every count is 0")

    _check_synth_design_version(args.out_dir)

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
        f"[start] pra {pra.__version__} design v{SYNTH_DESIGN_VERSION} | total={total} "
        f"to_generate={len(tasks)} already_present={skipped} workers={args.workers} "
        f"fs={args.fs} seed={args.seed} envs={len(counts)}"
    )

    manifest_path = os.path.join(args.out_dir, "manifest.jsonl")
    new_rows = []
    failures = []
    done = 0
    t0 = time.time()
    with open(manifest_path, "a") as mf, ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_synth_task_wrapper, t): t for t in tasks}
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


def main_synth(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate multi-environment mono RIR bank across the 10 realistic "
            "architectural environments."
        )
    )
    add_synth_args(parser)
    args = parser.parse_args(argv)
    run_synth(args, parser=parser)


# ---------------------------------------------------------------------------
# Robot N-channel mic-array RIR bank generator (robot_v2, DESIGN_VERSION = 2)
# ---------------------------------------------------------------------------

ROBOT_DESIGN_VERSION = 2
GENERATOR_TAG = "robot_v2"
ROBOT_ENVS: tuple[str, ...] = ALL_ENVS
_sample_perimeter_points = sample_perimeter_points


def parse_n_mics_spec(spec: str | int | Sequence[int] | None) -> tuple[int, ...] | None:
    """Parse an `--n-mics` specification into a tuple of valid mic-count choices.

    Accepts:
      - `None`: use each form factor's default `n_mics_range`.
      - Single integer (e.g. `6` or `"6"`): pin all rooms to that mic count.
      - Inclusive range (e.g. `"1-8"` or `"2:12"`): sample uniformly in `[lo, hi]`.
      - Comma-separated list (e.g. `"2,4,6,8"`): sample uniformly from the list.
    """
    if spec is None:
        return None
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        val = int(spec)
        if val < 1:
            raise ValueError(f"n_mics must be >= 1, got {val}")
        return (val,)
    if isinstance(spec, str):
        raw = spec.strip()
        if not raw:
            raise ValueError("n_mics specification must not be empty")
        if "," in raw:
            vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
            if not vals or any(v < 1 for v in vals):
                raise ValueError(f"n_mics values must be integers >= 1, got {spec!r}")
            return tuple(vals)
        for sep in ("-", ":"):
            if sep in raw:
                parts = raw.split(sep)
                if len(parts) != 2:
                    raise ValueError(f"Invalid n_mics range {spec!r}; expected e.g. '2-8'")
                lo, hi = int(parts[0].strip()), int(parts[1].strip())
                if lo < 1 or hi < lo:
                    raise ValueError(
                        f"Invalid n_mics range {spec!r}; require 1 <= min <= max"
                    )
                return tuple(range(lo, hi + 1))
        val = int(raw)
        if val < 1:
            raise ValueError(f"n_mics must be >= 1, got {val}")
        return (val,)
    vals = [int(x) for x in spec]
    if not vals or any(v < 1 for v in vals):
        raise ValueError(f"n_mics values must be integers >= 1, got {spec!r}")
    return tuple(vals)


def generate_robot_task(task):
    """One robot-room task -> manifest row (supports 6..10-element task tuples)."""
    if len(task) == 10:
        rid, idx, fs, out_dir, base_seed, envs, form_factors, n_mics_choices, n_events, layout = task
    elif len(task) == 9:
        rid, idx, fs, out_dir, base_seed, envs, form_factors, n_mics_choices, n_events = task
        layout = None
    elif len(task) == 8:
        rid, idx, fs, out_dir, base_seed, envs, form_factors, n_mics_choices = task
        n_events = 1
        layout = None
    elif len(task) == 7:
        rid, idx, fs, out_dir, base_seed, envs, form_factors = task
        n_mics_choices = None
        n_events = 1
        layout = None
    else:
        rid, idx, fs, out_dir, base_seed, envs = task
        form_factors = ("unitree_g1",)
        n_mics_choices = None
        n_events = 1
        layout = None
    n_events = int(n_events)
    if n_events < 1:
        raise ValueError(f"n_events must be >= 1, got {n_events}")
    seed_used = int(base_seed) + int(idx)
    rng = np.random.default_rng(seed=seed_used)

    env = str(rng.choice(list(envs)))
    form_factor = str(rng.choice(list(form_factors)))
    profile = ROBOT_PROFILES.get(form_factor)
    if n_mics_choices is not None:
        choices = parse_n_mics_spec(n_mics_choices)
        assert choices is not None
        n_mics = int(choices[0]) if len(choices) == 1 else int(rng.choice(choices))
    else:
        lo_m, hi_m = profile.n_mics_range if profile is not None else (2, 8)
        n_mics = int(rng.integers(lo_m, hi_m + 1))

    scene = build_scene(
        env,
        seed=seed_used,
        fs=fs,
        robot=True,
        n_mics=n_mics,
        layout=layout,
        form_factor=form_factor,
        n_events=n_events,
        compute_rir=True,
        rng=rng,
    )
    room = scene.room
    spec = scene.spec
    mic_arr = spec.mic_array
    assert mic_arr is not None

    mic_coords = np.asarray(mic_arr.positions, dtype=float)
    yaw_rad = float(mic_arr.yaw_rad or 0.0)
    mic_centroid = (
        list(mic_arr.centroid)
        if mic_arr.centroid is not None
        else np.mean(mic_coords, axis=0).tolist()
    )
    z_aperture_m = (
        float(mic_arr.z_aperture_m)
        if mic_arr.z_aperture_m is not None
        else float(np.max(mic_coords[:, 2]) - np.min(mic_coords[:, 2]))
    )

    event_specs = [s for s in spec.sources if s.role == "event"]
    noise_specs = [s for s in spec.sources if s.role == "noise"]
    ego_specs = [s for s in spec.sources if s.role == "ego"]

    event_srcs = [list(s.position) for s in event_specs]
    event_src = event_srcs[0]
    noise_spec = noise_specs[0]
    noise_src = list(noise_spec.position)
    ego_indices = [s.index for s in ego_specs]
    ego_labels = [s.label for s in ego_specs]
    ego_src = list(ego_specs[0].position) if ego_specs else [0.0, 0.0, 0.0]

    filter_spec = sample_housing_filter(n_mics, fs, rng, preset=mic_arr.housing_filter)
    c_speed = float(room.c)
    ap_m = mic_arr.aperture_m

    # Process every event source through the shared per-robot housing filter
    event_processed: list[np.ndarray] = []
    for ev_s in event_specs:
        ev_raw = [room.rir[m][ev_s.index] for m in range(n_mics)]
        t_ev = scene.min_propagation_time_s(ev_s.index)
        event_processed.append(
            process_n_ch_rir(
                ev_raw, fs, apply_cavity=True, cavity_spec=filter_spec,
                aperture_m=ap_m, c=c_speed, t_min_s=t_ev,
            ).astype(np.float32)
        )
    event_rir = event_processed[0]
    event_rir_lengths = [int(r.shape[1]) for r in event_processed]

    noise_raw = [room.rir[m][noise_spec.index] for m in range(n_mics)]
    t_nz = scene.min_propagation_time_s(noise_spec.index)
    noise_rir = process_n_ch_rir(
        noise_raw, fs, apply_cavity=True, cavity_spec=filter_spec,
        aperture_m=ap_m, c=c_speed, t_min_s=t_nz,
    ).astype(np.float32)

    # Process each ego source individually & sum coherently into legacy `ego_rir (N, L)`
    ego_processed: list[np.ndarray] = []
    for e_idx in ego_indices:
        e_raw = [room.rir[m][e_idx] for m in range(n_mics)]
        t_eg = scene.min_propagation_time_s(e_idx)
        ego_processed.append(
            process_n_ch_rir(
                e_raw, fs, apply_cavity=True, cavity_spec=filter_spec,
                aperture_m=ap_m, c=c_speed, t_min_s=t_eg,
            ).astype(np.float32)
        )
    if ego_processed:
        max_ego_len = max(r.shape[1] for r in ego_processed)
        ego_stack = np.zeros((len(ego_processed), n_mics, max_ego_len), dtype=np.float32)
        for k, r in enumerate(ego_processed):
            ego_stack[k, :, : r.shape[1]] = r
        ego_sum = np.sum(ego_stack, axis=0)
        sum_rms = float(np.sqrt(np.mean(np.sum(ego_sum.astype(np.float64) ** 2, axis=1)))) + 1e-8
        base_rms = float(np.sqrt(np.mean(np.sum(ego_stack[0].astype(np.float64) ** 2, axis=1)))) + 1e-8
        ego_rir = (ego_sum * (base_rms / sum_rms)).astype(np.float32)
    else:
        ego_stack = np.zeros((0, n_mics, 1), dtype=np.float32)
        ego_rir = np.zeros((n_mics, 1), dtype=np.float32)

    # Robot-local DOA ground truth (azimuth, elevation, 3D unit vector)
    def _doa_dict(src_pos) -> dict:
        d = compute_source_doa(src_pos, mic_coords, yaw_rad=yaw_rad)
        return {
            "azimuth_deg": round(float(d["azimuth_deg"]), 2),
            "elevation_deg": round(float(d["elevation_deg"]), 2),
            "azimuth_rad": round(float(d["azimuth_rad"]), 6),
            "elevation_rad": round(float(d["elevation_rad"]), 6),
            "xyz": [round(float(v), 6) for v in d["xyz"]],
            "distance_m": round(float(d["distance_m"]), 4),
        }

    event_doas_raw = [compute_source_doa(pos, mic_coords, yaw_rad=yaw_rad) for pos in event_srcs]
    noise_doa_raw = compute_source_doa(noise_src, mic_coords, yaw_rad=yaw_rad)
    ego_doa_raw = compute_source_doa(ego_src, mic_coords, yaw_rad=yaw_rad)

    event_doas_xyz = np.asarray([d["xyz"] for d in event_doas_raw], dtype=np.float32)
    event_az_el_rads = np.asarray(
        [[d["azimuth_rad"], d["elevation_rad"]] for d in event_doas_raw], dtype=np.float32
    )

    rt60 = float(spec.acoustics.rt60_s or 0.0)
    room_dim = spec.room_dim
    robot_center = list(mic_arr.robot_center_xy or (0.0, 0.0))

    npz_rel = os.path.join("npz", f"{rid}.npz")
    npz_payload = {
        "event_rir": event_rir,
        "noise_rir": noise_rir,
        "ego_rir": ego_rir,
        "room_dim": np.array(room_dim, dtype=np.float32),
        "footprint_xy": np.array(spec.footprint_xy, dtype=np.float32),
        "mic_coords": np.array(mic_coords, dtype=np.float32),
        "mic_centroid": np.array(mic_centroid, dtype=np.float32),
        "z_aperture_m": np.float32(z_aperture_m),
        "yaw_rad": np.float32(yaw_rad),
        "event_src": np.array(event_src, dtype=np.float32),
        "event_srcs": np.array(event_srcs, dtype=np.float32),
        "noise_src": np.array(noise_src, dtype=np.float32),
        "ego_src": np.array(ego_src, dtype=np.float32),
        "event_doa_xyz": event_doas_xyz[0],
        "event_az_el_rad": event_az_el_rads[0],
        "event_doas_xyz": event_doas_xyz,
        "event_az_el_rads": event_az_el_rads,
        "noise_doa_xyz": np.array(noise_doa_raw["xyz"], dtype=np.float32),
        "noise_az_el_rad": np.array(
            [noise_doa_raw["azimuth_rad"], noise_doa_raw["elevation_rad"]], dtype=np.float32
        ),
        "ego_doa_xyz": np.array(ego_doa_raw["xyz"], dtype=np.float32),
        "ego_az_el_rad": np.array(
            [ego_doa_raw["azimuth_rad"], ego_doa_raw["elevation_rad"]], dtype=np.float32
        ),
        "robot_center": np.array(robot_center, dtype=np.float32),
        "array_layout": np.array(mic_arr.layout),
        "form_factor": np.array(form_factor),
        "ego_labels": np.array(ego_labels),
    }
    if len(event_processed) > 1:
        max_ev_len = max(event_rir_lengths)
        ev_stack = np.zeros((len(event_processed), n_mics, max_ev_len), dtype=np.float32)
        for k, r in enumerate(event_processed):
            ev_stack[k, :, : r.shape[1]] = r
        npz_payload["event_rirs"] = ev_stack
        npz_payload["event_rir_lengths"] = np.array(event_rir_lengths, dtype=np.int32)
    if len(ego_processed) > 1:
        npz_payload["ego_rirs"] = ego_stack
    np.savez_compressed(os.path.join(out_dir, npz_rel), **npz_payload)

    def dist(src):
        d = np.linalg.norm(mic_coords - np.asarray(src, dtype=float)[None, :], axis=1)
        return round(float(np.min(d)), 2), round(float(np.median(d)), 2)

    ev_dmin, ev_dmed = dist(event_src)
    return {
        "id": rid,
        "generator": GENERATOR_TAG,
        "design_version": ROBOT_DESIGN_VERSION,
        "env": env,
        "category": spec.category,
        "form_factor": form_factor,
        "housing_filter": mic_arr.housing_filter,
        "ego_labels": ego_labels,
        "npz": npz_rel,
        "fs": fs,
        "n_mics": n_mics,
        "n_events": len(event_specs),
        "array_layout": mic_arr.layout,
        "z_aperture_m": round(z_aperture_m, 4),
        "mic_centroid": [round(float(v), 4) for v in mic_centroid],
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
        "yaw_deg": round(float(np.degrees(yaw_rad)), 1),
        "materials": spec.materials_used,
        "room_dim": [round(float(v), 2) for v in room_dim],
        "is_convex": bool(spec.is_convex),
        "n_obstacles": len(spec.obstacles),
        "mic_coords": [[round(float(v), 3) for v in m] for m in mic_coords],
        "robot_center": [round(float(v), 3) for v in robot_center],
        "event_src": [round(float(v), 3) for v in event_src],
        "event_srcs": [[round(float(v), 3) for v in pos] for pos in event_srcs],
        "noise_src": [round(float(v), 3) for v in noise_src],
        "ego_src": [round(float(v), 3) for v in ego_src],
        "event_doa": _doa_dict(event_src),
        "event_doas": [_doa_dict(pos) for pos in event_srcs],
        "noise_doa": _doa_dict(noise_src),
        "event_dist_m": {"min": ev_dmin, "median": ev_dmed},
        "rt60_s": round(rt60, 3),
        "rir_lengths": {
            "event": int(event_rir.shape[1]),
            "events": event_rir_lengths,
            "noise": int(noise_rir.shape[1]),
            "ego": int(ego_rir.shape[1]),
        },
        "seed": seed_used,
    }


def _robot_task_wrapper(task):
    try:
        return generate_robot_task(task), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"


def _check_robot_design_version(out_dir: str) -> None:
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


def write_robot_readme(rows, out_dir, seed, fs):
    """Write provenance README.md from the full manifest (all rows, incl. resumed)."""
    layouts = Counter(r["array_layout"] for r in rows)
    nmics = Counter(r["n_mics"] for r in rows)
    nevents = Counter(r.get("n_events", 1) for r in rows)
    envs = Counter(r["env"] for r in rows)
    ev_len = [r["rir_lengths"]["event"] for r in rows]
    a = np.asarray(ev_len, dtype=float)
    length_str = (
        f"min {int(a.min())}, median {int(np.median(a))}, max {int(a.max())}"
        if len(a)
        else "n/a"
    )
    z_aps = [float(r["z_aperture_m"]) for r in rows if r.get("z_aperture_m") is not None]
    n_3d = sum(1 for z in z_aps if z >= 0.02)
    az_degs = [
        float(d["azimuth_deg"])
        for r in rows
        for d in (r.get("event_doas") or ([r["event_doa"]] if r.get("event_doa") else []))
    ]
    el_degs = [
        float(d["elevation_deg"])
        for r in rows
        for d in (r.get("event_doas") or ([r["event_doa"]] if r.get("event_doa") else []))
    ]
    az_str = (
        f"min {min(az_degs):.1f}°, median {float(np.median(az_degs)):.1f}°, max {max(az_degs):.1f}°"
        if az_degs
        else "n/a"
    )
    el_str = (
        f"min {min(el_degs):.1f}°, median {float(np.median(el_degs)):.1f}°, max {max(el_degs):.1f}°"
        if el_degs
        else "n/a"
    )
    lines = [
        f"# Robot mic-array RIR bank (`{GENERATOR_TAG}`)",
        "",
        f"- **Generated**: {time.strftime('%Y-%m-%d %H:%M', time.localtime())} "
        "(rewritten from full manifest on every run)",
        "- **Generator**: `hl-rir gen-robot` (`hlrir.banks`) via `hlrir.envs` "
        "(realistic architectural environments; rotated oriented-box chassis/turret "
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
        "- Multi-event SELD (when `n_events > 1`): `event_rirs` (K, N, L_max) and "
        "`event_rir_lengths` (K,) alongside `event_srcs` (K, 3), `event_doas_xyz` (K, 3), "
        "and `event_az_el_rads` (K, 2).",
        "- Localization ground truth (robot-local frame: origin = `mic_centroid`, "
        "+X forward along `yaw_rad`, +Y left, +Z up; azimuth in `[-pi, pi]`, "
        "elevation in `[-pi/2, pi/2]`): `yaw_rad`, `mic_centroid` (3,), `z_aperture_m`, "
        "`event_doa_xyz` (3,), `event_az_el_rad` (2,), `noise_doa_xyz` (3,), "
        "`noise_az_el_rad` (2,), `ego_doa_xyz` (3,), `ego_az_el_rad` (2,).",
        "- Geometry: `room_dim`, `footprint_xy`, `mic_coords` (N, 3), `event_src`, "
        "`noise_src`, `ego_src`, `robot_center`, `array_layout`, `form_factor`, `ego_labels`.",
        "",
        "Consume with `hlsed.spatial.augment_mono_with_n_ch_rir`.",
        "",
        "## Distributions",
        "",
        "- **Layouts**: " + ", ".join(f"{k}: {v}" for k, v in sorted(layouts.items())),
        "- **n_mics**: " + ", ".join(f"{k}: {v}" for k, v in sorted(nmics.items())),
        "- **n_events**: " + ", ".join(f"{k}: {v}" for k, v in sorted(nevents.items())),
        f"- **3D aperture (`z_aperture_m >= 0.02 m`)**: {n_3d}/{len(rows)} rooms",
        f"- **Event azimuth**: {az_str}",
        f"- **Event elevation**: {el_str}",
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


def add_robot_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out_dir", "--out-dir", dest="out_dir", type=str, default="data/rir_robot_v2")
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
        default="all",
        help=(
            "Comma-separated env subset, 'all' (default: all 17 realistic envs), "
            f"or a category ({', '.join(ENV_CATEGORIES)})"
        ),
    )
    parser.add_argument(
        "--form-factors",
        "--form_factors",
        dest="form_factors",
        type=str,
        default="all",
        help=(
            "Comma-separated robot form factors or 'all' "
            f"(available: {', '.join(ROBOT_FORM_FACTORS)}; default: all)"
        ),
    )
    parser.add_argument(
        "--n-mics",
        "--n_mics",
        dest="n_mics",
        type=str,
        default=None,
        help=(
            "Override mic count for all form factors: single integer (e.g. '6'), "
            "inclusive range (e.g. '1-8'), or comma-separated list (e.g. '2,4,6,8'). "
            "When omitted, samples from each form factor's default range."
        ),
    )
    parser.add_argument(
        "--n-events",
        "--n_events",
        dest="n_events",
        type=int,
        default=1,
        help=(
            "Number of distinct event source positions simulated per room for "
            "polyphonic SELD/localization (default: 1)."
        ),
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="3d",
        help=(
            "Mic-array layout override (default: '3d', which automatically uses each "
            "form factor's 3D vertical-aperture layout for azimuth + elevation). "
            "Pass 'random' to sample from all layouts (including planar), or a "
            "specific layout name (e.g. 'head_and_chest', 'head_ring', 'perimeter')."
        ),
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--idx_start",
        "--idx-start",
        dest="idx_start",
        type=int,
        default=0,
        help="First room id index for disjoint multi-batch runs",
    )


def run_robot(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> None:
    def _err(msg: str) -> None:
        if parser is not None:
            parser.error(msg)
        raise SystemExit(f"ERROR: {msg}")

    envs = _parse_envs_arg(args.envs)
    unknown = [e for e in envs if e not in ENV_INFOS]
    if unknown:
        _err(f"unknown envs: {unknown}")
    ff_raw = getattr(args, "form_factors", None) or "all"
    if ff_raw == "all":
        form_factors = ROBOT_FORM_FACTORS
    else:
        form_factors = tuple(x.strip() for x in ff_raw.split(",") if x.strip())
        bad_ff = [
            x for x in form_factors
            if x not in ROBOT_PROFILES and not os.path.exists(os.path.expanduser(x))
        ]
        if bad_ff:
            _err(f"unknown robot models or missing STL/MJCF paths: {bad_ff} (built-in: {list(ROBOT_FORM_FACTORS)})")
    if args.rooms <= 0:
        _err("--rooms must be > 0")
    n_events = int(getattr(args, "n_events", 1))
    if n_events < 1:
        _err("--n-events must be >= 1")
    layout_raw = getattr(args, "layout", "3d")
    layout = None if layout_raw in (None, "", "random") else str(layout_raw)
    try:
        n_mics_choices = parse_n_mics_spec(getattr(args, "n_mics", None))
    except ValueError as e:
        _err(str(e))

    _check_robot_design_version(args.out_dir)
    os.makedirs(os.path.join(args.out_dir, "npz"), exist_ok=True)

    tasks = []
    skipped = 0
    for idx in range(args.idx_start, args.idx_start + args.rooms):
        rid = f"robot_{idx:05d}"
        if os.path.exists(os.path.join(args.out_dir, "npz", f"{rid}.npz")):
            skipped += 1
            continue
        tasks.append((
            rid, idx, args.fs, args.out_dir, args.seed,
            envs, form_factors, n_mics_choices, n_events, layout,
        ))

    n_mics_desc = (
        f"choices={list(n_mics_choices)}"
        if n_mics_choices is not None
        else "per_form_factor_default"
    )
    print(
        f"[start] pra {pra.__version__} generator {GENERATOR_TAG} | rooms={args.rooms} "
        f"to_generate={len(tasks)} already_present={skipped} workers={args.workers} "
        f"fs={args.fs} seed={args.seed} envs={len(envs)} n_mics={n_mics_desc} "
        f"n_events={n_events}" + (f" layout={layout}" if layout else "")
    )

    manifest_path = os.path.join(args.out_dir, "manifest.jsonl")
    done = 0
    failures = []
    t0 = time.time()
    with open(manifest_path, "a") as mf, ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_robot_task_wrapper, t): t for t in tasks}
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

    rows = _load_manifest_rows(manifest_path)
    write_robot_readme(rows, args.out_dir, args.seed, args.fs)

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


def main_robot(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            f"Generate robot mic-array RIR bank ({GENERATOR_TAG}) across the 10 "
            "realistic architectural environments."
        )
    )
    add_robot_args(parser)
    args = parser.parse_args(argv)
    run_robot(args, parser=parser)


__all__ = [
    "ALL_ENVS",
    "BUILDERS",
    "CENTER_FREQS",
    "DB_ABSORPTION",
    "DB_SCATTER_KEYS",
    "DB_SCATTERING",
    "DEFAULT_ROLE_POOLS",
    "ENV_CATEGORIES",
    "ENV_DEFAULT_COUNTS",
    "ENV_INFOS",
    "ENV_OFFSETS",
    "GENERATOR_TAG",
    "ROBOT_DESIGN_VERSION",
    "ROBOT_ENVS",
    "SURFACE_PRESETS",
    "SYNTH_DESIGN_VERSION",
    "add_robot_args",
    "add_synth_args",
    "generate_robot_task",
    "generate_synth_task",
    "main_robot",
    "main_synth",
    "make_material",
    "pick",
    "process_rir",
    "run_robot",
    "run_synth",
    "write_float_wav",
    "write_robot_readme",
    "write_summary",
]
