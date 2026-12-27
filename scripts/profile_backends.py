#!/usr/bin/env python3
"""Standardized multi-backend acoustic profiler (`libroom` -> `warp-cpu` -> `warp-gpu`).

Benchmarks wall-clock stage timings, peak host/GPU memory, ray throughput, and
physical acoustic metrics across a fixed deterministic suite of scenes so every
implementation step can be compared apples-to-apples against the `libroom`
baseline (and across machines, e.g. local macOS dev vs. homelab RTX 3090).

Usage:
    .venv/bin/python scripts/profile_backends.py --step step0 --backends libroom
    .venv/bin/python scripts/profile_backends.py --step step2 --backends libroom,warp-cpu,warp-gpu
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyroomacoustics as pra
from scipy.signal import fftconvolve

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import hlrir
from hlrir.backends import BackendConfig, get_backend, pack_scene_geometry
from hlrir.envs import attach_robot_array, build_scene
from hlrir.envs.schema import (
    _apply_optical_shadow_diffraction_floor,
    compute_drr_db,
    measure_rir_rt60,
)

ALL_CASES: tuple[str, ...] = (
    "shoebox_parity",
    "kitchen_g1",
    "apt_g1_dir",
    "warehouse_g1",
    "canyon_g1",
    "g1_shadow_ild",
)


@dataclass
class CaseProfile:
    case_id: str
    backend: str
    fs: int
    n_runs: int
    # Geometry / config metadata
    n_room_walls: int
    n_cad_tris: int
    n_mics: int
    n_srcs: int
    n_rays: int
    receiver_radius_m: float
    time_thres_s: float
    # Median timings (ms)
    compile_cold_ms: float = 0.0
    scene_build_ms: float = 0.0
    geom_pack_ms: float = 0.0
    bvh_build_ms: float = 0.0
    ism_ms: float = 0.0
    ray_trace_ms: float = 0.0
    tail_synth_ms: float = 0.0
    total_ms: float = 0.0
    m_rays_per_s: float = 0.0
    # Memory
    peak_rss_mb: float = 0.0
    peak_vram_mb: float = 0.0
    # Acoustic quality & parity metrics
    rt60_s: float | None = None
    event_drr_db: float | None = None
    front_rear_ild_db: float | None = None
    direct_energy: float | None = None
    direct_energy_analytic: float | None = None
    direct_peak_sample_m0: int | None = None
    direct_itd_m1_m0_samples: int | None = None
    dead_channels: int = 0
    nonfinite_channels: int = 0
    # Compact Schroeder EDC snapshot (dB at uniform time grid) for cross-step RMS comparison
    edc_time_s: list[float] = field(default_factory=list)
    edc_db: list[float] = field(default_factory=list)


def _rss_mb() -> float:
    """Process max RSS in MiB (macOS reports bytes, Linux reports KiB)."""
    val = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return val / (1024.0 * 1024.0)
    return val / 1024.0


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.call(
            ["git", "diff", "--quiet"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return f"{out}{'-dirty' if dirty else ''}"
    except Exception:
        return "unknown"


def _cpu_model() -> str:
    if sys.platform == "darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except Exception:
            pass
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _gpu_info() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out.splitlines()[0]
    except Exception:
        pass
    return "none (CPU-only host)"


def _warp_version() -> str:
    try:
        import warp as wp  # type: ignore

        return str(getattr(wp, "__version__", "installed"))
    except Exception:
        return "not-installed"


def _compute_edc_snapshot(
    rir: np.ndarray, fs: int, n_points: int = 128
) -> tuple[list[float], list[float]]:
    """Compute a compact Schroeder EDC (dB) from earliest arrival over active -50 dB span."""
    arr = np.asarray(rir, dtype=np.float64)
    if arr.size < 16 or not np.isfinite(arr).all():
        return [], []
    peak = float(np.max(np.abs(arr)))
    if peak <= 0.0:
        return [], []
    above = np.where(np.abs(arr) >= 0.05 * peak)[0]
    i0 = int(above[0]) if above.size else int(np.argmax(np.abs(arr)))
    tail = arr[i0:]
    e_cum = np.cumsum(tail[::-1] ** 2)[::-1]
    e0 = float(e_cum[0])
    if e0 <= 0.0:
        return [], []
    edc = 10.0 * np.log10(np.maximum(e_cum / e0, 1e-12))
    idx_end = np.where(edc <= -50.0)[0]
    n_use = int(idx_end[0]) + 1 if idx_end.size else len(edc)
    n_use = max(2, min(n_use, len(edc)))
    sample_idx = np.linspace(0, n_use - 1, n_points)
    t_grid = (sample_idx / float(fs)).tolist()
    db_grid = np.interp(sample_idx, np.arange(n_use), edc[:n_use]).tolist()
    return [round(t, 5) for t in t_grid], [round(v, 3) for v in db_grid]


def _edc_rms_diff_db(
    t_ref: list[float], db_ref: list[float], t_cmp: list[float], db_cmp: list[float]
) -> float | None:
    """RMS error (dB) between two EDCs over their shared [0..-40 dB] decay window."""
    if len(t_ref) < 4 or len(t_cmp) < 4:
        return None
    tr = np.asarray(t_ref, dtype=np.float64)
    dr = np.asarray(db_ref, dtype=np.float64)
    tc = np.asarray(t_cmp, dtype=np.float64)
    dc = np.asarray(db_cmp, dtype=np.float64)
    mask = (dr <= 0.0) & (dr >= -40.0) & (tr <= tc[-1])
    if np.count_nonzero(mask) < 4:
        return None
    dc_on_r = np.interp(tr[mask], tc, dc)
    return float(np.sqrt(np.mean((dc_on_r - dr[mask]) ** 2)))


def _build_case_scene(case_id: str, fs: int) -> tuple[Any, dict[str, Any]]:
    """Construct a deterministic pre-RIR scene (or ShoeBox) for `case_id`."""
    meta: dict[str, Any] = {"is_shoebox": False}
    if case_id == "shoebox_parity":
        import pyroomacoustics.random as pra_random

        pra_random.seed(numpy=42, libroom=42)
        pra.constants.set("num_threads", 1)
        room = pra.ShoeBox(
            [6.0, 5.0, 3.0],
            fs=fs,
            materials=pra.Material(0.2, 0.3),
            max_order=-1,
            ray_tracing=True,
            air_absorption=False,
        )
        room.set_ray_tracing(
            n_rays=50000,
            receiver_radius=0.30,
            time_thres=1.0,
            hist_bin_size=0.004,
            energy_thres=1e-6,
        )
        room.add_source([1.5, 2.5, 1.5])
        room.add_microphone([4.5, 2.5, 1.5])
        meta["is_shoebox"] = True
        meta["direct_energy_analytic"] = 1.0 / (3.0 ** 2)
        return room, meta

    if case_id == "kitchen_g1":
        sc = build_scene(
            "domestic_kitchen",
            seed=42,
            fs=fs,
            robot=True,
            n_mics=6,
            layout="head_and_chest",
            directivity="omni",
            compute_rir=False,
        )
        return sc, meta

    if case_id == "apt_g1_dir":
        sc = build_scene(
            "l_shaped_apartment",
            seed=42,
            fs=fs,
            robot=True,
            n_mics=6,
            layout="head_and_chest",
            directivity="subcardioid",
            compute_rir=False,
        )
        return sc, meta

    if case_id == "warehouse_g1":
        sc = build_scene(
            "warehouse_aisles",
            seed=42,
            fs=fs,
            robot=True,
            n_mics=6,
            layout="head_and_chest",
            directivity="omni",
            compute_rir=False,
        )
        return sc, meta

    if case_id == "canyon_g1":
        sc = build_scene(
            "urban_street_canyon",
            seed=42,
            fs=fs,
            robot=True,
            n_mics=6,
            layout="head_and_chest",
            directivity="omni",
            compute_rir=False,
        )
        return sc, meta

    if case_id == "g1_shadow_ild":
        sc = build_scene(
            "transit_concourse",
            seed=555,
            fs=fs,
            robot=False,
            add_default_sources=False,
            compute_rir=False,
        )
        L = sc.spec.room_dim[0]
        cx, cy = 0.5 * L, 2.2
        yaw = float(np.radians(35.0))
        rng = np.random.default_rng(1234)
        attach_robot_array(
            sc,
            rng,
            n_mics=4,
            layout="perimeter",
            robot_center_xy=(cx, cy),
            yaw_rad=yaw,
            directivity="omni",
            add_ego_source=False,
            add_event_noise_sources=False,
        )
        mic_z = float(sc.mic_array.positions[0, 2])
        src_xy = np.array([cx, cy]) + 1.6 * np.array([np.cos(yaw), np.sin(yaw)])
        sc.room.add_source([float(src_xy[0]), float(src_xy[1]), mic_z])
        meta["is_shadow_probe"] = True
        return sc, meta

    raise ValueError(f"Unknown benchmark case: {case_id!r}")


def _run_once_backend(
    case_id: str,
    backend: str,
    fs: int,
    *,
    use_full_cad: bool = True,
    n_rays_override: int | None = None,
    r_recv_override: float | None = None,
    directivity_mode: str = "analytic",
) -> dict[str, Any]:
    """Run one full iteration for `libroom`, `warp-cpu`, or `warp-gpu` with stage timings."""
    t0 = time.perf_counter()
    obj, meta = _build_case_scene(case_id, fs)
    t_build = (time.perf_counter() - t0) * 1000.0

    is_shoebox = bool(meta.get("is_shoebox"))
    room: pra.Room = obj if is_shoebox else obj.room

    cfg = BackendConfig(
        use_full_cad=use_full_cad,
        n_rays=n_rays_override,
        receiver_radius=r_recv_override,
        directivity_mode=directivity_mode,
    )
    be = get_backend(backend)
    if backend == "libroom":
        pkt = pack_scene_geometry(obj, use_full_cad=True)
        t_pack = float(pkt.pack_time_ms)
        res = be.compute_rir(obj, config=cfg)
        t_bvh = 0.0
    else:
        res = be.compute_rir(obj, config=cfg)
        t_pack = float(res.timings.geom_pack_ms)
        t_bvh = float(res.timings.bvh_build_ms)

    t_ism = float(res.timings.ism_ms)
    t_rt = float(res.timings.ray_trace_ms)
    t_syn0 = time.perf_counter()
    if not is_shoebox:
        _apply_optical_shadow_diffraction_floor(obj)
    t_syn = float(res.timings.tail_synth_ms) + (time.perf_counter() - t_syn0) * 1000.0

    n_mics = len(room.rir)
    n_srcs = len(room.rir[0]) if n_mics else 0
    n_rays = int(res.metadata.get("n_rays", room.rt_args.get("n_rays", 0)))
    r_recv = float(res.metadata.get("receiver_radius_m", room.rt_args.get("receiver_radius", 0.0)))
    time_thres = float(res.metadata.get("time_thres_s", room.rt_args.get("time_thres", 0.0)))
    n_cad_tris = 0
    if not is_shoebox and obj.robot_mesh is not None:
        n_cad_tris = int(obj.robot_mesh.total_cad_triangles) if use_full_cad else 0

    dead = 0
    nonfinite = 0
    for m in range(n_mics):
        for s in range(n_srcs):
            r = np.asarray(room.rir[m][s], dtype=np.float64)
            if r.size == 0 or not np.isfinite(r).all():
                nonfinite += 1
            elif float(np.max(np.abs(r))) <= 1e-12:
                dead += 1

    # Acoustic metrics on source 0 (event / probe)
    r0 = np.asarray(room.rir[0][0], dtype=np.float64)
    rt60_vals = [
        v
        for m in range(n_mics)
        if (v := measure_rir_rt60(room.rir[m][0], fs, decay_db=30)) is not None
    ]
    rt60 = float(np.median(rt60_vals)) if rt60_vals else None

    src0_pos = np.asarray(room.sources[0].position, dtype=float)
    drrs = []
    for m in range(n_mics):
        mic_p = room.mic_array.R[:, m]
        t_m = float(np.linalg.norm(mic_p - src0_pos)) / float(room.c)
        drrs.append(compute_drr_db(room.rir[m][0], fs, t_min_s=t_m))
    event_drr = float(np.median(drrs)) if drrs else None

    front_rear_ild = None
    if meta.get("is_shadow_probe") and n_mics >= 3:
        rf = np.asarray(room.rir[0][0], dtype=np.float64)
        rr = np.asarray(room.rir[2][0], dtype=np.float64)
        front_rear_ild = float(
            20.0 * np.log10((np.linalg.norm(rf) + 1e-12) / (np.linalg.norm(rr) + 1e-12))
        )
    elif n_mics >= 2:
        norms = [float(np.linalg.norm(room.rir[m][0])) + 1e-12 for m in range(n_mics)]
        front_rear_ild = float(20.0 * np.log10(max(norms) / min(norms)))

    direct_energy = None
    if is_shoebox:
        h = np.asarray(room.rt_histograms[0][0][0], dtype=np.float64)
        t_dir = 3.0 / float(room.c)
        b_dir = int(t_dir / float(room.rt_args["hist_bin_size"]))
        direct_energy = float(h[:, b_dir].sum()) if b_dir < h.shape[1] else 0.0

    peak_m0 = int(np.argmax(np.abs(r0)))
    itd_10 = (
        int(np.argmax(np.abs(room.rir[1][0]))) - peak_m0 if n_mics >= 2 else None
    )
    edc_t, edc_db = _compute_edc_snapshot(r0, fs)

    total_ms = (
        t_build + t_ism + t_rt + t_syn
        if backend == "libroom"
        else t_build + t_pack + t_bvh + t_ism + t_rt + t_syn
    )
    return {
        "n_room_walls": (
            int(res.metadata.get("n_room_triangles", len(room.walls)))
            if backend != "libroom"
            else len(room.walls)
        ),
        "n_cad_tris": n_cad_tris,
        "n_mics": n_mics,
        "n_srcs": n_srcs,
        "n_rays": n_rays,
        "receiver_radius_m": r_recv,
        "time_thres_s": time_thres,
        "compile_cold_ms": float(res.timings.compile_cold_ms),
        "scene_build_ms": t_build,
        "geom_pack_ms": t_pack,
        "bvh_build_ms": t_bvh,
        "ism_ms": t_ism,
        "ray_trace_ms": t_rt,
        "tail_synth_ms": t_syn,
        "total_ms": total_ms,
        "peak_vram_mb": float(res.timings.peak_vram_mb),
        "rt60_s": rt60,
        "event_drr_db": event_drr,
        "front_rear_ild_db": front_rear_ild,
        "direct_energy": direct_energy,
        "direct_energy_analytic": meta.get("direct_energy_analytic"),
        "direct_peak_sample_m0": peak_m0,
        "direct_itd_m1_m0_samples": itd_10,
        "dead_channels": dead,
        "nonfinite_channels": nonfinite,
        "edc_time_s": edc_t,
        "edc_db": edc_db,
    }


def _run_once(
    case_id: str,
    backend: str,
    fs: int,
    *,
    use_full_cad: bool = True,
    n_rays_override: int | None = None,
    r_recv_override: float | None = None,
    directivity_mode: str = "analytic",
) -> dict[str, Any]:
    if backend in ("libroom", "warp-cpu", "warp-gpu"):
        return _run_once_backend(
            case_id,
            backend,
            fs,
            use_full_cad=use_full_cad,
            n_rays_override=n_rays_override,
            r_recv_override=r_recv_override,
            directivity_mode=directivity_mode,
        )
    raise ValueError(f"Unknown backend: {backend!r}")


def profile_case(
    case_id: str,
    backend: str,
    *,
    fs: int,
    warmup: int,
    runs: int,
    use_full_cad: bool = True,
    n_rays_override: int | None = None,
    r_recv_override: float | None = None,
    directivity_mode: str = "analytic",
) -> CaseProfile:
    # Warmup (captures JIT compile cost separately when Warp is added)
    compile_cold_ms = 0.0
    for w in range(warmup):
        t_w0 = time.perf_counter()
        w_res = _run_once(
            case_id,
            backend,
            fs,
            use_full_cad=use_full_cad,
            n_rays_override=n_rays_override,
            r_recv_override=r_recv_override,
            directivity_mode=directivity_mode,
        )
        if w == 0 and backend != "libroom":
            compile_cold_ms = float(w_res.get("compile_cold_ms", 0.0)) or (
                (time.perf_counter() - t_w0) * 1000.0
            )
    gc.collect()

    samples: list[dict[str, Any]] = []
    for _ in range(runs):
        samples.append(
            _run_once(
                case_id,
                backend,
                fs,
                use_full_cad=use_full_cad,
                n_rays_override=n_rays_override,
                r_recv_override=r_recv_override,
                directivity_mode=directivity_mode,
            )
        )

    def _med(key: str) -> float:
        return round(float(np.median([s[key] for s in samples])), 3)

    last = samples[-1]
    rt_ms = _med("ray_trace_ms")
    total_rays = int(last["n_rays"]) * max(1, int(last["n_srcs"]))
    m_rays_s = round(total_rays / max(rt_ms / 1000.0, 1e-9) / 1e6, 3) if rt_ms > 0 else 0.0

    return CaseProfile(
        case_id=case_id,
        backend=backend,
        fs=fs,
        n_runs=runs,
        n_room_walls=int(last["n_room_walls"]),
        n_cad_tris=int(last["n_cad_tris"]),
        n_mics=int(last["n_mics"]),
        n_srcs=int(last["n_srcs"]),
        n_rays=int(last["n_rays"]),
        receiver_radius_m=round(float(last["receiver_radius_m"]), 4),
        time_thres_s=round(float(last["time_thres_s"]), 2),
        compile_cold_ms=round(compile_cold_ms, 2),
        scene_build_ms=_med("scene_build_ms"),
        geom_pack_ms=_med("geom_pack_ms"),
        bvh_build_ms=_med("bvh_build_ms"),
        ism_ms=_med("ism_ms"),
        ray_trace_ms=rt_ms,
        tail_synth_ms=_med("tail_synth_ms"),
        total_ms=_med("total_ms"),
        m_rays_per_s=m_rays_s,
        peak_rss_mb=round(_rss_mb(), 1),
        peak_vram_mb=round(max(float(s["peak_vram_mb"]) for s in samples), 1),
        rt60_s=round(float(last["rt60_s"]), 4) if last["rt60_s"] is not None else None,
        event_drr_db=(
            round(float(last["event_drr_db"]), 2) if last["event_drr_db"] is not None else None
        ),
        front_rear_ild_db=(
            round(float(last["front_rear_ild_db"]), 2)
            if last["front_rear_ild_db"] is not None
            else None
        ),
        direct_energy=(
            round(float(last["direct_energy"]), 6) if last["direct_energy"] is not None else None
        ),
        direct_energy_analytic=(
            round(float(last["direct_energy_analytic"]), 6)
            if last["direct_energy_analytic"] is not None
            else None
        ),
        direct_peak_sample_m0=last["direct_peak_sample_m0"],
        direct_itd_m1_m0_samples=last["direct_itd_m1_m0_samples"],
        dead_channels=int(last["dead_channels"]),
        nonfinite_channels=int(last["nonfinite_channels"]),
        edc_time_s=last["edc_time_s"],
        edc_db=last["edc_db"],
    )


def _fmt_opt(val: float | int | None, fmt: str = ".2f") -> str:
    if val is None:
        return "—"
    return format(val, fmt)


def format_markdown(
    step: str,
    host_info: dict[str, Any],
    profiles: list[CaseProfile],
    baseline_map: dict[str, dict[str, Any]] | None = None,
) -> str:
    lines: list[str] = [
        f"# hl-rir Backend Profile — `{step}`",
        "",
        f"- **Date**: {host_info['timestamp']}",
        f"- **Git commit**: `{host_info['git_commit']}`",
        f"- **Host**: `{host_info['platform']}` | **CPU**: {host_info['cpu']} | **GPU**: {host_info['gpu']}",
        f"- **Python**: `{host_info['python']}` | **pyroomacoustics**: `{host_info['pra_version']}` | **warp**: `{host_info['warp_version']}`",
        f"- **Sample rate**: `{host_info['fs']} Hz` | **Timed runs**: `{host_info['runs']}` (after `{host_info['warmup']}` warmup)",
        "",
        "## Timing & Throughput (Median ms)",
        "",
        "| Case | Backend | Walls | CAD Tris | Rays | r_recv (m) | Build | Pack | BVH | ISM | RT | Synth | Total (ms) | M rays/s | RSS (MB) | VRAM (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in profiles:
        lines.append(
            f"| `{p.case_id}` | `{p.backend}` | {p.n_room_walls} | {p.n_cad_tris:,} | "
            f"{p.n_rays:,} | {p.receiver_radius_m:.3f} | {p.scene_build_ms:.1f} | "
            f"{p.geom_pack_ms:.1f} | {p.bvh_build_ms:.1f} | {p.ism_ms:.1f} | "
            f"{p.ray_trace_ms:.1f} | {p.tail_synth_ms:.1f} | **{p.total_ms:.1f}** | "
            f"{p.m_rays_per_s:.3f} | {p.peak_rss_mb:.1f} | {p.peak_vram_mb:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Acoustic Quality & Parity Metrics",
            "",
            "| Case | Backend | RT60 (s) | DRR (dB) | ILD (dB) | Direct E (vs 1/d²) | ITD m1-m0 (samp) | Dead/NaN | vs Baseline (Speedup / RT60% / DRR Δ / EDC RMS) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    # Allow in-run `libroom` profiles to act as baseline automatically if no external baseline given
    ref_map: dict[str, dict[str, Any]] = dict(baseline_map or {})
    for p in profiles:
        if p.backend == "libroom" and p.case_id not in ref_map:
            ref_map[p.case_id] = asdict(p)

    for p in profiles:
        if p.direct_energy is not None and p.direct_energy_analytic is not None:
            pct = 100.0 * (p.direct_energy - p.direct_energy_analytic) / p.direct_energy_analytic
            dir_e_str = f"{p.direct_energy:.5f} ({pct:+.2f}%)"
        else:
            dir_e_str = "—"

        delta_str = "baseline"
        ref = ref_map.get(p.case_id)
        if ref is not None and not (p.backend == "libroom" and baseline_map is None):
            spd = ref["total_ms"] / max(p.total_ms, 1e-6)
            rt_pct = (
                f"{100.0 * (p.rt60_s - ref['rt60_s']) / ref['rt60_s']:+.2f}%"
                if (p.rt60_s and ref.get("rt60_s"))
                else "—"
            )
            drr_d = (
                f"{p.event_drr_db - ref['event_drr_db']:+.2f} dB"
                if (p.event_drr_db is not None and ref.get("event_drr_db") is not None)
                else "—"
            )
            edc_rms = _edc_rms_diff_db(
                ref.get("edc_time_s", []), ref.get("edc_db", []), p.edc_time_s, p.edc_db
            )
            edc_str = f"{edc_rms:.2f} dB" if edc_rms is not None else "—"
            delta_str = f"{spd:.2f}x / {rt_pct} / {drr_d} / {edc_str}"

        lines.append(
            f"| `{p.case_id}` | `{p.backend}` | {_fmt_opt(p.rt60_s, '.3f')} | "
            f"{_fmt_opt(p.event_drr_db, '.2f')} | {_fmt_opt(p.front_rear_ild_db, '.2f')} | "
            f"{dir_e_str} | {_fmt_opt(p.direct_itd_m1_m0_samples, 'd')} | "
            f"{p.dead_channels}/{p.nonfinite_channels} | {delta_str} |"
        )

    lines.append("")
    return "\n".join(lines)


@dataclass
class BankProfile:
    backend: str
    n_rooms: int
    workers: int
    fs: int
    n_mics: int
    layout: str
    directivity_mode: str
    n_rays_override: int | None
    receiver_radius_override: float | None
    wall_s: float
    rooms_per_s: float
    ms_per_room: float
    median_ism_ms: float | None
    median_rt_ms: float | None
    n_cad_tris: int
    peak_rss_mb: float
    peak_vram_mb: float
    npz_verified: int
    failures: int
    dead_channels: int
    nonfinite_channels: int
    total_npz_mb: float


def _cuda_peak_vram_mb() -> float:
    try:
        import warp as wp  # type: ignore

        if wp.is_cuda_available():
            return round(float(wp.get_mempool_used_mem_high("cuda:0")) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return round(float(out.splitlines()[0].strip()), 1)
    except Exception:
        pass
    return 0.0


def profile_bank(
    backend: str,
    *,
    n_rooms: int,
    workers: int,
    fs: int,
    seed: int = 2027,
    n_mics: int = 6,
    layout: str = "head_and_chest",
    n_rays_override: int | None = None,
    r_recv_override: float | None = None,
    directivity_mode: str = "analytic",
) -> BankProfile:
    """Benchmark end-to-end `hl-rir gen-robot` bank generation + hl-sed NPZ verification."""
    from hlrir.banks import run_robot

    tmp_dir = tempfile.mkdtemp(prefix=f"hlrir_prof_bank_{backend}_")
    try:
        args = argparse.Namespace(
            out_dir=tmp_dir,
            fs=fs,
            rooms=n_rooms,
            envs="all",
            form_factors="unitree_g1",
            n_mics=str(n_mics),
            n_events=1,
            layout=layout,
            workers=workers,
            seed=seed,
            idx_start=0,
            backend=backend,
            backend_n_rays=n_rays_override,
            backend_receiver_radius=r_recv_override,
            directivity_mode=directivity_mode,
        )
        t0 = time.perf_counter()
        run_robot(args)
        wall_s = time.perf_counter() - t0

        manifest_path = Path(tmp_dir) / "manifest.jsonl"
        rows = [
            json.loads(line)
            for line in manifest_path.read_text().splitlines()
            if line.strip()
        ] if manifest_path.exists() else []

        ism_vals: list[float] = []
        rt_vals: list[float] = []
        cad_tris = 0
        for row in rows:
            be = row.get("backend")
            if isinstance(be, dict):
                if be.get("ism_ms") is not None:
                    ism_vals.append(float(be["ism_ms"]))
                if be.get("ray_trace_ms") is not None:
                    rt_vals.append(float(be["ray_trace_ms"]))
                cad_tris = max(cad_tris, int(be.get("n_cad_triangles", 0)))

        # Verify every NPZ against the hl-sed multi-channel convolution contract
        npz_dir = Path(tmp_dir) / "npz"
        npz_files = sorted(npz_dir.glob("*.npz"))
        rng = np.random.default_rng(0)
        dry = rng.standard_normal(int(0.05 * fs)).astype(np.float32)
        verified = 0
        dead = 0
        nonfinite = 0
        total_bytes = 0
        for npz_path in npz_files:
            total_bytes += npz_path.stat().st_size
            with np.load(npz_path, allow_pickle=False) as z:
                for key in ("event_rir", "noise_rir", "ego_rir"):
                    arr = np.asarray(z[key], dtype=np.float32)
                    if arr.ndim != 2 or arr.shape[0] != n_mics:
                        raise AssertionError(f"{npz_path.name}:{key} bad shape {arr.shape}")
                    if not np.isfinite(arr).all():
                        nonfinite += 1
                    for ch in range(arr.shape[0]):
                        if float(np.max(np.abs(arr[ch]))) <= 1e-12:
                            dead += 1
                # hl-sed pure-NumPy/SciPy convolution contract check
                wet = np.stack([fftconvolve(dry, z["event_rir"][m]) for m in range(n_mics)])
                if not np.isfinite(wet).all() or float(np.max(np.abs(wet))) <= 0.0:
                    raise AssertionError(f"{npz_path.name}: convolution failed")
                verified += 1

        fail_log = Path(tmp_dir) / "failures.log"
        n_failures = max(0, n_rooms - len(rows))
        if fail_log.exists() and fail_log.read_text().strip():
            n_failures = max(n_failures, fail_log.read_text().count("=== "))

        return BankProfile(
            backend=backend,
            n_rooms=n_rooms,
            workers=workers,
            fs=fs,
            n_mics=n_mics,
            layout=layout,
            directivity_mode=directivity_mode,
            n_rays_override=n_rays_override,
            receiver_radius_override=r_recv_override,
            wall_s=round(wall_s, 3),
            rooms_per_s=round(n_rooms / max(wall_s, 1e-9), 3),
            ms_per_room=round(1000.0 * wall_s / max(n_rooms, 1), 1),
            median_ism_ms=round(float(np.median(ism_vals)), 2) if ism_vals else None,
            median_rt_ms=round(float(np.median(rt_vals)), 2) if rt_vals else None,
            n_cad_tris=cad_tris,
            peak_rss_mb=round(_rss_mb(), 1),
            peak_vram_mb=_cuda_peak_vram_mb(),
            npz_verified=verified,
            failures=n_failures,
            dead_channels=dead,
            nonfinite_channels=nonfinite,
            total_npz_mb=round(total_bytes / (1024.0 * 1024.0), 2),
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def format_bank_markdown(
    step: str,
    host_info: dict[str, Any],
    bank_profiles: list[BankProfile],
) -> str:
    lines: list[str] = [
        f"# hl-rir End-to-End Robot Bank Profile — `{step}`",
        "",
        f"- **Date**: {host_info['timestamp']}",
        f"- **Git commit**: `{host_info['git_commit']}`",
        f"- **Host**: `{host_info['platform']}` | **CPU**: {host_info['cpu']} | **GPU**: {host_info['gpu']}",
        f"- **Python**: `{host_info['python']}` | **pyroomacoustics**: `{host_info['pra_version']}` | **warp**: `{host_info['warp_version']}`",
        f"- **Sample rate**: `{host_info['fs']} Hz` | **Bank size**: `{host_info['bank_rooms']} rooms` (`unitree_g1`, 6-mic `head_and_chest`, all 17 envs)",
        "",
        "## End-to-End `gen-robot` Throughput & Verification",
        "",
        "| Backend | Workers | CAD Tris | Wall (s) | Throughput (rooms/s) | ms / room | Median ISM (ms) | Median RT (ms) | Peak RSS (MB) | Peak VRAM (MB) | Verified NPZ | Dead/NaN | Speedup vs libroom |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ref = next((p for p in bank_profiles if p.backend == "libroom"), None)
    for p in bank_profiles:
        spd = (
            "baseline"
            if (ref is None or p.backend == "libroom")
            else f"{ref.wall_s / max(p.wall_s, 1e-6):.2f}x"
        )
        lines.append(
            f"| `{p.backend}` | {p.workers} | {p.n_cad_tris:,} | {p.wall_s:.2f} | "
            f"**{p.rooms_per_s:.2f}** | {p.ms_per_room:.1f} | "
            f"{_fmt_opt(p.median_ism_ms, '.1f')} | {_fmt_opt(p.median_rt_ms, '.1f')} | "
            f"{p.peak_rss_mb:.1f} | {p.peak_vram_mb:.1f} | "
            f"{p.npz_verified}/{p.n_rooms} ({p.total_npz_mb:.2f} MB) | "
            f"{p.dead_channels}/{p.nonfinite_channels} | {spd} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Standardized hl-rir backend profiler (libroom -> warp-cpu -> warp-gpu)."
    )
    parser.add_argument("--step", type=str, default="step0", help="Step tag for output files")
    parser.add_argument(
        "--backends",
        type=str,
        default="libroom",
        help="Comma-separated backends: libroom,warp-cpu,warp-gpu",
    )
    parser.add_argument(
        "--cases",
        type=str,
        default="all",
        help=f"Comma-separated subset of cases or 'all' ({', '.join(ALL_CASES)})",
    )
    parser.add_argument("--fs", type=int, default=32000, help="Sample rate in Hz (default 32000)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations per case")
    parser.add_argument("--runs", type=int, default=3, help="Timed iterations per case (median)")
    parser.add_argument(
        "--out-dir", type=str, default="benchmarks", help="Output directory for JSON/MD reports"
    )
    parser.add_argument(
        "--proxy-only",
        action="store_true",
        help="For Warp backends, trace matched 986-tri proxy mesh instead of 393,270 CAD STLs (parity check)",
    )
    parser.add_argument(
        "--n-rays", type=int, default=None, help="Optional ray count override for all cases"
    )
    parser.add_argument(
        "--receiver-radius",
        type=float,
        default=None,
        help="Optional receiver sphere radius override (m)",
    )
    parser.add_argument(
        "--directivity-mode",
        choices=["analytic", "fibonacci"],
        default="analytic",
        help="Warp directional mic mode: analytic (exact CardioidFamily, default) or fibonacci (64-dir)",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Optional baseline JSON path (e.g. benchmarks/step0_profile.json) for delta columns",
    )
    parser.add_argument(
        "--bank-rooms",
        type=int,
        default=0,
        help="If > 0, run end-to-end `gen-robot` bank throughput benchmark of N rooms instead of single-scene cases",
    )
    parser.add_argument(
        "--bank-workers",
        type=int,
        default=max(1, min(4, (os.cpu_count() or 2))),
        help="Worker count for CPU multiprocessing in --bank-rooms mode (ignored for warp-gpu single-context pipeline)",
    )
    args = parser.parse_args(argv)

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    if args.bank_rooms > 0:
        host_info = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime()),
            "git_commit": _git_commit(),
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "cpu": _cpu_model(),
            "gpu": _gpu_info(),
            "python": platform.python_version(),
            "pra_version": pra.__version__,
            "warp_version": _warp_version(),
            "fs": args.fs,
            "bank_rooms": args.bank_rooms,
            "bank_workers": args.bank_workers,
        }
        bank_profiles: list[BankProfile] = []
        for backend in backends:
            w = 1 if backend == "warp-gpu" else args.bank_workers
            print(
                f"[bank-profile] step={args.step} backend={backend} rooms={args.bank_rooms} workers={w} ...",
                flush=True,
            )
            bp = profile_bank(
                backend,
                n_rooms=args.bank_rooms,
                workers=w,
                fs=args.fs,
                n_rays_override=args.n_rays,
                r_recv_override=args.receiver_radius,
                directivity_mode=args.directivity_mode,
            )
            bank_profiles.append(bp)
            print(
                f"               wall={bp.wall_s:.2f}s ({bp.rooms_per_s:.2f} rooms/s, "
                f"{bp.ms_per_room:.1f} ms/room) verified={bp.npz_verified}/{bp.n_rooms} "
                f"failures={bp.failures} dead={bp.dead_channels} nonfinite={bp.nonfinite_channels}",
                flush=True,
            )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{args.step}_profile.json"
        md_path = out_dir / f"{args.step}_profile.md"
        payload = {
            "step": args.step,
            "mode": "bank",
            "host": host_info,
            "bank_profiles": [asdict(p) for p in bank_profiles],
        }
        json_path.write_text(json.dumps(payload, indent=2) + "\n")
        md_path.write_text(format_bank_markdown(args.step, host_info, bank_profiles))
        print(f"\n[done] wrote {json_path} and {md_path}\n")
        return

    cases = list(ALL_CASES) if args.cases == "all" else [
        c.strip() for c in args.cases.split(",") if c.strip()
    ]
    bad = [c for c in cases if c not in ALL_CASES]
    if bad:
        parser.error(f"Unknown benchmark cases: {bad}")

    baseline_map: dict[str, dict[str, Any]] | None = None
    if args.baseline:
        raw = json.loads(Path(args.baseline).read_text())
        baseline_map = {
            row["case_id"]: row
            for row in raw.get("profiles", [])
            if row.get("backend") == "libroom"
        }

    host_info = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime()),
        "git_commit": _git_commit(),
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": _cpu_model(),
        "gpu": _gpu_info(),
        "python": platform.python_version(),
        "pra_version": pra.__version__,
        "warp_version": _warp_version(),
        "fs": args.fs,
        "warmup": args.warmup,
        "runs": args.runs,
    }

    profiles: list[CaseProfile] = []
    for backend in backends:
        for case_id in cases:
            print(f"[profile] step={args.step} backend={backend} case={case_id} ...", flush=True)
            prof = profile_case(
                case_id,
                backend,
                fs=args.fs,
                warmup=args.warmup,
                runs=args.runs,
                use_full_cad=not args.proxy_only,
                n_rays_override=args.n_rays,
                r_recv_override=args.receiver_radius,
                directivity_mode=args.directivity_mode,
            )
            profiles.append(prof)
            print(
                f"          total={prof.total_ms:.1f}ms (build={prof.scene_build_ms:.1f} "
                f"pack={prof.geom_pack_ms:.1f} bvh={prof.bvh_build_ms:.1f} "
                f"ism={prof.ism_ms:.1f} rt={prof.ray_trace_ms:.1f} synth={prof.tail_synth_ms:.1f}) "
                f"rt60={prof.rt60_s} drr={prof.event_drr_db} ild={prof.front_rear_ild_db}",
                flush=True,
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.step}_profile.json"
    md_path = out_dir / f"{args.step}_profile.md"

    payload = {
        "step": args.step,
        "host": host_info,
        "profiles": [asdict(p) for p in profiles],
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    md_text = format_markdown(args.step, host_info, profiles, baseline_map=baseline_map)
    md_path.write_text(md_text)

    print(f"\n[done] wrote {json_path} and {md_path}\n")
    print(md_text)


if __name__ == "__main__":
    main()
