"""Configuration, device resolution, and telemetry types for `hlrir.sim`."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")


def is_cuda_available() -> bool:
    """Return True if a CUDA-capable GPU is available to NVIDIA Warp."""
    try:
        import warp as wp  # type: ignore

        return bool(wp.is_cuda_available())
    except Exception:
        return False


def resolve_device(device: str = "auto") -> str:
    """Resolve `'auto'`, `'cpu'`, `'cuda'`, or `'cuda:<idx>'` to a Warp device string."""
    norm = str(device).strip().lower()
    if norm == "auto":
        return "cuda:0" if is_cuda_available() else "cpu"
    if norm == "cpu":
        return "cpu"
    if norm == "cuda":
        return "cuda:0"
    if norm.startswith("cuda:") and norm[5:].isdigit():
        return norm
    raise ValueError(
        f"Unknown Warp device {device!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:<idx>'"
    )


def populate_rt_args(
    room: Any,
    *,
    is_semi_outdoor: bool = False,
    is_robot: bool = False,
    min_room_span: float | None = None,
    min_chassis_dim: float | None = None,
    min_mic_ego_dist: float | None = None,
    has_directional_mics: bool = False,
    hist_bin_size_override: float | None = None,
    n_rays_override: int | None = None,
    receiver_radius_override: float | None = None,
    energy_thres: float = 1e-6,
    time_thres_override: float | None = None,
) -> dict[str, Any]:
    """Compute physically sound dynamic ray-tracing parameters directly for Warp.

    Populates `room.rt_args` and `room.simulator_state["rt_needed"] = True` without
    rebuilding any legacy C++ room engine.
    """
    if len(getattr(room, "walls", ())) > 10 and getattr(room, "max_order", 2) > 2:
        room.max_order = 2

    try:
        vol = max(10.0, float(room.get_volume()))
    except Exception:
        vol = 200.0

    rt60_est = 1.0
    if not is_semi_outdoor:
        for formula in ("eyring", "sabine"):
            try:
                v = room.rt60_theory(formula=formula)
                if np.ndim(v) > 0:
                    arr = np.asarray(v, dtype=float)
                    finite = arr[np.isfinite(arr) & (arr > 0.0)]
                    v_scalar = float(np.max(finite)) if finite.size > 0 else np.nan
                else:
                    v_scalar = float(v)
                if np.isfinite(v_scalar) and v_scalar > 0.0:
                    rt60_est = v_scalar
                    break
            except Exception:
                continue

    if time_thres_override is not None:
        time_thres = float(time_thres_override)
    elif is_semi_outdoor:
        time_thres = 2.5
    else:
        time_thres = float(np.clip(1.6 * rt60_est, 3.0, 16.0))

    if receiver_radius_override is not None:
        r_recv = float(receiver_radius_override)
    elif is_robot:
        r_cap = 0.20
        if min_room_span is not None:
            r_cap = min(r_cap, 0.25 * float(min_room_span))
        if min_chassis_dim is not None:
            r_cap = min(r_cap, max(0.05, 0.42 * float(min_chassis_dim)))
        if min_mic_ego_dist is not None and np.isfinite(min_mic_ego_dist) and min_mic_ego_dist > 0.0:
            r_cap = min(r_cap, 0.70 * float(min_mic_ego_dist))
        r_recv = float(np.clip(r_cap, 0.045, 0.20))
    else:
        r_cap = 0.45 if vol > 1500.0 else (0.35 if vol > 250.0 else 0.25)
        if min_room_span is not None:
            r_cap = min(r_cap, 0.25 * float(min_room_span))
        r_recv = float(np.clip(r_cap, 0.15, 0.45))

    if hist_bin_size_override is not None:
        hist_bin_size_req = float(hist_bin_size_override)
    elif vol > 1200.0 or is_semi_outdoor:
        hist_bin_size_req = 0.008
    else:
        hist_bin_size_req = 0.004

    fs = int(getattr(room, "fs", 32000))
    hist_bin_size_samples = max(1, int(math.floor(fs * hist_bin_size_req)))
    hist_bin_size = float(hist_bin_size_samples) / float(fs)
    c_speed = float(getattr(room, "c", 343.0))

    if n_rays_override is not None:
        n_rays = int(n_rays_override)
    else:
        k_hits = 4.0 if is_robot else 3.5
        raw_rays = k_hits * vol / (np.pi * (r_recv ** 2) * c_speed * hist_bin_size)
        lo_rays = 4000 if is_robot else 3000
        if is_semi_outdoor:
            hi_rays = 30000 if is_robot else 20000
        elif vol > 1500.0:
            hi_rays = 25000 if is_robot else 15000
        else:
            hi_rays = 10000 if is_robot else 8500
        n_rays = int(np.clip(round(raw_rays), lo_rays, hi_rays))

    rt_args: dict[str, Any] = {
        "n_rays": n_rays,
        "receiver_radius": r_recv,
        "energy_thres": float(energy_thres),
        "time_thres": time_thres,
        "hist_bin_size": hist_bin_size,
        "hist_bin_size_samples": hist_bin_size_samples,
        "receiver_n_directions": 64 if has_directional_mics else 1,
    }
    room.rt_args = rt_args
    if hasattr(room, "simulator_state") and isinstance(room.simulator_state, dict):
        room.simulator_state["rt_needed"] = True
        room.simulator_state["ism_needed"] = int(getattr(room, "max_order", 2)) >= 0
    return rt_args


@dataclass
class SimConfig:
    """Configuration overrides passed to `hlrir.sim.trace_scene()`."""

    n_rays: int | None = None
    receiver_radius: float | None = None
    hist_bin_size: float | None = None
    time_thres: float | None = None
    energy_thres: float | None = None
    max_bounces: int = 256
    max_order: int | None = None
    receiver_n_directions: int | None = None
    directivity_mode: str = "analytic"  # "analytic" (exact CardioidFamily, 64x smaller) | "fibonacci" (64-dir grid)
    seed: int | None = None
    device: str | None = None  # Optional override: "auto", "cpu", "cuda", "cuda:0"


@dataclass
class TraceTimings:
    """Granular per-stage wall-clock timings (ms) and peak VRAM (MB)."""

    compile_cold_ms: float = 0.0
    geom_pack_ms: float = 0.0
    bvh_build_ms: float = 0.0
    ism_ms: float = 0.0
    ray_trace_ms: float = 0.0
    tail_synth_ms: float = 0.0
    peak_vram_mb: float = 0.0

    @property
    def total_compute_ms(self) -> float:
        return (
            self.geom_pack_ms
            + self.bvh_build_ms
            + self.ism_ms
            + self.ray_trace_ms
            + self.tail_synth_ms
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "compile_cold_ms": round(float(self.compile_cold_ms), 3),
            "geom_pack_ms": round(float(self.geom_pack_ms), 3),
            "bvh_build_ms": round(float(self.bvh_build_ms), 3),
            "ism_ms": round(float(self.ism_ms), 3),
            "ray_trace_ms": round(float(self.ray_trace_ms), 3),
            "tail_synth_ms": round(float(self.tail_synth_ms), 3),
            "total_compute_ms": round(float(self.total_compute_ms), 3),
            "peak_vram_mb": round(float(self.peak_vram_mb), 2),
        }


@dataclass
class TraceResult:
    """Standardized return object from `hlrir.sim.trace_scene()`."""

    rirs: list[list[np.ndarray]]
    rt_histograms: list[list[list[np.ndarray]]] | None = None
    rt_directional_responses: list[dict[str, Any]] | None = None
    timings: TraceTimings = field(default_factory=TraceTimings)
    metadata: dict[str, Any] = field(default_factory=dict)
