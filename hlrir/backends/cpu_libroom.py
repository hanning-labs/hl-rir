"""Reference CPU `pyroomacoustics` / `libroom` backend (parity & profiling oracle).

Retained during Steps 0-4 for side-by-side `libroom -> warp-cpu -> warp-gpu`
numerical parity and throughput benchmarks; scheduled for full removal in Step 5.
"""

from __future__ import annotations

import time
from typing import Any

import pyroomacoustics as pra

from hlrir.backends.base import BackendConfig, TraceResult, TraceTimings


class LibroomBackend:
    """Wraps existing `pyroomacoustics` / `libroom` hybrid ISM + RT solver."""

    name: str = "libroom"

    def is_available(self) -> bool:
        return True

    def compute_rir(
        self, scene_or_room: Any, config: BackendConfig | None = None
    ) -> TraceResult:
        room: pra.Room = (
            scene_or_room.room if hasattr(scene_or_room, "room") else scene_or_room
        )

        # Apply optional RT config overrides before running
        if config is not None and room.simulator_state.get("rt_needed", False):
            rt_updates: dict[str, Any] = {}
            if config.n_rays is not None:
                rt_updates["n_rays"] = int(config.n_rays)
            if config.receiver_radius is not None:
                rt_updates["receiver_radius"] = float(config.receiver_radius)
            if config.hist_bin_size is not None:
                rt_updates["hist_bin_size"] = float(config.hist_bin_size)
            if config.time_thres is not None:
                rt_updates["time_thres"] = float(config.time_thres)
            if config.energy_thres is not None:
                rt_updates["energy_thres"] = float(config.energy_thres)
            if config.receiver_n_directions is not None:
                rt_updates["receiver_n_directions"] = int(config.receiver_n_directions)
            if rt_updates:
                merged = dict(room.rt_args)
                merged.pop("hist_bin_size_samples", None)
                merged.update(rt_updates)
                room.set_ray_tracing(**merged)

        timings = TraceTimings()

        t_ism0 = time.perf_counter()
        if room.simulator_state.get("ism_needed", False) and not room.simulator_state.get(
            "ism_done", False
        ):
            room.image_source_model()
        timings.ism_ms = (time.perf_counter() - t_ism0) * 1000.0

        t_rt0 = time.perf_counter()
        if room.simulator_state.get("rt_needed", False) and not room.simulator_state.get(
            "rt_done", False
        ):
            room.ray_tracing()
        timings.ray_trace_ms = (time.perf_counter() - t_rt0) * 1000.0

        t_syn0 = time.perf_counter()
        room.compute_rir()
        timings.tail_synth_ms = (time.perf_counter() - t_syn0) * 1000.0

        return TraceResult(
            rirs=room.rir,
            rt_histograms=getattr(room, "rt_histograms", None),
            rt_directional_responses=getattr(room, "rt_directional_responses", None),
            timings=timings,
            metadata={
                "backend": self.name,
                "pra_version": pra.__version__,
                "n_walls": len(room.walls),
                "n_rays": int(room.rt_args.get("n_rays", 0)),
                "receiver_radius_m": float(room.rt_args.get("receiver_radius", 0.0)),
            },
        )
