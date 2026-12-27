"""Core protocol and configuration types for `hlrir.backends`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class BackendConfig:
    """Configuration overrides passed to an `AcousticBackend`."""

    n_rays: int | None = None
    receiver_radius: float | None = None
    hist_bin_size: float | None = None
    time_thres: float | None = None
    energy_thres: float | None = None
    max_bounces: int = 256
    max_order: int | None = None
    receiver_n_directions: int | None = None
    directivity_mode: str = "analytic"  # "analytic" (exact CardioidFamily, 64x smaller) | "fibonacci" (64-dir grid)
    use_full_cad: bool = True  # Set False for matched-proxy parity tests vs libroom
    seed: int | None = None
    device: str | None = None  # e.g. "cpu", "cuda:0"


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
    """Standardized return object from any `AcousticBackend.compute_rir()`."""

    rirs: list[list[np.ndarray]]
    rt_histograms: list[list[list[np.ndarray]]] | None = None
    rt_directional_responses: list[dict[str, Any]] | None = None
    timings: TraceTimings = field(default_factory=TraceTimings)
    metadata: dict[str, Any] = field(default_factory=dict)


class AcousticBackend(Protocol):
    """Framework-agnostic acoustic simulation backend contract."""

    name: str

    def is_available(self) -> bool:
        """Return True if this backend can execute on the current machine."""
        ...

    def compute_rir(
        self, scene_or_room: Any, config: BackendConfig | None = None
    ) -> TraceResult:
        """Compute RIRs for every `(mic, source)` pair and populate `room.rir`."""
        ...
