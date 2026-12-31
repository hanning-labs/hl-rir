"""Core semantic scene schema for hlrir RIR environments.

Provides a lightweight, JSON-serializable specification layer (`SceneSpec`)
paired with a live `pyroomacoustics.Room` (`EnvironmentScene`). Visualization,
verification, and dataset generation tools can consume either raw `pra.Room`
instances or `EnvironmentScene` objects seamlessly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyroomacoustics as pra
from scipy.signal import butter, sosfilt


@dataclass
class ObstacleSpec:
    """A 3D architectural obstacle, partition, furniture block, or robot body."""

    name: str
    kind: str  # partition, pillar, rack, furniture, counter, cubicle, shelf, vehicle, canopy, baffle, kiosk, robot_chassis, robot_turret
    center: tuple[float, float, float]
    size: tuple[float, float, float]  # (L, W, H) along local (X, Y, Z)
    yaw_rad: float = 0.0
    material_name: str = ""
    mean_absorption: float = 0.1
    mean_scattering: float = 0.2
    wall_indices: list[int] = field(default_factory=list)
    footprint_xy: np.ndarray | None = None  # (4, 2) CCW world XY corners
    z_range: tuple[float, float] = (0.0, 0.0)
    object_id: str | None = None  # Parent composite ObjectSpec.name, if part of a multi-part object
    volume_m3: float | None = None  # Exact enclosed mesh volume when built from arbitrary STL triangles

    def to_dict(self) -> dict[str, Any]:
        out = {
            "name": self.name,
            "kind": self.kind,
            "center": [round(float(v), 4) for v in self.center],
            "size": [round(float(v), 4) for v in self.size],
            "yaw_rad": round(float(self.yaw_rad), 6),
            "yaw_deg": round(float(np.degrees(self.yaw_rad)), 2),
            "material_name": self.material_name,
            "mean_absorption": round(float(self.mean_absorption), 4),
            "mean_scattering": round(float(self.mean_scattering), 4),
            "wall_indices": list(self.wall_indices),
            "footprint_xy": (
                [[round(float(x), 4), round(float(y), 4)] for x, y in self.footprint_xy]
                if self.footprint_xy is not None
                else None
            ),
            "z_range": [round(float(self.z_range[0]), 4), round(float(self.z_range[1]), 4)],
            "object_id": self.object_id,
        }
        if self.volume_m3 is not None:
            out["volume_m3"] = round(float(self.volume_m3), 6)
        return out


@dataclass
class ObjectSpec:
    """Semantic multi-part 3D object composed of one or more `ObstacleSpec` sub-parts."""

    name: str
    object_type: str  # e.g. "sofa", "dining_set", "desk_workstation", "human_standing", ...
    kind: str  # furniture, occupant, plant, appliance, rack, vehicle, equipment
    center_xy: tuple[float, float]
    yaw_rad: float = 0.0
    z_base: float = 0.0
    footprint_lwh: tuple[float, float, float] = (1.0, 1.0, 1.0)
    part_names: list[str] = field(default_factory=list)
    wall_indices: list[int] = field(default_factory=list)
    footprint_xy: np.ndarray | None = None  # (4, 2) CCW bounding footprint in world XY
    z_range: tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "object_type": self.object_type,
            "kind": self.kind,
            "center_xy": [round(float(v), 4) for v in self.center_xy],
            "yaw_rad": round(float(self.yaw_rad), 6),
            "yaw_deg": round(float(np.degrees(self.yaw_rad)), 2),
            "z_base": round(float(self.z_base), 4),
            "footprint_lwh": [round(float(v), 4) for v in self.footprint_lwh],
            "part_names": list(self.part_names),
            "wall_indices": list(self.wall_indices),
            "footprint_xy": (
                [[round(float(x), 4), round(float(y), 4)] for x, y in self.footprint_xy]
                if self.footprint_xy is not None
                else None
            ),
            "z_range": [round(float(self.z_range[0]), 4), round(float(self.z_range[1]), 4)],
        }


@dataclass
class WallTag:
    """Semantic metadata for a single wall in `room.walls`."""

    wall_index: int
    wall_name: str
    role: str  # floor, ceiling, wall, facade, glass, open_sky, open_portal, obstacle, robot_chassis, robot_turret
    material_name: str
    mean_absorption: float
    mean_scattering: float
    obstacle_name: str | None = None
    is_open: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_index": int(self.wall_index),
            "wall_name": self.wall_name,
            "role": self.role,
            "material_name": self.material_name,
            "mean_absorption": round(float(self.mean_absorption), 4),
            "mean_scattering": round(float(self.mean_scattering), 4),
            "obstacle_name": self.obstacle_name,
            "is_open": bool(self.is_open),
        }


@dataclass
class SourceSpec:
    """Metadata for a sound source in `room.sources`."""

    index: int
    role: str  # "event", "noise", "ego", or custom
    position: tuple[float, float, float]
    label: str = ""
    azimuth_rad: float | None = None
    elevation_rad: float | None = None
    doa_xyz: tuple[float, float, float] | None = None
    distance_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "index": int(self.index),
            "role": self.role,
            "position": [round(float(v), 4) for v in self.position],
            "label": self.label or self.role,
        }
        if self.azimuth_rad is not None and self.elevation_rad is not None:
            out["azimuth_rad"] = round(float(self.azimuth_rad), 6)
            out["azimuth_deg"] = round(float(np.degrees(self.azimuth_rad)), 2)
            out["elevation_rad"] = round(float(self.elevation_rad), 6)
            out["elevation_deg"] = round(float(np.degrees(self.elevation_rad)), 2)
        if self.doa_xyz is not None:
            out["doa_xyz"] = [round(float(v), 6) for v in self.doa_xyz]
        if self.distance_m is not None:
            out["distance_m"] = round(float(self.distance_m), 4)
        return out


def compute_source_doa(
    src_pos: tuple[float, float, float] | np.ndarray,
    mic_positions: np.ndarray,
    yaw_rad: float = 0.0,
) -> dict[str, Any]:
    """Compute source Direction of Arrival (DOA) in the robot/array local frame.

    Coordinate convention (right-handed, robot-centric):
      - Origin: mic array centroid ``mean(mic_positions, axis=0)``
      - Local +X: robot forward (world X rotated by ``yaw_rad``)
      - Local +Y: robot left    (world Y rotated by ``yaw_rad``)
      - Local +Z: up            (world +Z)
      - ``azimuth_rad``   in ``[-pi, pi]``: ``atan2(y_local, x_local)``
        (0 = forward, +pi/2 = left, -pi/2 = right, +/-pi = behind)
      - ``elevation_rad`` in ``[-pi/2, pi/2]``: ``atan2(z_local, hypot(x_local, y_local))``
        (+pi/2 = straight up, -pi/2 = straight down)
      - ``xyz``: unit direction vector ``(cos(el)*cos(az), cos(el)*sin(az), sin(el))``
    """
    mics = np.asarray(mic_positions, dtype=float)
    if mics.ndim == 1:
        mics = mics[None, :]
    centroid = np.mean(mics, axis=0)
    delta_w = np.asarray(src_pos, dtype=float) - centroid
    dist = float(np.linalg.norm(delta_w))

    c = float(np.cos(yaw_rad))
    s = float(np.sin(yaw_rad))
    # Rotate world vector by -yaw_rad around +Z into robot body frame
    x_loc = c * float(delta_w[0]) + s * float(delta_w[1])
    y_loc = -s * float(delta_w[0]) + c * float(delta_w[1])
    z_loc = float(delta_w[2])

    horiz = float(np.hypot(x_loc, y_loc))
    az = float(np.arctan2(y_loc, x_loc))
    el = float(np.arctan2(z_loc, horiz))
    if dist > 1e-12:
        ux, uy, uz = x_loc / dist, y_loc / dist, z_loc / dist
    else:
        ux, uy, uz = 1.0, 0.0, 0.0

    return {
        "azimuth_rad": az,
        "elevation_rad": el,
        "azimuth_deg": float(np.degrees(az)),
        "elevation_deg": float(np.degrees(el)),
        "xyz": [ux, uy, uz],
        "distance_m": dist,
        "mic_centroid": [float(centroid[0]), float(centroid[1]), float(centroid[2])],
    }


@dataclass
class MicArraySpec:
    """Metadata for microphones in `room.mic_array`."""

    positions: np.ndarray  # shape (N, 3), row m <-> room.rir[m]
    layout: str = "single"
    n_mics: int = 1
    robot_center_xy: tuple[float, float] | None = None
    yaw_rad: float | None = None
    chassis_lwh: tuple[float, float, float] | None = None
    chassis_z_clearance: float | None = None
    turret_w: float | None = None
    turret_h: float | None = None
    ring_radius: float | None = None
    form_factor: str = "unitree_g1"
    housing_filter: str = "metal_cavity"
    aperture_m: float | None = None
    z_aperture_m: float | None = None
    centroid: tuple[float, float, float] | None = None
    directivities: list[dict[str, Any]] | None = None
    body_parts: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "positions": [[round(float(v), 4) for v in row] for row in self.positions],
            "layout": self.layout,
            "n_mics": int(self.n_mics),
            "form_factor": self.form_factor,
            "housing_filter": self.housing_filter,
            "aperture_m": round(float(self.aperture_m), 4) if self.aperture_m is not None else None,
            "z_aperture_m": (
                round(float(self.z_aperture_m), 4)
                if self.z_aperture_m is not None
                else None
            ),
            "centroid": (
                [round(float(v), 4) for v in self.centroid]
                if self.centroid is not None
                else None
            ),
            "directivities": list(self.directivities) if self.directivities is not None else None,
            "body_parts": list(self.body_parts) if self.body_parts is not None else None,
            "robot_center_xy": (
                [round(float(v), 4) for v in self.robot_center_xy]
                if self.robot_center_xy is not None
                else None
            ),
            "yaw_rad": round(float(self.yaw_rad), 6) if self.yaw_rad is not None else None,
            "yaw_deg": (
                round(float(np.degrees(self.yaw_rad)), 2)
                if self.yaw_rad is not None
                else None
            ),
            "chassis_lwh": (
                [round(float(v), 4) for v in self.chassis_lwh]
                if self.chassis_lwh is not None
                else None
            ),
            "chassis_z_clearance": (
                round(float(self.chassis_z_clearance), 4)
                if self.chassis_z_clearance is not None
                else None
            ),
            "turret_w": round(float(self.turret_w), 4) if self.turret_w is not None else None,
            "turret_h": round(float(self.turret_h), 4) if self.turret_h is not None else None,
            "ring_radius": (
                round(float(self.ring_radius), 4) if self.ring_radius is not None else None
            ),
        }


@dataclass
class AcousticStats:
    """Measured and theoretical acoustic summary."""

    rt60_s: float | None = None
    rt60_sabine_s: float | None = None
    rt60_eyring_s: float | None = None
    event_drr_db: float | None = None
    noise_drr_db: float | None = None
    event_dist_m: float | None = None
    event_dist_min_m: float | None = None
    event_dist_median_m: float | None = None
    volume_m3: float | None = None
    surface_area_m2: float | None = None

    def to_dict(self) -> dict[str, Any]:
        def _r(v: float | None, nd: int = 3) -> float | None:
            if v is None or not np.isfinite(v):
                return None
            return round(float(v), nd)

        return {
            "rt60_s": _r(self.rt60_s, 3),
            "rt60_sabine_s": _r(self.rt60_sabine_s, 3),
            "rt60_eyring_s": _r(self.rt60_eyring_s, 3),
            "event_drr_db": _r(self.event_drr_db, 2),
            "noise_drr_db": _r(self.noise_drr_db, 2),
            "event_dist_m": _r(self.event_dist_m, 3),
            "event_dist_min_m": _r(self.event_dist_min_m, 3),
            "event_dist_median_m": _r(self.event_dist_median_m, 3),
            "volume_m3": _r(self.volume_m3, 2),
            "surface_area_m2": _r(self.surface_area_m2, 2),
        }


@dataclass
class PlacementHints:
    """Per-room default placement bounds for sources, mics, and robots."""

    wall_margin: float
    mic_z_range: tuple[float, float]
    src_z_range: tuple[float, float]
    min_src_mic_dist: float = 0.50
    # Optional list of walkable (polygon_xy, z_min, z_max) surfaces for multi-level rooms
    # (e.g., stairwell landings) so sources/mics never float in empty mid-air.
    support_surfaces: list[tuple[np.ndarray, float, float]] | None = None


@dataclass
class EnvInfo:
    """Registry descriptor for an environment archetype."""

    name: str
    title: str
    description: str
    category: str  # non_convex, cluttered, acoustic_regime, semi_outdoor
    is_semi_outdoor: bool = False
    supports_robot: bool = True
    default_count: int = 150


@dataclass
class RobotMeshSpec:
    """Full CAD STL / MJCF robot mesh metadata + live asset reference for GPU/viz backends."""

    name: str
    source_path: str
    center_xy: tuple[float, float]
    yaw_rad: float
    z_offset: float
    size_lwh: tuple[float, float, float]
    total_cad_triangles: int
    keyframe: str = "stand"
    part_names: list[str] = field(default_factory=list)
    part_materials: dict[str, dict[str, Any]] = field(default_factory=dict)
    asset: Any = field(default=None, repr=False)  # Live `RobotMeshAsset` holding full CAD STL triangles

    def world_triangles(self) -> np.ndarray:
        """Return the full CAD STL triangles `(T_total, 3, 3)` transformed into world coordinates."""
        if self.asset is None:
            return np.zeros((0, 3, 3), dtype=np.float64)
        return self.asset.world_triangles(self.center_xy, self.yaw_rad, self.z_offset)

    def world_triangles_with_parts(
        self, *, dtype: Any = np.float32
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Return `(world_triangles (T, 3, 3), part_ids (T,) int32, part_material_hints)`."""
        if self.asset is None:
            return (
                np.zeros((0, 3, 3), dtype=dtype),
                np.zeros((0,), dtype=np.int32),
                [],
            )
        return self.asset.world_triangles_with_parts(
            self.center_xy, self.yaw_rad, self.z_offset, dtype=dtype
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_path": self.source_path,
            "center_xy": [round(float(v), 4) for v in self.center_xy],
            "yaw_rad": round(float(self.yaw_rad), 6),
            "yaw_deg": round(float(np.degrees(self.yaw_rad)), 2),
            "z_offset": round(float(self.z_offset), 4),
            "size_lwh": [round(float(v), 4) for v in self.size_lwh],
            "total_cad_triangles": int(self.total_cad_triangles),
            "keyframe": self.keyframe,
            "part_names": list(self.part_names),
        }


@dataclass
class SceneSpec:
    """Pure semantic & geometric specification of an acoustic environment."""

    env_name: str
    title: str
    description: str
    category: str
    seed: int
    fs: int
    footprint_xy: np.ndarray  # (K, 2) CCW outer floor polygon vertices in world meters
    height: float
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    is_semi_outdoor: bool = False
    is_convex: bool = True
    materials_used: dict[str, str] = field(default_factory=dict)
    wall_tags: list[WallTag] = field(default_factory=list)
    obstacles: list[ObstacleSpec] = field(default_factory=list)
    objects: list[ObjectSpec] = field(default_factory=list)
    sources: list[SourceSpec] = field(default_factory=list)
    mic_array: MicArraySpec | None = None
    robot_mesh: RobotMeshSpec | None = None
    acoustics: AcousticStats = field(default_factory=AcousticStats)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def room_dim(self) -> list[float]:
        """Bounding-box (length_x, width_y, height_z) extents in meters."""
        return [
            float(self.bounds_max[0] - self.bounds_min[0]),
            float(self.bounds_max[1] - self.bounds_min[1]),
            float(self.bounds_max[2] - self.bounds_min[2]),
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "env_name": self.env_name,
            "title": self.title,
            "description": self.description,
            "category": self.category,
            "seed": int(self.seed),
            "fs": int(self.fs),
            "footprint_xy": [
                [round(float(x), 4), round(float(y), 4)] for x, y in self.footprint_xy
            ],
            "height": round(float(self.height), 4),
            "bounds_min": [round(float(v), 4) for v in self.bounds_min],
            "bounds_max": [round(float(v), 4) for v in self.bounds_max],
            "room_dim": [round(v, 4) for v in self.room_dim],
            "is_semi_outdoor": bool(self.is_semi_outdoor),
            "is_convex": bool(self.is_convex),
            "materials_used": dict(self.materials_used),
            "wall_tags": [t.to_dict() for t in self.wall_tags],
            "obstacles": [o.to_dict() for o in self.obstacles],
            "objects": [obj.to_dict() for obj in self.objects],
            "sources": [s.to_dict() for s in self.sources],
            "mic_array": self.mic_array.to_dict() if self.mic_array is not None else None,
            "robot_mesh": self.robot_mesh.to_dict() if self.robot_mesh is not None else None,
            "acoustics": self.acoustics.to_dict(),
            "extra": dict(self.extra),
        }


def compute_drr_db(
    raw_rir: np.ndarray,
    fs: int,
    direct_ms: float = 5.0,
    t_min_s: float | None = None,
) -> float:
    """Compute Direct-to-Reverberant Ratio (dB) from a single-channel RIR.

    When `t_min_s` is provided (C5 fix), anchors onset deterministically at
    `int(round(t_min_s * fs))` (preserving full `fdl2` sinc pre-ringing) on all
    LOS/near-LOS paths; on deep NLOS paths (where walls/racks block straight-line
    propagation so energy in `[t_min, t_min + direct_ms]` is < 15% of peak),
    anchors to the earliest physical wavefront arrival (`- fdl2`).
    """
    rir = np.asarray(raw_rir, dtype=np.float64)
    if rir.size == 0:
        return 0.0
    fdl2 = int(pra.constants.get("frac_delay_length")) // 2
    if t_min_s is not None and np.isfinite(t_min_s) and t_min_s >= 0.0:
        onset_geom = min(max(0, int(round(t_min_s * fs))), max(0, rir.size - 1))
        direct_samples = max(1, fdl2 + int(round((direct_ms / 1000.0) * fs)))
        after = np.abs(rir[onset_geom:])
        peak = float(np.max(after)) if after.size else 0.0
        win_peak = float(np.max(after[:direct_samples])) if after.size else 0.0
        if peak > 0.0 and win_peak >= 0.15 * peak:
            onset = onset_geom
        else:
            above = np.where(after >= 0.05 * peak)[0] if peak > 0.0 else np.array([], dtype=int)
            onset = max(onset_geom, onset_geom + int(above[0]) - fdl2) if above.size else onset_geom
    else:
        onset = int(np.argmax(np.abs(rir)))
        direct_samples = max(1, int(round((direct_ms / 1000.0) * fs)))
    tail = rir[onset:]
    direct_e = float(np.sum(tail[:direct_samples] ** 2)) + 1e-12
    reverb_e = float(np.sum(tail[direct_samples:] ** 2)) + 1e-12
    return float(10.0 * np.log10(direct_e / reverb_e))


def measure_rir_rt60(rir: np.ndarray, fs: int, decay_db: int = 30) -> float | None:
    """Measure RT60 cleanly on a single RIR waveform, safe on sparse semi-outdoor tails.

    Computes the Schroeder backward-integrated EDC from the earliest direct/first
    wavefront onset (so propagation delay is excluded), validates the linear T30
    regression against R^2 >= 0.80 and the actual observed -60 dB decay duration
    (preventing sparse discrete-echo outdoor plateaus from extrapolating a 0.25 s
    RIR into 15+ s), and falls back cleanly to observed -60 dB decay time.
    """
    arr = np.asarray(rir, dtype=np.float64)
    if arr.size < 32 or not np.isfinite(arr).all():
        return None
    peak = float(np.max(np.abs(arr)))
    if peak <= 0.0:
        return None

    # Anchor EDC at earliest significant energy arrival (>= 5% of peak)
    above_start = np.where(np.abs(arr) >= 0.05 * peak)[0]
    i_start = int(above_start[0]) if above_start.size > 0 else int(np.argmax(np.abs(arr)))
    tail = arr[i_start:]
    if tail.size < 16:
        return None

    # Observed active -60 dB duration from onset
    active = np.where(np.abs(tail) >= peak * 1e-3)[0]
    obs_active_s = float(active[-1] + 1) / float(fs) if active.size > 0 else float(tail.size) / float(fs)

    # Schroeder backward-integrated Energy Decay Curve (dB)
    e_cum = np.cumsum(tail[::-1] ** 2)[::-1]
    e0 = float(e_cum[0])
    if e0 <= 0.0:
        return None
    edc_db = 10.0 * np.log10(np.maximum(e_cum / e0, 1e-30))

    # Observed EDC -60 dB crossing time (hard physical upper anchor for sparse echoes)
    idx60 = np.where(edc_db <= -60.0)[0]
    t_obs60 = float(idx60[0]) / float(fs) if idx60.size > 0 else obs_active_s
    t_obs60 = max(t_obs60, 0.02)

    # Try linear regression over [-5, -5 - db] (inclusive endpoint i1!)
    for db in (decay_db, 20):
        lo_db, hi_db = -5.0, -5.0 - float(db)
        i0_arr = np.where(edc_db <= lo_db)[0]
        i1_arr = np.where(edc_db <= hi_db)[0]
        if i0_arr.size == 0 or i1_arr.size == 0:
            continue
        i0 = int(i0_arr[0])
        i1 = int(i1_arr[0])
        if i1 <= i0 + 4:
            continue
        # Include endpoint i1 so step drops are never excluded from the regression!
        t_seg = np.arange(i0, i1 + 1, dtype=np.float64) / float(fs)
        y_seg = edc_db[i0 : i1 + 1]
        if float(y_seg[0] - y_seg[-1]) < 0.65 * float(db):
            continue
        slope, intercept = np.polyfit(t_seg, y_seg, 1)
        if slope >= -1e-6:
            continue
        y_hat = slope * t_seg + intercept
        ss_res = float(np.sum((y_seg - y_hat) ** 2))
        ss_tot = float(np.sum((y_seg - np.mean(y_seg)) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        rt60_fit = float(-60.0 / slope)
        # Accept linear fit only when decay is genuinely exponential AND consistent with -60 dB drop
        if (
            np.isfinite(rt60_fit)
            and 0.02 <= rt60_fit <= 25.0
            and r2 >= 0.80
            and rt60_fit <= max(1.65 * t_obs60, t_obs60 + 0.15)
        ):
            return rt60_fit

    # Non-exponential / sparse discrete-echo fallback: direct observed -60 dB EDC decay
    return float(np.clip(t_obs60, 0.02, 25.0))


def _synthesize_diffracted_impulse(
    n_samples: int,
    pos_samples: float,
    fs: int,
    cutoff_hz: float,
    target_peak: float,
    fdl2: int,
) -> np.ndarray:
    """Synthesize a causal, bandlimited low-pass diffracted impulse around an obstacle."""
    n_len = max(int(n_samples), int(np.ceil(pos_samples)) + fdl2 + int(0.015 * fs))
    imp = np.zeros(n_len, dtype=np.float64)
    center = int(round(pos_samples))
    frac = pos_samples - center
    # Hann-windowed sinc matching pyroomacoustics fractional-delay kernel width
    k = np.arange(-fdl2, fdl2 + 1, dtype=np.float64)
    win = np.hanning(len(k))
    kernel = np.sinc(k - frac) * win
    i0 = center - fdl2
    for j, val in enumerate(kernel):
        idx = i0 + j
        if 0 <= idx < n_len:
            imp[idx] += val

    nyq = 0.5 * float(fs)
    wn = float(np.clip(cutoff_hz / nyq, 0.01, 0.85))
    sos = butter(2, wn, btype="low", output="sos")
    diff = sosfilt(sos, imp)
    d_peak = float(np.max(np.abs(diff)))
    if d_peak > 0.0:
        diff = diff * (float(target_peak) / d_peak)
    return diff


def _apply_optical_shadow_diffraction_floor(scene: "EnvironmentScene") -> None:
    """Prevent dead all-zero channels on optically shadowed mics (e.g., semi-outdoor robot arrays).

    Pure geometrical acoustics (ISM + ray tracing) lacks wave diffraction, so in
    semi-outdoor spaces with anechoic sky (`alpha=1.0`), a mic strictly behind a
    robot chassis/turret can receive 0 ISM paths and 0 RT hits (literal 0.0 RIR).
    When any mic channel has < 1e-4 of the array peak (or 0.0), adds a deterministic,
    causal low-pass diffracted bypass arrival delayed by the acoustic detour distance
    around the obstacle and attenuated by ~-23 dB, preserving physical ITD and ILD.
    """
    room = scene.room
    if not room.rir or scene.spec.mic_array is None or not room.sources:
        return
    n_mics = len(room.rir)
    n_srcs = len(room.rir[0])
    if n_mics == 0 or n_srcs == 0:
        return

    fs = int(scene.spec.fs)
    c = float(room.c)
    fdl2 = int(pra.constants.get("frac_delay_length")) // 2
    mic_pts = np.asarray(scene.spec.mic_array.positions, dtype=float)

    # Determine characteristic diffracting obstacle scale (chassis width or turret width)
    w_obs = 0.50
    if scene.spec.mic_array.layout == "top_ring_turret" and scene.spec.mic_array.turret_w:
        w_obs = float(scene.spec.mic_array.turret_w)
    elif scene.spec.mic_array.chassis_lwh is not None:
        w_obs = float(min(scene.spec.mic_array.chassis_lwh[0], scene.spec.mic_array.chassis_lwh[1]))
    delta_detour = 0.25 * w_obs
    f_diff = float(np.clip(c / (2.0 * max(w_obs, 0.12)), 350.0, 1600.0))

    for s in range(n_srcs):
        src_pos = np.asarray(room.sources[s].position, dtype=float)
        peaks = [float(np.max(np.abs(room.rir[m][s]))) if len(room.rir[m][s]) else 0.0 for m in range(n_mics)]
        max_peak = max(peaks) if peaks else 0.0
        dead_thresh = max(1e-8, 1e-4 * max_peak)
        dead_mics = [m for m in range(n_mics) if peaks[m] < dead_thresh]
        if not dead_mics:
            continue

        if max_peak > 1e-8:
            ref_m = int(np.argmax(peaks))
            d_ref = max(0.1, float(np.linalg.norm(mic_pts[ref_m] - src_pos)))
        else:
            ref_m = -1
            d_ref = 1.0

        base_len = max(len(room.rir[m][s]) for m in range(n_mics))
        for m in dead_mics:
            d_m = float(np.linalg.norm(mic_pts[m] - src_pos))
            d_eff = d_m + delta_detour
            pos_samples = (d_eff / c) * fs + float(fdl2)
            if ref_m >= 0:
                target_peak = 0.07 * max_peak * (d_ref / max(d_eff, 0.1))
            else:
                target_peak = 0.10 / (4.0 * np.pi * max(d_eff, 0.2))

            diff_ir = _synthesize_diffracted_impulse(
                base_len, pos_samples, fs, f_diff, target_peak, fdl2
            )
            cur = np.asarray(room.rir[m][s], dtype=np.float64)
            out_len = max(cur.size, diff_ir.size)
            combined = np.zeros(out_len, dtype=np.float64)
            combined[: cur.size] += cur
            combined[: diff_ir.size] += diff_ir
            room.rir[m][s] = combined


def measure_robust_rt60(room: pra.Room, mic_idx: int = 0, src_idx: int = 0) -> float:
    """Measure RT60 on a single (mic, src) path (M3 fix: 15x faster than room.measure_rt60)."""
    if room.rir and mic_idx < len(room.rir) and src_idx < len(room.rir[mic_idx]):
        val = measure_rir_rt60(room.rir[mic_idx][src_idx], room.fs, decay_db=30)
        if val is not None:
            return val
    for formula in ("eyring", "sabine"):
        try:
            val = float(room.rt60_theory(formula=formula))
            if np.isfinite(val) and val > 0:
                return val
        except Exception:
            continue
    return 0.0


@dataclass
class EnvironmentScene:
    """Live built `pyroomacoustics.Room` paired with its semantic `SceneSpec`."""

    room: pra.Room
    spec: SceneSpec

    @property
    def env_name(self) -> str:
        return self.spec.env_name

    @property
    def title(self) -> str:
        return self.spec.title

    @property
    def description(self) -> str:
        return self.spec.description

    @property
    def footprint_xy(self) -> np.ndarray:
        return self.spec.footprint_xy

    @property
    def obstacles(self) -> list[ObstacleSpec]:
        return self.spec.obstacles

    @property
    def objects(self) -> list[ObjectSpec]:
        return self.spec.objects

    def add_object(
        self,
        object_type: str,
        *,
        center_xy: tuple[float, float] | None = None,
        yaw_rad: float | None = None,
        z_base: float = 0.0,
        scale: float = 1.0,
        name: str | None = None,
        rng: np.random.Generator | None = None,
        wall_margin: float = 0.12,
        obstacle_margin: float = 0.14,
        source_margin: float = 0.25,
        rebuild: bool = True,
        allow_overlap: bool = False,
    ) -> ObjectSpec:
        """Add a realistic multi-part 3D object into this live scene."""
        from hlrir.envs.objects import add_object as _add_object

        return _add_object(
            self,
            object_type,
            center_xy=center_xy,
            yaw_rad=yaw_rad,
            z_base=z_base,
            scale=scale,
            name=name,
            rng=rng,
            wall_margin=wall_margin,
            obstacle_margin=obstacle_margin,
            source_margin=source_margin,
            rebuild=rebuild,
            allow_overlap=allow_overlap,
        )

    def populate_objects(
        self,
        object_types: list[str] | tuple[str, ...] | None = None,
        *,
        n_objects: int | None = None,
        rng: np.random.Generator | None = None,
        wall_margin: float = 0.15,
        obstacle_margin: float = 0.20,
        source_margin: float = 0.30,
        rebuild: bool = True,
    ) -> list[ObjectSpec]:
        """Auto-place multiple collision-free realistic objects into this live scene."""
        from hlrir.envs.objects import populate_objects as _populate_objects

        return _populate_objects(
            self,
            object_types=object_types,
            n_objects=n_objects,
            rng=rng,
            wall_margin=wall_margin,
            obstacle_margin=obstacle_margin,
            source_margin=source_margin,
            rebuild=rebuild,
        )

    @property
    def wall_tags(self) -> list[WallTag]:
        return self.spec.wall_tags

    @property
    def sources(self) -> list[SourceSpec]:
        return self.spec.sources

    @property
    def mic_array(self) -> MicArraySpec | None:
        return self.spec.mic_array

    @property
    def robot_mesh(self) -> RobotMeshSpec | None:
        return self.spec.robot_mesh

    @property
    def acoustics(self) -> AcousticStats:
        return self.spec.acoustics

    @property
    def rirs_computed(self) -> bool:
        return bool(self.room.simulator_state.get("rir_done", False))

    def is_inside_air(
        self, pt: tuple[float, float, float] | np.ndarray, *, pad: float = 0.0
    ) -> bool:
        """Pure-NumPy exact check that `pt` is inside free room air (outside obstacles/robot)."""
        from hlrir.envs.geometry import OrientedBox, point_in_room_air, rot2d

        robot_boxes: list[OrientedBox] = []
        rm = self.spec.robot_mesh
        if rm is not None and rm.asset is not None:
            R = rot2d(rm.yaw_rad)
            cxy = np.asarray(rm.center_xy, dtype=float)
            for part in rm.asset.parts:
                lo, hi = part.bounds_min, part.bounds_max
                ctr_loc = 0.5 * (lo + hi)
                sz = np.maximum(hi - lo, 1e-4)
                ctr_xy = ctr_loc[:2] @ R.T + cxy
                robot_boxes.append(
                    OrientedBox(
                        name=part.name,
                        kind="robot_chassis",
                        center=(float(ctr_xy[0]), float(ctr_xy[1]), float(ctr_loc[2] + rm.z_offset)),
                        size=(float(sz[0]), float(sz[1]), float(sz[2])),
                        yaw_rad=float(rm.yaw_rad),
                    )
                )
        return point_in_room_air(
            pt,
            self.spec.footprint_xy,
            self.spec.height,
            self.spec.obstacles,
            pad=pad,
            robot_boxes=robot_boxes,
        )

    def min_propagation_time_s(self, src_idx: int) -> float | None:
        """Exact geometric earliest travel time `min_m ||mic_m - src|| / c` in seconds."""
        if (
            self.spec.mic_array is None
            or not self.spec.sources
            or src_idx >= len(self.room.sources)
        ):
            return None
        src_pos = np.asarray(self.room.sources[src_idx].position, dtype=float)
        dists = np.linalg.norm(self.spec.mic_array.positions - src_pos[None, :], axis=1)
        return float(np.min(dists)) / float(self.room.c)

    def populate_geometry_acoustics(self) -> None:
        """Populate volume, surface area, and theoretical RT60s without requiring RIRs."""
        try:
            self.spec.acoustics.volume_m3 = float(self.room.get_volume())
        except Exception:
            self.spec.acoustics.volume_m3 = None
        try:
            self.spec.acoustics.surface_area_m2 = float(
                sum(w.area() for w in self.room.walls)
            )
        except Exception:
            self.spec.acoustics.surface_area_m2 = None
        for attr, formula in (("rt60_sabine_s", "sabine"), ("rt60_eyring_s", "eyring")):
            try:
                val = float(self.room.rt60_theory(formula=formula))
                setattr(self.spec.acoustics, attr, val if np.isfinite(val) else None)
            except Exception:
                setattr(self.spec.acoustics, attr, None)

        if self.spec.mic_array is not None:
            mic_pts = np.asarray(self.spec.mic_array.positions, dtype=float)
            if mic_pts.ndim == 2 and mic_pts.shape[0] > 0:
                centroid = np.mean(mic_pts, axis=0)
                self.spec.mic_array.centroid = (
                    float(centroid[0]),
                    float(centroid[1]),
                    float(centroid[2]),
                )
                self.spec.mic_array.z_aperture_m = float(
                    np.max(mic_pts[:, 2]) - np.min(mic_pts[:, 2])
                )

            yaw = float(self.spec.mic_array.yaw_rad or 0.0)
            for src in self.spec.sources:
                doa = compute_source_doa(src.position, mic_pts, yaw_rad=yaw)
                src.azimuth_rad = doa["azimuth_rad"]
                src.elevation_rad = doa["elevation_rad"]
                src.doa_xyz = (
                    float(doa["xyz"][0]),
                    float(doa["xyz"][1]),
                    float(doa["xyz"][2]),
                )
                src.distance_m = doa["distance_m"]

        if self.spec.mic_array is not None and self.spec.sources:
            ev_sources = [s for s in self.spec.sources if s.role == "event"]
            ev = ev_sources[0] if ev_sources else self.spec.sources[0]
            dists = np.linalg.norm(
                self.spec.mic_array.positions - np.asarray(ev.position, dtype=float)[None, :],
                axis=1,
            )
            self.spec.acoustics.event_dist_min_m = float(np.min(dists))
            self.spec.acoustics.event_dist_median_m = float(np.median(dists))
            self.spec.acoustics.event_dist_m = float(np.median(dists))

    def compute_rir(
        self,
        force: bool = False,
        *,
        backend: str = "auto",
        backend_config: Any = None,
    ) -> None:
        """Compute RIRs on `self.room` via `backend` and populate `spec.acoustics`."""
        if force or not self.rirs_computed:
            from hlrir.backends import get_backend

            be = get_backend(backend)
            trace_res = be.compute_rir(self, config=backend_config)
            self.spec.extra["backend"] = {
                **trace_res.metadata,
                "timings": trace_res.timings.to_dict(),
            }
            _apply_optical_shadow_diffraction_floor(self)
        self.populate_geometry_acoustics()

        if self.room.rir and len(self.room.rir) > 0 and len(self.room.rir[0]) > 0:
            ev_idx: int | None = None
            noise_idx: int | None = None
            for s in self.spec.sources:
                if s.role == "event" and ev_idx is None:
                    ev_idx = s.index
                elif s.role == "noise" and noise_idx is None:
                    noise_idx = s.index
            if ev_idx is None:
                ev_idx = 0

            # M3 fix: measure T30 on event path only (fast & decoupled from ego_rir)
            rt60_vals = []
            for m in range(len(self.room.rir)):
                v = measure_rir_rt60(self.room.rir[m][ev_idx], self.spec.fs, decay_db=30)
                if v is not None:
                    rt60_vals.append(v)
            if rt60_vals:
                self.spec.acoustics.rt60_s = float(np.median(rt60_vals))
            else:
                self.spec.acoustics.rt60_s = measure_robust_rt60(self.room, 0, ev_idx)

            ev_src_pos = np.asarray(self.room.sources[ev_idx].position, dtype=float)
            ev_drrs = []
            for m in range(len(self.room.rir)):
                t_m = (
                    float(np.linalg.norm(self.spec.mic_array.positions[m] - ev_src_pos))
                    / float(self.room.c)
                    if self.spec.mic_array is not None
                    else None
                )
                ev_drrs.append(compute_drr_db(self.room.rir[m][ev_idx], self.spec.fs, t_min_s=t_m))
            self.spec.acoustics.event_drr_db = float(np.median(ev_drrs))

            if noise_idx is not None and noise_idx < len(self.room.rir[0]):
                n_src_pos = np.asarray(self.room.sources[noise_idx].position, dtype=float)
                n_drrs = []
                for m in range(len(self.room.rir)):
                    t_m = (
                        float(np.linalg.norm(self.spec.mic_array.positions[m] - n_src_pos))
                        / float(self.room.c)
                        if self.spec.mic_array is not None
                        else None
                    )
                    n_drrs.append(
                        compute_drr_db(self.room.rir[m][noise_idx], self.spec.fs, t_min_s=t_m)
                    )
                self.spec.acoustics.noise_drr_db = float(np.median(n_drrs))

    def to_dict(self) -> dict[str, Any]:
        return self.spec.to_dict()
