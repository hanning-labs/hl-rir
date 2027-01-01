"""General-purpose STL / MuJoCo Menagerie robot placement, N-mic arrays, and RIR DSP.

Loads any CAD `.stl` / `.obj` mesh or MuJoCo Menagerie `.xml` robot directory
(defaulting to the bundled Unitree G1 full 393,270-triangle CAD STLs), places it
collision-free inside any `EnvironmentScene`, attaches its full CAD STL metadata
(`RobotMeshSpec`) for native NVIDIA Warp BVH ray tracing and visualization, and
synthesizes physically coherent N-channel RIRs with shared housing filters (C4)
and deterministic geometric onset slicing (C5).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pyroomacoustics as pra
from scipy.signal import butter, iirpeak, sosfilt, tf2sos

from hlrir.sim.config import populate_rt_args
from hlrir.envs.geometry import (
    OrientedBox,
    point_in_room_air,
    rot2d,
    sample_free_box_pose,
    sample_free_point,
)
from hlrir.envs.materials import make_material, safe_resample_material
from hlrir.envs.schema import (
    EnvironmentScene,
    MicArraySpec,
    RobotMeshSpec,
    SourceSpec,
)
from hlrir.envs.stl_robot import (
    BUILTIN_ROBOT_ASSETS,
    RobotMeshAsset,
    load_robot_mesh,
)

ROBOT_LAYOUTS: tuple[str, ...] = (
    "head_ring",
    "head_and_chest",
    "dorsal_ring",
    "mast_ring",
    "top_ring",
    "bottom_ring",
    "base_ring",
    "perimeter",
    "front_linear",
)

DIRECTIVITY_PATTERNS: tuple[str, ...] = (
    "omni",
    "subcardioid",
    "cardioid",
    "hypercardioid",
    "figure8",
)

_CARDIOID_GAIN: dict[str, float] = {
    "subcardioid": 0.70,
    "cardioid": 0.50,
    "hypercardioid": 0.25,
    "figure8": 0.00,
}


def make_mic_directivity(
    pattern: str | None,
    azimuth_rad: float = 0.0,
    colatitude_rad: float = float(np.pi / 2.0),
):
    """Build a `pra.directivities.CardioidFamily` or `None` for fast omni path.

    Passing `None` instead of `Omnidirectional()` keeps the fast omnidirectional
    histogram path in hybrid RT+ISM.
    """
    if pattern is None or pattern == "omni":
        return None
    if pattern not in _CARDIOID_GAIN:
        raise ValueError(
            f"Unknown directivity pattern {pattern!r}; expected one of {DIRECTIVITY_PATTERNS}"
        )
    from pyroomacoustics.directivities import CardioidFamily, DirectionVector

    return CardioidFamily(
        orientation=DirectionVector(
            azimuth=float(azimuth_rad), colatitude=float(colatitude_rad), degrees=False
        ),
        p=_CARDIOID_GAIN[pattern],
    )


@dataclass(frozen=True)
class RobotProfile:
    """Metadata descriptor for a built-in STL / parametric / MuJoCo Menagerie robot model."""

    name: str
    title: str
    n_mics_range: tuple[int, int]
    layouts: tuple[str, ...]
    default_3d_layout: str = "head_and_chest"
    default_directivity: str = "omni"
    housing_filter: str = "metal_cavity"
    keyframe: str = "stand"
    category: str = "humanoid"  # humanoid | quadruped | amr | rover | uav | manipulator
    placement_mode: str = "floor"  # floor | hover | tabletop
    z_clearance_range: tuple[float, float] = (0.003, 0.003)
    min_clearance_m: float = 0.36
    description: str = ""


ROBOT_PROFILES: dict[str, RobotProfile] = {
    "unitree_g1": RobotProfile(
        name="unitree_g1",
        title="Unitree G1 Humanoid (MuJoCo Menagerie)",
        n_mics_range=(2, 8),
        layouts=("head_ring", "head_and_chest", "perimeter", "front_linear"),
        default_3d_layout="head_and_chest",
        default_directivity="subcardioid",
        housing_filter="metal_cavity",
        keyframe="stand",
        category="humanoid",
        placement_mode="floor",
        z_clearance_range=(0.003, 0.003),
        min_clearance_m=0.36,
        description=(
            "Full CAD STL Unitree G1 29-DOF humanoid from google-deepmind/mujoco_menagerie "
            "(bundled locally, 35 link STLs, 1.32 m stand pose)."
        ),
    ),
    "unitree_h1": RobotProfile(
        name="unitree_h1",
        title="Unitree H1 Humanoid (MuJoCo Menagerie)",
        n_mics_range=(4, 8),
        layouts=("head_and_chest", "head_ring", "perimeter", "front_linear"),
        default_3d_layout="head_and_chest",
        default_directivity="subcardioid",
        housing_filter="metal_cavity",
        keyframe="stand",
        category="humanoid",
        placement_mode="floor",
        z_clearance_range=(0.003, 0.003),
        min_clearance_m=0.40,
        description="Full-size 1.80 m Unitree H1 humanoid CAD model from MuJoCo Menagerie.",
    ),
    "unitree_go2": RobotProfile(
        name="unitree_go2",
        title="Unitree Go2 Quadruped (MuJoCo Menagerie)",
        n_mics_range=(4, 8),
        layouts=("dorsal_ring", "perimeter", "front_linear"),
        default_3d_layout="dorsal_ring",
        default_directivity="subcardioid",
        housing_filter="ip67_membrane",
        keyframe="home",
        category="quadruped",
        placement_mode="floor",
        z_clearance_range=(0.003, 0.003),
        min_clearance_m=0.42,
        description="Unitree Go2 quadruped CAD model with dorsal mic ring & hip actuator egos.",
    ),
    "boston_dynamics_spot": RobotProfile(
        name="boston_dynamics_spot",
        title="Boston Dynamics Spot (MuJoCo Menagerie)",
        n_mics_range=(4, 8),
        layouts=("dorsal_ring", "perimeter", "front_linear"),
        default_3d_layout="dorsal_ring",
        default_directivity="subcardioid",
        housing_filter="ip67_membrane",
        keyframe="home",
        category="quadruped",
        placement_mode="floor",
        z_clearance_range=(0.003, 0.003),
        min_clearance_m=0.46,
        description="Boston Dynamics Spot quadruped CAD model with dorsal payload mic array.",
    ),
    "anybotics_anymal_c": RobotProfile(
        name="anybotics_anymal_c",
        title="ANYbotics ANYmal C (MuJoCo Menagerie)",
        n_mics_range=(4, 8),
        layouts=("dorsal_ring", "perimeter", "front_linear"),
        default_3d_layout="dorsal_ring",
        default_directivity="subcardioid",
        housing_filter="ip67_membrane",
        keyframe="standing",
        category="quadruped",
        placement_mode="floor",
        z_clearance_range=(0.003, 0.003),
        min_clearance_m=0.46,
        description="ANYbotics ANYmal C industrial quadruped CAD model.",
    ),
    "hello_robot_stretch_3": RobotProfile(
        name="hello_robot_stretch_3",
        title="Hello Robot Stretch 3 (MuJoCo Menagerie)",
        n_mics_range=(4, 8),
        layouts=("mast_ring", "perimeter", "head_ring"),
        default_3d_layout="mast_ring",
        default_directivity="omni",
        housing_filter="metal_cavity",
        keyframe="home",
        category="amr",
        placement_mode="floor",
        z_clearance_range=(0.003, 0.003),
        min_clearance_m=0.38,
        description="Hello Robot Stretch 3 wheeled domestic/indoor mobile manipulator.",
    ),
    "google_robot": RobotProfile(
        name="google_robot",
        title="Google Robot Mobile Manipulator (MuJoCo Menagerie)",
        n_mics_range=(4, 8),
        layouts=("mast_ring", "perimeter", "head_ring"),
        default_3d_layout="mast_ring",
        default_directivity="omni",
        housing_filter="ip67_membrane",
        keyframe="home",
        category="amr",
        placement_mode="floor",
        z_clearance_range=(0.003, 0.003),
        min_clearance_m=0.48,
        description="Google Robot wheeled mobile manipulator with elevated head/mast mic array.",
    ),
    "skydio_x2": RobotProfile(
        name="skydio_x2",
        title="Skydio X2 Quadrotor UAV (MuJoCo Menagerie)",
        n_mics_range=(4, 8),
        layouts=("bottom_ring", "top_ring", "perimeter"),
        default_3d_layout="bottom_ring",
        default_directivity="cardioid",
        housing_filter="foam_windscreen",
        keyframe="hover",
        category="uav",
        placement_mode="hover",
        z_clearance_range=(1.15, 2.40),
        min_clearance_m=0.40,
        description="Skydio X2 hovering quadrotor UAV with foam windscreen & 4 spatial rotor egos.",
    ),
    "bitcraze_crazyflie_2": RobotProfile(
        name="bitcraze_crazyflie_2",
        title="Bitcraze Crazyflie 2 Nano-UAV (MuJoCo Menagerie)",
        n_mics_range=(4, 6),
        layouts=("bottom_ring", "top_ring"),
        default_3d_layout="bottom_ring",
        default_directivity="cardioid",
        housing_filter="foam_windscreen",
        keyframe="hover",
        category="uav",
        placement_mode="hover",
        z_clearance_range=(1.00, 2.20),
        min_clearance_m=0.25,
        description="Bitcraze Crazyflie 2 micro indoor quadrotor UAV with 4 spatial rotor egos.",
    ),
    "franka_emika_panda": RobotProfile(
        name="franka_emika_panda",
        title="Franka Emika Panda Arm (MuJoCo Menagerie)",
        n_mics_range=(4, 6),
        layouts=("base_ring", "front_linear"),
        default_3d_layout="base_ring",
        default_directivity="subcardioid",
        housing_filter="flush_boundary",
        keyframe="home",
        category="manipulator",
        placement_mode="tabletop",
        z_clearance_range=(0.76, 0.90),
        min_clearance_m=0.30,
        description="Franka Emika Panda 7-DOF manipulator anchored on USD tabletop surfaces or pedestal.",
    ),
}

ROBOT_FORM_FACTORS: tuple[str, ...] = tuple(ROBOT_PROFILES.keys())
DEFAULT_ROBOT_MODEL: str = "unitree_g1"


def resolve_robot_profile(source: str | Path) -> RobotProfile | None:
    """Resolve a built-in `RobotProfile` directly or via MuJoCo Menagerie archetype mapping."""
    s = str(source).strip()
    if s in ROBOT_PROFILES:
        return ROBOT_PROFILES[s]
    from hlrir.envs.menagerie import infer_menagerie_archetype

    arch = infer_menagerie_archetype(s)
    return ROBOT_PROFILES.get(arch) if arch else None


def sample_perimeter_points(n_mics: int, L: float, W: float, offset: float) -> np.ndarray:
    """Place `n_mics` evenly around a rectangular `(L, W)` perimeter in local XY."""
    lx, ly = L + 2.0 * offset, W + 2.0 * offset
    perim = 2.0 * (lx + ly)
    dists = np.linspace(0.0, perim, n_mics, endpoint=False)
    local_xy = []
    for d in dists:
        if d < ly / 2.0:
            local_xy.append([lx / 2.0, d])
        elif d < ly / 2.0 + lx:
            local_xy.append([lx / 2.0 - (d - ly / 2.0), ly / 2.0])
        elif d < ly / 2.0 + lx + ly:
            local_xy.append([-lx / 2.0, ly / 2.0 - (d - ly / 2.0 - lx)])
        elif d < ly / 2.0 + 2.0 * lx + ly:
            local_xy.append([-lx / 2.0 + (d - 1.5 * ly - lx), -ly / 2.0])
        else:
            local_xy.append([lx / 2.0, -ly / 2.0 + (d - 1.5 * ly - 2.0 * lx)])
    return np.asarray(local_xy, dtype=float)


def _ring_xy(n_mics: int, radius: float, offset_angle: float = 0.0) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, n_mics, endpoint=False) + offset_angle
    return np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)


HOUSING_FILTER_PRESETS: tuple[str, ...] = (
    "metal_cavity",
    "foam_windscreen",
    "ip67_membrane",
    "flush_boundary",
)


@dataclass
class HousingFilterSpec:
    """Per-robot physical mic housing / windscreen / membrane filter parameters.

    Sampled ONCE per robot (C4 fix) and applied identically to event, noise, and ego paths.
    """

    fs: int
    base_f_res: float
    base_q: float
    base_gain: float
    base_cutoff: float
    ch_f_res: list[float]
    ch_cutoff: list[float]
    preset: str = "metal_cavity"
    base_hp_hz: float = 0.0
    ch_hp_hz: list[float] | None = None

    def apply(self, rirs: np.ndarray) -> np.ndarray:
        """Apply channel-matched housing/port filters to `(N, L)` float32 RIRs."""
        out = np.asarray(rirs, dtype=np.float32).copy()
        n_mics = out.shape[0]
        if len(self.ch_f_res) != n_mics:
            raise ValueError(
                f"HousingFilterSpec has {len(self.ch_f_res)} channels, got RIRs with {n_mics}"
            )
        nyq = self.fs / 2.0
        for ch in range(n_mics):
            sig_ch = out[ch]
            if self.ch_hp_hz is not None and self.ch_hp_hz[ch] > 1.0:
                sos_hp = butter(
                    2, min(0.45 * nyq, self.ch_hp_hz[ch]) / nyq, btype="high", output="sos"
                )
                sig_ch = sosfilt(sos_hp, sig_ch)
            if self.base_gain > 0.0:
                b_peak, a_peak = iirpeak(self.ch_f_res[ch] / nyq, self.base_q)
                sig_ch = sig_ch + self.base_gain * sosfilt(tf2sos(b_peak, a_peak), sig_ch)
            sos_lp = butter(2, self.ch_cutoff[ch] / nyq, btype="low", output="sos")
            out[ch] = sosfilt(sos_lp, sig_ch).astype(np.float32)
        return out


# Backward-compatible alias
CavityFilterSpec = HousingFilterSpec


def sample_housing_filter(
    n_mics: int,
    fs: int,
    rng: np.random.Generator,
    preset: str = "metal_cavity",
) -> HousingFilterSpec:
    """Sample physically consistent housing/port filters for `n_mics` mics."""
    if preset not in HOUSING_FILTER_PRESETS:
        raise ValueError(
            f"Unknown housing filter preset {preset!r}; expected one of {HOUSING_FILTER_PRESETS}"
        )
    nyq = fs / 2.0
    if preset == "foam_windscreen":
        base_f_res = float(rng.uniform(2200.0, min(4200.0, 0.40 * fs)))
        base_q = float(rng.uniform(1.0, 1.8))
        base_gain = float(rng.uniform(0.0, 0.15))
        base_cutoff = float(rng.uniform(0.45 * nyq, 0.72 * nyq))
        base_hp = float(rng.uniform(120.0, 240.0))
    elif preset == "ip67_membrane":
        base_f_res = float(rng.uniform(1800.0, min(3500.0, 0.35 * fs)))
        base_q = float(rng.uniform(1.2, 2.2))
        base_gain = float(rng.uniform(0.15, 0.40))
        base_cutoff = float(rng.uniform(0.38 * nyq, 0.62 * nyq))
        base_hp = float(rng.uniform(80.0, 150.0))
    elif preset == "flush_boundary":
        base_f_res = float(rng.uniform(3500.0, min(7000.0, 0.44 * fs)))
        base_q = float(rng.uniform(1.0, 2.0))
        base_gain = float(rng.uniform(0.18, 0.45))
        base_cutoff = float(rng.uniform(0.78 * nyq, 0.94 * nyq))
        base_hp = 0.0
    else:  # metal_cavity
        base_f_res = float(rng.uniform(2800.0, min(5800.0, 0.42 * fs)))
        base_q = float(rng.uniform(1.8, 4.0))
        base_gain = float(rng.uniform(0.25, 0.75))
        base_cutoff = float(rng.uniform(0.68 * nyq, 0.92 * nyq))
        base_hp = 0.0

    ch_f_res = [
        min(0.95 * nyq, base_f_res * float(rng.uniform(0.96, 1.04)))
        for _ in range(n_mics)
    ]
    ch_cutoff = [
        min(0.96 * nyq, base_cutoff * float(rng.uniform(0.96, 1.04)))
        for _ in range(n_mics)
    ]
    ch_hp_hz = (
        [base_hp * float(rng.uniform(0.94, 1.06)) for _ in range(n_mics)]
        if base_hp > 0.0
        else None
    )
    return HousingFilterSpec(
        fs=fs,
        base_f_res=base_f_res,
        base_q=base_q,
        base_gain=base_gain,
        base_cutoff=base_cutoff,
        ch_f_res=ch_f_res,
        ch_cutoff=ch_cutoff,
        preset=preset,
        base_hp_hz=base_hp,
        ch_hp_hz=ch_hp_hz,
    )


def sample_cavity_filter(
    n_mics: int, fs: int, rng: np.random.Generator
) -> HousingFilterSpec:
    """Backward-compatible wrapper for `sample_housing_filter(..., preset='metal_cavity')`."""
    return sample_housing_filter(n_mics, fs, rng, preset="metal_cavity")


def _robust_earliest_onset(rirs: np.ndarray, threshold_ratio: float = 0.25) -> int:
    """Fallback onset detector when geometric `t_min_s` is not available."""
    n_mics = rirs.shape[0]
    argmax_onsets = [int(np.argmax(np.abs(rirs[ch]))) for ch in range(n_mics)]
    earliest_peak = min(argmax_onsets)

    global_peak = float(np.max(np.abs(rirs))) + 1e-12
    thresh_onsets: list[int] = []
    for ch in range(n_mics):
        abs_r = np.abs(rirs[ch])
        ch_peak = float(np.max(abs_r))
        if ch_peak < 0.05 * global_peak:
            continue
        above = np.where(abs_r >= threshold_ratio * ch_peak)[0]
        if above.size > 0:
            thresh_onsets.append(int(above[0]))

    if not thresh_onsets:
        return earliest_peak
    earliest_thresh = min(thresh_onsets)
    if earliest_peak - earliest_thresh <= 160:
        return earliest_thresh
    return earliest_peak


def _resolve_geometric_onset(
    rirs: np.ndarray, fs: int, t_min_s: float | None, direct_samples: int
) -> int:
    """Resolve earliest array-wide onset preserving `fdl2` pre-ringing for LOS & NLOS."""
    max_len = rirs.shape[1]
    if t_min_s is None or not np.isfinite(t_min_s) or t_min_s < 0.0:
        return _robust_earliest_onset(rirs)

    fdl2 = int(pra.constants.get("frac_delay_length")) // 2
    onset_geom = min(max(0, int(round(t_min_s * fs))), max(0, max_len - 1))
    after = np.abs(rirs[:, onset_geom:])
    if after.size == 0:
        return onset_geom
    global_peak = float(np.max(after))
    if global_peak <= 0.0:
        return onset_geom
    win_peak = float(np.max(after[:, :direct_samples]))
    if win_peak >= 0.15 * global_peak:
        return onset_geom

    arrivals = []
    for ch in range(rirs.shape[0]):
        above = np.where(after[ch] >= 0.05 * global_peak)[0]
        if above.size > 0:
            arrivals.append(int(above[0]))
    if not arrivals:
        return onset_geom
    return max(onset_geom, onset_geom + min(arrivals) - fdl2)


def process_mono_rir(
    raw_rir: np.ndarray,
    fs: int,
    *,
    t_min_s: float | None = None,
    direct_ms: float = 5.0,
) -> tuple[np.ndarray, float]:
    """Process a mono RIR with C5 geometric onset alignment & NLOS-safe normalization."""
    rir = np.asarray(raw_rir, dtype=np.float32)
    if rir.size == 0:
        return np.zeros(1, dtype=np.float32), 0.0
    fdl2 = int(pra.constants.get("frac_delay_length")) // 2
    if t_min_s is not None and np.isfinite(t_min_s) and t_min_s >= 0.0:
        direct_samples = max(1, fdl2 + int(round((direct_ms / 1000.0) * fs)))
        onset = _resolve_geometric_onset(rir[None, :], fs, t_min_s, direct_samples)
    else:
        onset = _robust_earliest_onset(rir[None, :])
        direct_samples = max(1, int(round((direct_ms / 1000.0) * fs)))

    rir = rir[onset:]
    direct_energy = float(np.sum(rir[:direct_samples].astype(np.float64) ** 2)) + 1e-12
    reverb_energy = float(np.sum(rir[direct_samples:].astype(np.float64) ** 2)) + 1e-12
    drr_db = float(10.0 * np.log10(direct_energy / reverb_energy))

    total_energy = direct_energy + reverb_energy
    norm_energy = direct_energy if direct_energy >= 1e-4 * total_energy else total_energy
    rir = (rir / np.sqrt(norm_energy)).astype(np.float32)

    peak = float(np.max(np.abs(rir))) + 1e-12
    valid = np.where(np.abs(rir) >= peak * 1e-3)[0]
    rir = rir[: valid[-1] + 1] if len(valid) > 0 else rir[:1]
    return rir, drr_db


def process_n_ch_rir(
    raw_rirs_list: list[np.ndarray],
    fs: int,
    rng: np.random.Generator | None = None,
    *,
    apply_cavity: bool = True,
    cavity_spec: HousingFilterSpec | None = None,
    direct_window_ms: float = 9.0,
    aperture_m: float | None = None,
    c: float = 343.0,
    t_min_s: float | None = None,
) -> np.ndarray:
    """Process N-channel RIRs preserving exact ITDs, ILDs, and sinc pre-ringing."""
    n_mics = len(raw_rirs_list)
    max_len = max(len(r) for r in raw_rirs_list)
    rirs = np.zeros((n_mics, max_len), dtype=np.float32)
    for ch, r in enumerate(raw_rirs_list):
        rirs[ch, : len(r)] = np.asarray(r, dtype=np.float32)

    if apply_cavity:
        if cavity_spec is None:
            if rng is None:
                raise ValueError("Provide either cavity_spec or rng when apply_cavity=True")
            cavity_spec = sample_cavity_filter(n_mics, fs, rng)
        rirs = cavity_spec.apply(rirs)

    if aperture_m is not None and aperture_m > 0.0 and c > 0.0:
        direct_window_ms = max(float(direct_window_ms), 1000.0 * float(aperture_m) / float(c) + 4.5)
    direct_samples = max(1, int(round((direct_window_ms / 1000.0) * fs)))
    earliest_onset = _resolve_geometric_onset(rirs, fs, t_min_s, direct_samples)
    rirs = rirs[:, earliest_onset:]

    direct_mean_e = float(
        np.mean(np.sum(rirs[:, :direct_samples].astype(np.float64) ** 2, axis=1))
    )
    total_mean_e = float(np.mean(np.sum(rirs.astype(np.float64) ** 2, axis=1)))
    norm_e = direct_mean_e if direct_mean_e >= 1e-4 * total_mean_e else total_mean_e
    direct_rms = float(np.sqrt(norm_e)) + 1e-8
    rirs = (rirs / direct_rms).astype(np.float32)

    peak = float(np.max(np.abs(rirs))) + 1e-12
    active = np.where(np.max(np.abs(rirs), axis=0) >= peak * 1e-3)[0]
    return rirs[:, : active[-1] + 1] if len(active) > 0 else rirs[:, :1]


# ---------------------------------------------------------------------------
# General-purpose STL-adaptive mic & ego layout computation
# ---------------------------------------------------------------------------

def _compute_stl_mic_local_coords(
    asset: RobotMeshAsset,
    n_mics: int,
    layout: str,
    offset: float = 0.015,
) -> tuple[np.ndarray, float | None]:
    """Derive surface-hugging local 3D mic coordinates automatically from any STL asset."""
    H = asset.height
    z0 = asset.bounds_min[2]

    # Upper crown / head section (top 14% of height)
    top_lo, top_hi, top_r, top_ctr = asset.slice_bounds(0.86, 0.99)
    # Mid-upper torso / body section (62%..82% of height)
    mid_lo, mid_hi, mid_r, mid_ctr = asset.slice_bounds(0.62, 0.82)

    head_ring_r = max(0.05, top_r + offset + 0.015)
    head_z = z0 + 0.93 * H
    chest_z = z0 + 0.78 * H
    perim_z = z0 + 0.72 * H

    mid_l = max(0.08, float(mid_hi[0] - mid_lo[0]))
    mid_w = max(0.08, float(mid_hi[1] - mid_lo[1]))
    top_w = max(0.06, float(top_hi[1] - top_lo[1]))

    if layout == "dorsal_ring":
        d_lo, d_hi, _, d_ctr = asset.slice_bounds(0.60, 0.98)
        d_l = max(0.08, float(d_hi[0] - d_lo[0]))
        d_w = max(0.08, float(d_hi[1] - d_lo[1]))
        r = max(0.055, min(0.11, 0.42 * min(d_l, d_w)))
        xy = _ring_xy(n_mics, r) + d_ctr[None, :]
        return np.column_stack([xy, np.full(n_mics, z0 + H + offset + 0.008)]), round(r, 4)

    if layout == "mast_ring":
        m_lo, m_hi, m_r, m_ctr = asset.slice_bounds(0.84, 0.99)
        r = max(0.055, m_r + offset + 0.012)
        xy = _ring_xy(n_mics, r) + m_ctr[None, :]
        return np.column_stack([xy, np.full(n_mics, z0 + 0.92 * H)]), round(r, 4)

    if layout == "top_ring":
        t_lo, t_hi, t_r, t_ctr = asset.slice_bounds(0.35, 0.80)
        r = max(0.055, min(0.14, 0.72 * t_r))
        xy = _ring_xy(n_mics, r) + t_ctr[None, :]
        return np.column_stack([xy, np.full(n_mics, z0 + H + offset + 0.006)]), round(r, 4)

    if layout == "bottom_ring":
        # Underslung UAV array tucked beneath central avionics pod & clear of front gimbal
        L, W, _ = asset.size_lwh
        r = max(0.065, min(0.11, 0.20 * min(L, W)))
        xy = _ring_xy(n_mics, r) + np.array([[-0.015, 0.0]])
        return np.column_stack([xy, np.full(n_mics, z0 + 0.018)]), round(r, 4)

    if layout == "base_ring":
        b_lo, b_hi, b_r, b_ctr = asset.slice_bounds(0.04, 0.18)
        r = max(0.08, 0.86 * b_r)
        xy = _ring_xy(n_mics, r) + b_ctr[None, :]
        return np.column_stack([xy, np.full(n_mics, z0 + 0.178 * H)]), round(r, 4)

    if layout == "front_linear":
        span = min(top_w * 0.85, max(0.025 * (n_mics - 1), 0.06))
        ys = np.array([top_ctr[1]]) if n_mics == 1 else np.linspace(
            top_ctr[1] - 0.5 * span, top_ctr[1] + 0.5 * span, n_mics
        )
        xs = np.full(n_mics, float(top_hi[0]) + offset + 0.008)
        zs = np.full(n_mics, z0 + 0.95 * H)
        return np.column_stack([xs, ys, zs]), None

    if layout == "perimeter":
        perim_xy = sample_perimeter_points(n_mics, mid_l, mid_w, offset + 0.012)
        perim_xy[:, 0] += float(mid_ctr[0])
        perim_xy[:, 1] += float(mid_ctr[1])
        return np.column_stack([perim_xy, np.full(n_mics, perim_z)]), None

    if layout == "head_and_chest" and n_mics >= 2:
        n_head = max(1, n_mics // 2)
        n_chest = n_mics - n_head
        h_xy = _ring_xy(n_head, head_ring_r) + top_ctr[None, :]
        # Keep chest mics strictly clear of arms by focusing on the front chest center
        chest_span = min(mid_w * 0.45, max(0.03 * (n_chest - 1), 0.06))
        c_ys = np.array([mid_ctr[1]]) if n_chest == 1 else np.linspace(
            mid_ctr[1] - 0.5 * chest_span, mid_ctr[1] + 0.5 * chest_span, n_chest
        )
        c_xy = np.column_stack([np.full(n_chest, float(mid_hi[0]) + offset + 0.012), c_ys])
        local_xy = np.vstack([h_xy, c_xy])
        zs = np.concatenate([np.full(n_head, head_z), np.full(n_chest, chest_z)])
        return np.column_stack([local_xy, zs]), round(head_ring_r, 4)

    # head_ring (default planar layout)
    h_xy = _ring_xy(n_mics, head_ring_r) + top_ctr[None, :]
    return np.column_stack([h_xy, np.full(n_mics, head_z)]), round(head_ring_r, 4)


def _compute_stl_ego_local_sources(
    asset: RobotMeshAsset, profile: RobotProfile | None = None
) -> list[tuple[str, list[float]]]:
    """Place physically grounded form-factor ego-noise sources strictly outside the CAD mesh."""
    prof = profile if profile is not None else resolve_robot_profile(asset.name)
    cat = prof.category if prof is not None else "humanoid"
    L, W, H = asset.size_lwh
    z0 = asset.bounds_min[2]

    if cat == "quadruped":
        b_lo, b_hi, _, b_ctr = asset.slice_bounds(0.55, 0.92)
        return [
            ("ego_body_fan", [float(b_lo[0]) - 0.028, float(b_ctr[1]), z0 + 0.80 * H]),
            ("ego_hip_front", [float(b_hi[0]) - 0.06, float(b_hi[1]) + 0.028, z0 + 0.66 * H]),
            ("ego_hip_rear", [float(b_lo[0]) + 0.06, float(b_lo[1]) - 0.028, z0 + 0.66 * H]),
        ]
    if cat == "amr":
        l_lo, l_hi, _, l_ctr = asset.slice_bounds(0.08, 0.42)
        return [
            ("ego_drive_motor_l", [float(l_ctr[0]), float(l_hi[1]) + 0.028, z0 + 0.12]),
            ("ego_drive_motor_r", [float(l_ctr[0]), float(l_lo[1]) - 0.028, z0 + 0.12]),
            ("ego_compute_fan", [float(l_lo[0]) - 0.030, float(l_ctr[1]), z0 + 0.28 * H]),
        ]
    if cat == "rover":
        l_lo, l_hi, _, l_ctr = asset.slice_bounds(0.05, 0.72)
        return [
            ("ego_drive_motor", [float(l_lo[0]) - 0.024, float(l_ctr[1]), z0 + 0.05]),
            ("ego_vacuum_blower", [float(l_ctr[0]), float(l_hi[1]) + 0.024, z0 + 0.06]),
        ]
    if cat == "uav":
        rx, ry = 0.34 * L, 0.34 * W
        zr = z0 + H + 0.022
        return [
            ("ego_rotor_fl", [rx, ry, zr]),
            ("ego_rotor_fr", [rx, -ry, zr]),
            ("ego_rotor_rl", [-rx, ry, zr]),
            ("ego_rotor_rr", [-rx, -ry, zr]),
        ]
    if cat == "manipulator":
        b_lo, _, _, b_ctr = asset.slice_bounds(0.04, 0.18)
        return [
            ("ego_base_fan", [float(b_lo[0]) - 0.026, float(b_ctr[1]), z0 + 0.07]),
            ("ego_arm_servo", [0.02, 0.095, z0 + 0.48 * H]),
        ]

    upper_lo, _, _, upper_ctr = asset.slice_bounds(0.68, 0.84)
    lower_lo, _, _, lower_ctr = asset.slice_bounds(0.48, 0.62)
    return [
        (
            "ego_torso_fan",
            [float(upper_lo[0]) - 0.030, float(upper_ctr[1]), z0 + 0.77 * H],
        ),
        (
            "ego_pelvis_actuator",
            [float(lower_lo[0]) - 0.030, float(lower_ctr[1]), z0 + 0.55 * H],
        ),
    ]


def _build_robot_link_boxes(
    asset: RobotMeshAsset,
    center_xy: tuple[float, float],
    yaw_rad: float,
    z_offset: float,
) -> list[OrientedBox]:
    """Compute tight per-link world `OrientedBox` bounds directly from full CAD parts."""
    R = rot2d(yaw_rad)
    cxy = np.asarray(center_xy, dtype=float)
    boxes: list[OrientedBox] = []
    for part in asset.parts:
        lo = part.bounds_min
        hi = part.bounds_max
        ctr_loc = 0.5 * (lo + hi)
        sz = np.maximum(hi - lo, 1e-4)
        ctr_w_xy = ctr_loc[:2] @ R.T + cxy
        is_head = "head" in part.name.lower() or "turret" in part.name.lower()
        p_kind = "robot_turret" if is_head else "robot_chassis"
        obs_name = f"robot_{part.name}" if not part.name.startswith("robot_") else part.name
        boxes.append(
            OrientedBox(
                name=obs_name,
                kind=p_kind,
                center=(float(ctr_w_xy[0]), float(ctr_w_xy[1]), float(ctr_loc[2] + z_offset)),
                size=(float(sz[0]), float(sz[1]), float(sz[2])),
                yaw_rad=float(yaw_rad),
                material_name="robot_rubber_tire" if part.material_hint in ("black", "rubber", "dark") else "robot_chassis_metal",
            )
        )
    return boxes


def _ensure_point_outside_robot(
    pt_world: np.ndarray,
    center_xy: np.ndarray,
    scene: EnvironmentScene,
    robot_boxes: Sequence[OrientedBox],
    step_m: float = 0.008,
    max_steps: int = 24,
) -> np.ndarray:
    """Guarantee a mic or ego point lies strictly in free air outside all robot STL links."""
    p = np.asarray(pt_world, dtype=float).copy()
    rad = p[:2] - center_xy
    r_norm = float(np.linalg.norm(rad))
    direction = (rad / r_norm) if r_norm > 1e-6 else np.array([1.0, 0.0], dtype=float)
    for _ in range(max_steps):
        if point_in_room_air(
            p,
            scene.spec.footprint_xy,
            scene.spec.height,
            scene.spec.obstacles,
            pad=0.004,
            robot_boxes=robot_boxes,
        ):
            return p
        p[:2] += direction * step_m
    return p


def attach_robot_array(
    scene: EnvironmentScene,
    rng: np.random.Generator,
    *,
    n_mics: int | None = None,
    layout: str | None = None,
    robot_center_xy: tuple[float, float] | None = None,
    yaw_rad: float | None = None,
    add_ego_source: bool = True,
    add_event_noise_sources: bool = True,
    src_z_range: tuple[float, float] | None = None,
    wall_margin: float = 0.30,
    min_src_mic_dist: float = 0.60,
    adapt_ray_tracing: bool = True,
    support_surfaces: list[tuple[np.ndarray, float, float]] | None = None,
    form_factor: str | Path = DEFAULT_ROBOT_MODEL,
    robot_stl: str | Path | None = None,
    directivity: str | None = None,
    housing_filter: str | None = None,
    n_events: int = 1,
    keyframe: str = "stand",
    mesh_scale: float = 1.0,
    mic_local_positions: np.ndarray | Sequence[Sequence[float]] | None = None,
    ego_local_positions: Sequence[tuple[str, Sequence[float]]] | None = None,
) -> dict:
    """Load any CAD STL / MuJoCo Menagerie robot, place it collision-free, and attach N mics.

    Modifies `scene.room` and `scene.spec` in-place (before `compute_rir()`),
    stores the full CAD STL mesh on `scene.spec.robot_mesh` for native NVIDIA Warp
    BVH ray tracing and `hlrir.viz` rendering, and configures Warp ray-tracing
    parameters without building any proxy hull walls.
    """
    if n_events < 1:
        raise ValueError(f"n_events must be >= 1, got {n_events}")

    model_source = robot_stl if robot_stl is not None else form_factor
    profile = resolve_robot_profile(model_source)
    eff_keyframe = profile.keyframe if (profile is not None and keyframe == "stand") else keyframe

    # Load full CAD STL / parametric / MJCF asset (auto-scale down only if ceiling is lower than robot height)
    asset = load_robot_mesh(model_source, keyframe=eff_keyframe, scale=mesh_scale)
    max_allowed_h = max(0.30, scene.spec.height - 0.14)
    if asset.height > max_allowed_h:
        fit_scale = float(mesh_scale) * (max_allowed_h / asset.height)
        asset = load_robot_mesh(model_source, keyframe=eff_keyframe, scale=fit_scale)

    if mic_local_positions is not None:
        mic_local_override = np.asarray(mic_local_positions, dtype=float)
        if mic_local_override.ndim != 2 or mic_local_override.shape[1] != 3:
            raise ValueError(
                f"mic_local_positions must have shape (N, 3), got {mic_local_override.shape}"
            )
        n_mics = int(mic_local_override.shape[0])
        layout = layout or "custom"
    else:
        mic_local_override = None
        if n_mics is None:
            lo_m, hi_m = profile.n_mics_range if profile is not None else (2, 8)
            n_mics = int(rng.integers(lo_m, hi_m + 1))
        if n_mics < 1:
            raise ValueError("n_mics must be >= 1")
        if layout in ("3d", "auto"):
            layout = profile.default_3d_layout if profile is not None else "head_and_chest"
        elif layout is None:
            avail = profile.layouts if profile is not None else ROBOT_LAYOUTS
            layout = str(rng.choice(list(avail)))
        elif layout not in ROBOT_LAYOUTS:
            raise ValueError(f"Unknown layout {layout!r}; expected one of {ROBOT_LAYOUTS}")

    eff_directivity = (
        directivity
        if directivity not in (None, "auto")
        else (profile.default_directivity if profile is not None else "omni")
    )
    eff_filter = (
        housing_filter
        if housing_filter not in (None, "auto")
        else (profile.housing_filter if profile is not None else "metal_cavity")
    )
    has_dir_mics = eff_directivity not in (None, "omni")

    offset = 0.015
    L, W, H = asset.size_lwh
    if profile is not None and profile.z_clearance_range[1] > 0.01:
        z_hi_cap = max(0.003, scene.spec.height - H - 0.18)
        z_lo = min(profile.z_clearance_range[0], z_hi_cap)
        z_hi = min(profile.z_clearance_range[1], z_hi_cap)
        floor_gap = float(rng.uniform(z_lo, z_hi)) if z_hi > z_lo + 1e-4 else float(z_lo)
    else:
        floor_gap = 0.003
    pad_xy = max(0.08, 2.0 * offset + 0.04)
    fp_lwh = (L + 2.0 * pad_xy, W + 2.0 * pad_xy, H + offset)

    if robot_center_xy is None:
        (cx, cy), yaw = sample_free_box_pose(
            rng,
            scene.spec.footprint_xy,
            scene.spec.height,
            fp_lwh,
            z_bottom=floor_gap,
            obstacles=scene.spec.obstacles,
            wall_margin=max(0.20, min(wall_margin, 0.35)),
            obstacle_margin=0.20,
            yaw_rad=yaw_rad,
        )
    else:
        cx, cy = float(robot_center_xy[0]), float(robot_center_xy[1])
        yaw = float(yaw_rad) if yaw_rad is not None else float(rng.uniform(0.0, 2.0 * np.pi))

    R = rot2d(yaw)
    center_xy = np.array([cx, cy], dtype=float)

    chassis_mat = make_material(
        "robot_chassis_metal", rng, scattering=(0.15, 0.35), jitter=0.10
    )
    dark_mat = make_material(
        "robot_rubber_tire", rng, scattering=(0.22, 0.42), jitter=0.10
    )

    # 1. Derive tight per-link bounds directly from full CAD parts (zero proxy walls in room.walls)
    robot_part_boxes = _build_robot_link_boxes(asset, (cx, cy), yaw, floor_gap)
    body_parts = [b.name for b in robot_part_boxes]

    # Preserve exact sampled & resampled per-group materials on RobotMeshSpec for Warp BVH
    if scene.room.is_multi_band:
        n_bands = len(scene.room.octave_bands.centers)
        for mat_obj in (chassis_mat, dark_mat):
            if len(mat_obj.absorption_coeffs) != n_bands:
                safe_resample_material(mat_obj, scene.room.octave_bands, is_open=False)

    part_materials = {
        "metal": {
            "name": "robot_chassis_metal",
            "absorption": [float(v) for v in np.atleast_1d(chassis_mat.absorption_coeffs)],
            "scattering": [float(v) for v in np.atleast_1d(chassis_mat.scattering_coeffs)],
        },
        "dark": {
            "name": "robot_rubber_tire",
            "absorption": [float(v) for v in np.atleast_1d(dark_mat.absorption_coeffs)],
            "scattering": [float(v) for v in np.atleast_1d(dark_mat.scattering_coeffs)],
        },
    }

    # Record full CAD STL asset metadata (traced directly on Warp BVH)
    scene.spec.robot_mesh = RobotMeshSpec(
        name=asset.name,
        source_path=asset.source_path,
        center_xy=(cx, cy),
        yaw_rad=yaw,
        z_offset=floor_gap,
        size_lwh=(round(L, 4), round(W, 4), round(H, 4)),
        total_cad_triangles=asset.total_triangles,
        keyframe=asset.keyframe,
        part_names=[p.name for p in asset.parts],
        part_materials=part_materials,
        asset=asset,
    )

    # 2. Compute STL-local mic coordinates & ego sources, then transform to world
    if mic_local_override is not None:
        mic_local = mic_local_override
        ring_radius = None
    else:
        mic_local, ring_radius = _compute_stl_mic_local_coords(asset, n_mics, layout, offset=offset)

    mic_world_xy = mic_local[:, :2] @ R.T + center_xy
    mic_coords = np.column_stack([mic_world_xy, mic_local[:, 2] + floor_gap])

    if add_ego_source:
        ego_local_list = (
            [(str(lbl), [float(v) for v in pos]) for lbl, pos in ego_local_positions]
            if ego_local_positions is not None
            else _compute_stl_ego_local_sources(asset, profile=profile)
        )
        ego_sources: list[tuple[str, list[float]]] = []
        for lbl, epos in ego_local_list:
            ew_xy = np.asarray(epos[:2], dtype=float) @ R.T + center_xy
            ego_sources.append((lbl, [float(ew_xy[0]), float(ew_xy[1]), float(epos[2]) + floor_gap]))
    else:
        ego_sources = []

    min_mic_ego_dist = (
        min(
            float(np.min(np.linalg.norm(mic_coords - np.asarray(ep, dtype=float)[None, :], axis=1)))
            for _, ep in ego_sources
        )
        if ego_sources
        else None
    )

    # 3. Configure Warp ray-tracing parameters
    if adapt_ray_tracing:
        populate_rt_args(
            scene.room,
            is_semi_outdoor=scene.spec.is_semi_outdoor,
            is_robot=True,
            min_room_span=float(min(scene.spec.room_dim)),
            min_chassis_dim=max(0.18, min(L, W)),
            min_mic_ego_dist=min_mic_ego_dist,
            has_directional_mics=has_dir_mics,
            energy_thres=1e-6,
        )
    scene.room.simulator_state["ism_done"] = False
    scene.room.simulator_state["rt_done"] = False
    scene.room.simulator_state["rir_done"] = False

    # 4. Guarantee every mic & ego point sits strictly in free air outside every STL link
    for m in range(n_mics):
        mic_coords[m] = _ensure_point_outside_robot(
            mic_coords[m], center_xy, scene, robot_part_boxes
        )
        mic_coords[m, 2] = float(np.clip(mic_coords[m, 2], 0.03, scene.spec.height - 0.05))
    for i, (lbl, ep) in enumerate(ego_sources):
        safe_ep = _ensure_point_outside_robot(
            np.asarray(ep, dtype=float), center_xy, scene, robot_part_boxes
        )
        safe_ep[2] = float(np.clip(safe_ep[2], 0.03, scene.spec.height - 0.05))
        ego_sources[i] = (lbl, [float(v) for v in safe_ep])

    # 5. Attach microphones
    dir_meta: list[dict] | None = None
    if has_dir_mics:
        dir_meta = []
        for m in range(n_mics):
            az = float(np.arctan2(mic_coords[m, 1] - cy, mic_coords[m, 0] - cx))
            d_obj = make_mic_directivity(
                eff_directivity, azimuth_rad=az, colatitude_rad=float(np.pi / 2.0)
            )
            scene.room.add_microphone([float(v) for v in mic_coords[m]], directivity=d_obj)
            dir_meta.append(
                {
                    "pattern": eff_directivity,
                    "azimuth_rad": round(az, 4),
                    "colatitude_rad": round(float(np.pi / 2.0), 4),
                }
            )
    else:
        for m in range(n_mics):
            scene.room.add_microphone([float(v) for v in mic_coords[m]])

    aperture_m = (
        float(np.max(np.linalg.norm(mic_coords[:, None, :] - mic_coords[None, :, :], axis=2)))
        if n_mics >= 2
        else 0.0
    )

    scene.spec.mic_array = MicArraySpec(
        positions=mic_coords.astype(float),
        layout=layout,
        n_mics=n_mics,
        form_factor=asset.name,
        housing_filter=eff_filter,
        aperture_m=round(aperture_m, 4),
        directivities=dir_meta,
        body_parts=body_parts,
        robot_center_xy=(cx, cy),
        yaw_rad=yaw,
        chassis_lwh=(round(L, 4), round(W, 4), round(H, 4)),
        chassis_z_clearance=round(floor_gap, 4),
        ring_radius=ring_radius,
    )

    # 6. Add event, noise, and ego sources in free air
    z_bounds = src_z_range or (0.5, min(2.5, scene.spec.height - 0.5))
    mic_pts = [mic_coords[m] for m in range(n_mics)]
    event_src = None
    noise_src = None
    event_srcs: list[list[float]] = []

    if add_event_noise_sources:
        all_avoid_obs = list(scene.spec.obstacles) + list(robot_part_boxes)

        def _pick_source(min_dist_to: list) -> list[float]:
            if support_surfaces:
                for _ in range(len(support_surfaces) * 3):
                    sp, zlo, zhi = support_surfaces[int(rng.integers(0, len(support_surfaces)))]
                    xs, ys = sp[:, 0], sp[:, 1]
                    em = min(
                        wall_margin,
                        0.25 * min(float(xs.max() - xs.min()), float(ys.max() - ys.min())),
                    )
                    try:
                        return sample_free_point(
                            rng,
                            sp,
                            scene.spec.height,
                            (zlo, zhi),
                            all_avoid_obs,
                            wall_margin=max(0.15, em),
                            obstacle_margin=0.18,
                            min_dist_to=min_dist_to,
                            min_dist=min_src_mic_dist,
                        )
                    except RuntimeError:
                        continue
            return sample_free_point(
                rng,
                scene.spec.footprint_xy,
                scene.spec.height,
                z_bounds,
                all_avoid_obs,
                wall_margin=wall_margin,
                obstacle_margin=0.18,
                min_dist_to=min_dist_to,
                min_dist=min_src_mic_dist,
            )

        event_src = _pick_source(mic_pts)
        noise_src = _pick_source(mic_pts + [event_src])
        event_srcs = [event_src]
        for _k in range(1, n_events):
            try:
                ev_k = _pick_source(mic_pts + event_srcs + [noise_src])
            except RuntimeError:
                ev_k = _pick_source(mic_pts)
            event_srcs.append(ev_k)

        scene.room.add_source(event_src)
        scene.spec.sources.append(
            SourceSpec(
                index=len(scene.room.sources) - 1,
                role="event",
                position=tuple(event_src),
                label="Target event",
            )
        )
        scene.room.add_source(noise_src)
        scene.spec.sources.append(
            SourceSpec(
                index=len(scene.room.sources) - 1,
                role="noise",
                position=tuple(noise_src),
                label="Background noise",
            )
        )
        for k, ev_k in enumerate(event_srcs[1:], start=1):
            scene.room.add_source(ev_k)
            scene.spec.sources.append(
                SourceSpec(
                    index=len(scene.room.sources) - 1,
                    role="event",
                    position=tuple(ev_k),
                    label=f"Target event {k}",
                )
            )

    for lbl, ep in ego_sources:
        scene.room.add_source(ep)
        scene.spec.sources.append(
            SourceSpec(
                index=len(scene.room.sources) - 1,
                role="ego",
                position=tuple(ep),
                label=lbl,
            )
        )

    scene.populate_geometry_acoustics()

    return {
        "n_mics": n_mics,
        "n_events": len(event_srcs),
        "form_factor": asset.name,
        "robot_source": asset.source_path,
        "total_cad_triangles": asset.total_triangles,
        "array_layout": layout,
        "chassis_lwh": [round(L, 4), round(W, 4), round(H, 4)],
        "chassis_z_clearance": round(floor_gap, 4),
        "yaw_deg": round(float(np.degrees(yaw)), 1),
        "robot_center": [round(cx, 3), round(cy, 3)],
        "mic_coords": mic_coords,
        "event_src": event_src,
        "event_srcs": event_srcs,
        "noise_src": noise_src,
        "ego_src": ego_sources[0][1] if ego_sources else None,
        "ego_sources": ego_sources,
    }
