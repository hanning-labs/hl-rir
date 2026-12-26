"""Robot N-microphone array overlay, obstacle-aware placement, and RIR DSP.

Fixes every critical geometry & acoustic issue documented in `docs/rir-env-sanity-check.md`:
  - C1: Chassis AND turret boxes are rotated by `yaw_rad` via `OrientedBox`.
  - C2: Chassis & turret use closed 6-face inward-normal (= air-outward) walls.
  - C3: Chassis has realistic wheel clearance `z_clear ~ U(0.06, 0.10) m` with
        bottom face included (`skip_bottom=False`); `ego_src` sits in open air
        underneath and couples naturally into the room acoustics.
  - C4: `CavityFilterSpec` is sampled ONCE per robot and shared across event,
        noise, and ego paths (eliminating per-path spectral coloration shortcuts).
  - C5 & M5: Deterministic geometric onset slicing (`t_min_s`) preserves 100% of
        `fdl2` fractional-delay sinc pre-ringing and prevents late-reflection
        lock-on; direct normalization window widened to `9.0 ms`.
  - H2 & H4 & H5: Caps `receiver_radius <= 0.20 m`, caps `max_order <= 2` when
        polygonal obstacle walls are present, enforces exact polygon/OBB bounds
        (zero corridor clipping), and enforces strict min source-mic clearance.
  - L3: `top_ring_turret` enforces `ring_radius >= max(0.85 * turret_w, ...)` for
        generous turret-corner clearance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyroomacoustics as pra
from scipy.signal import butter, iirpeak, sosfilt, tf2sos

from hlrir.envs.geometry import (
    OrientedBox,
    OrientedPrism,
    append_obstacle_to_room,
    append_prism_to_room,
    configure_room_ray_tracing,
    rebuild_room_engine,
    rot2d,
    sample_free_box_pose,
    sample_free_point,
)
from hlrir.envs.materials import make_material
from hlrir.envs.schema import (
    EnvironmentScene,
    MicArraySpec,
    SourceSpec,
)

ROBOT_LAYOUTS: tuple[str, ...] = (
    "top_ring_turret",
    "perimeter_faces",
    "front_linear_bar",
    "turret_and_perimeter",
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

    Passing `None` instead of `Omnidirectional()` keeps `libroom`'s fast
    omnidirectional histogram (~5x faster in hybrid RT+ISM).
    """
    if pattern is None or pattern == "omni":
        return None
    if pattern not in _CARDIOID_GAIN:
        raise ValueError(
            f"Unknown directivity pattern {pattern!r}; expected one of {DIRECTIVITY_PATTERNS}"
        )
    from pyroomacoustics.directivities import CardioidFamily, DirectionVector

    return CardioidFamily(
        orientation=DirectionVector(azimuth=float(azimuth_rad), colatitude=float(colatitude_rad), degrees=False),
        p=_CARDIOID_GAIN[pattern],
    )


@dataclass(frozen=True)
class RobotProfile:
    """Metadata descriptor for a robotics form factor."""

    name: str
    title: str
    n_mics_range: tuple[int, int]
    layouts: tuple[str, ...]
    default_3d_layout: str = ""
    default_directivity: str = "omni"
    housing_filter: str = "metal_cavity"
    description: str = ""


ROBOT_PROFILES: dict[str, RobotProfile] = {
    "wheeled_amr": RobotProfile(
        name="wheeled_amr",
        title="Wheeled AMR / Service Box",
        n_mics_range=(2, 8),
        layouts=("top_ring_turret", "perimeter_faces", "front_linear_bar", "turret_and_perimeter"),
        default_3d_layout="turret_and_perimeter",
        default_directivity="omni",
        housing_filter="metal_cavity",
        description="Mid-height wheeled ground robot chassis (0.30-0.75 m) with optional central LiDAR turret.",
    ),
    "floor_vacuum_puck": RobotProfile(
        name="floor_vacuum_puck",
        title="Floor Vacuum Puck",
        n_mics_range=(2, 6),
        layouts=("top_ring", "top_ring_and_bumper"),
        default_3d_layout="top_ring_and_bumper",
        default_directivity="omni",
        housing_filter="flush_boundary",
        description="Low-profile 0.09-0.13 m octagonal floor puck with suction + front brush underbody ego.",
    ),
    "humanoid": RobotProfile(
        name="humanoid",
        title="Humanoid Robot",
        n_mics_range=(2, 8),
        layouts=("head_binaural_ring", "head_and_chest", "forehead_linear"),
        default_3d_layout="head_and_chest",
        default_directivity="subcardioid",
        housing_filter="metal_cavity",
        description="Bipedal legs+torso+head composite (ear-height 1.15-1.75 m) with rear torso fan + pelvis ego.",
    ),
    "quadruped": RobotProfile(
        name="quadruped",
        title="Quadruped Robot Dog",
        n_mics_range=(2, 8),
        layouts=("dorsal_perimeter", "spine_linear", "nose_cluster", "dorsal_and_belly"),
        default_3d_layout="dorsal_and_belly",
        default_directivity="omni",
        housing_filter="ip67_membrane",
        description="High-clearance floating narrow body (0.32-0.55 m underbody) with 4 corner hip-actuator ego sources.",
    ),
    "tall_service_column": RobotProfile(
        name="tall_service_column",
        title="Tall Service / Hospital Column Bot",
        n_mics_range=(2, 8),
        layouts=("top_crown_ring", "screen_front_bar", "dual_tier_column"),
        default_3d_layout="dual_tier_column",
        default_directivity="cardioid",
        housing_filter="metal_cavity",
        description="Tall octagonal column scatterer (0.95-1.38 m) with base drive + upper rear compute-fan ego.",
    ),
    "quadrotor_uav": RobotProfile(
        name="quadrotor_uav",
        title="Quadrotor / UAV Drone",
        n_mics_range=(4, 8),
        layouts=("belly_ring", "3d_tetra", "top_mast"),
        default_3d_layout="3d_tetra",
        default_directivity="omni",
        housing_filter="foam_windscreen",
        description="3D airborne fuselage (1.4-9.0 m) with 4 arm-tip rotor ego sources.",
    ),
    "heavy_forklift_amr": RobotProfile(
        name="heavy_forklift_amr",
        title="Heavy Warehouse Forklift / AMR",
        n_mics_range=(4, 8),
        layouts=("overhead_guard_quad", "mast_plus_rear", "perimeter_heavy"),
        default_3d_layout="mast_plus_rear",
        default_directivity="omni",
        housing_filter="ip67_membrane",
        description="Large counterbalance steel body + vertical mast (up to 2.2 m aperture) with traction + hydraulic ego.",
    ),
    "tabletop_cobot": RobotProfile(
        name="tabletop_cobot",
        title="Tabletop Cobot / Workcell Arm",
        n_mics_range=(2, 8),
        layouts=("workcell_table_ring", "pedestal_collar", "overhead_gantry", "gantry_and_table"),
        default_3d_layout="gantry_and_table",
        default_directivity="omni",
        housing_filter="flush_boundary",
        description="Workcell bench + articulated base/arm with shoulder servo + wrist gripper ego.",
    ),
    "outdoor_delivery_rover": RobotProfile(
        name="outdoor_delivery_rover",
        title="Outdoor Sidewalk Delivery Rover",
        n_mics_range=(2, 8),
        layouts=("mast_crown", "mast_plus_bumper"),
        default_3d_layout="mast_plus_bumper",
        default_directivity="cardioid",
        housing_filter="ip67_membrane",
        description="Rugged box + tall 0.75 m sensor mast decoupling outward cardioids from wheel-hub motors.",
    ),
}

ROBOT_FORM_FACTORS: tuple[str, ...] = tuple(ROBOT_PROFILES.keys())


def sample_perimeter_points(n_mics: int, L: float, W: float, offset: float) -> np.ndarray:
    """Place `n_mics` evenly around the rectangular chassis perimeter in local XY."""
    lx, ly = L + 2.0 * offset, W + 2.0 * offset
    perim = 2.0 * (lx + ly)
    dists = np.linspace(0.0, perim, n_mics, endpoint=False)
    local_xy = []
    for d in dists:
        if d < ly / 2.0:  # Front-right half (+X face)
            local_xy.append([lx / 2.0, d])
        elif d < ly / 2.0 + lx:  # Left face (+Y face)
            local_xy.append([lx / 2.0 - (d - ly / 2.0), ly / 2.0])
        elif d < ly / 2.0 + lx + ly:  # Rear face (-X face)
            local_xy.append([-lx / 2.0, ly / 2.0 - (d - ly / 2.0 - lx)])
        elif d < ly / 2.0 + 2.0 * lx + ly:  # Right face (-Y face)
            local_xy.append([-lx / 2.0 + (d - 1.5 * ly - lx), -ly / 2.0])
        else:  # Front-left half (+X face)
            local_xy.append([lx / 2.0, -ly / 2.0 + (d - 1.5 * ly - 2.0 * lx)])
    return np.asarray(local_xy, dtype=float)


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
    Supports presets: `metal_cavity` (default), `foam_windscreen`, `ip67_membrane`,
    and `flush_boundary`.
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
                sos_hp = butter(2, min(0.45 * nyq, self.ch_hp_hz[ch]) / nyq, btype="high", output="sos")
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
    else:  # metal_cavity (original default)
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
    """Resolve earliest array-wide onset preserving `fdl2` pre-ringing for LOS & NLOS.

    - LOS / near-LOS (any channel reaches >= 15% of global peak within `direct_samples`
      of `onset_geom = int(round(t_min_s * fs))`): returns exact `onset_geom` (C5).
    - Deep NLOS (walls/racks/corners block straight-line arrival completely):
      anchors to the earliest physical wavefront arrival (`>= 5%` of peak) minus
      `fdl2` so exact inter-channel ITDs & pre-ringing are preserved and direct-RMS
      normalization never divides by zero-energy silence!
    """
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

    # Deep NLOS: find earliest channel reaching >= 5% of global peak after onset_geom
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
    """Process N-channel RIRs preserving exact ITDs, ILDs, and sinc pre-ringing.

    1. Applies shared housing cavity resonance + mesh low-pass (`cavity_spec`
       ensures event/noise/ego share identical physical mics — C4 fix).
    2. Aligns all N channels deterministically to `int(round(t_min_s * fs))`
       on LOS/near-LOS paths (C5 fix) and to the earliest wavefront `- fdl2` on
       deep NLOS paths, preserving exact inter-channel ITDs and `fdl2` pre-ringing.
    3. Normalizes by array-wide direct RMS over `direct_window_ms` (default 9 ms,
       automatically scaled up to `1000 * aperture_m / c + 4.5 ms` for wide arrays).
    4. Trims trailing silence below -60 dB relative to array peak.
    """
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


def attach_robot_array(
    scene: EnvironmentScene,
    rng: np.random.Generator,
    *,
    n_mics: int | None = None,
    layout: str | None = None,
    robot_center_xy: tuple[float, float] | None = None,
    yaw_rad: float | None = None,
    chassis_lwh: tuple[float, float, float] | None = None,
    add_ego_source: bool = True,
    add_event_noise_sources: bool = True,
    src_z_range: tuple[float, float] | None = None,
    wall_margin: float = 0.30,
    min_src_mic_dist: float = 0.60,
    adapt_ray_tracing: bool = True,
    support_surfaces: list[tuple[np.ndarray, float, float]] | None = None,
    form_factor: str = "wheeled_amr",
    directivity: str | None = None,
    housing_filter: str | None = None,
    n_events: int = 1,
) -> dict:
    """Attach a rotated robot chassis + N-mic array (+ sources) to an `EnvironmentScene`.

    Modifies `scene.room` and `scene.spec` in-place (before `compute_rir()`),
    rebuilding the C++ libroom engine so ray tracing and polygonal ISM both see
    the rotated chassis and turret.
    """
    if n_events < 1:
        raise ValueError(f"n_events must be >= 1, got {n_events}")
    if form_factor not in ROBOT_PROFILES:
        raise ValueError(
            f"Unknown form_factor {form_factor!r}; expected one of {ROBOT_FORM_FACTORS}"
        )
    profile = ROBOT_PROFILES[form_factor]
    if layout == "3d":
        layout = profile.default_3d_layout
    eff_directivity = directivity if directivity is not None else profile.default_directivity
    eff_filter = housing_filter if housing_filter is not None else profile.housing_filter
    has_dir_mics = eff_directivity not in (None, "omni")
    if form_factor != "wheeled_amr":
        from hlrir.envs.form_factors import FORM_FACTOR_BUILDERS

        if n_mics is None:
            lo_m, hi_m = profile.n_mics_range
            n_mics = int(rng.integers(lo_m, hi_m + 1))
        if n_mics < 1:
            raise ValueError("n_mics must be >= 1")
        if layout is None:
            layout = str(rng.choice(list(profile.layouts)))

        # Conservative bounding footprint for collision-free placement
        fp_map = {
            "floor_vacuum_puck": (0.42, 0.42, 0.14),
            "humanoid": (0.38, 0.50, 1.62),
            "quadruped": (1.10, 0.46, 0.82),
            "tall_service_column": (0.64, 0.64, 1.48),
            "quadrotor_uav": (0.85, 0.85, 0.35),
            "heavy_forklift_amr": (2.05, 1.25, 2.25),
            "tabletop_cobot": (1.28, 0.88, 1.48),
            "outdoor_delivery_rover": (0.90, 0.70, 1.55),
        }
        fp_lwh = fp_map.get(form_factor, (0.90, 0.70, 0.80))
        z_bot = 0.015 if form_factor == "floor_vacuum_puck" else (1.35 if form_factor == "quadrotor_uav" else 0.05)
        if form_factor == "quadrotor_uav" and z_bot + fp_lwh[2] + 0.25 > scene.spec.height:
            z_bot = max(0.20, 0.5 * (scene.spec.height - fp_lwh[2]))
        if form_factor == "heavy_forklift_amr":
            room_x, room_y, room_z = scene.spec.room_dim
            scale = min(1.0, (0.55 * min(room_x, room_y)) / max(fp_lwh[0], fp_lwh[1]), max(0.35, (room_z - 0.30) / fp_lwh[2]))
            if scale < 1.0:
                fp_lwh = (fp_lwh[0] * scale, fp_lwh[1] * scale, fp_lwh[2] * scale)
        if robot_center_xy is None:
            (cx, cy), yaw = sample_free_box_pose(
                rng,
                scene.spec.footprint_xy,
                scene.spec.height,
                fp_lwh,
                z_bottom=z_bot,
                obstacles=scene.spec.obstacles,
                wall_margin=max(0.20, min(wall_margin, 0.35)),
                obstacle_margin=0.20,
                yaw_rad=yaw_rad,
            )
        else:
            cx, cy = float(robot_center_xy[0]), float(robot_center_xy[1])
            yaw = float(yaw_rad) if yaw_rad is not None else float(rng.uniform(0.0, 2.0 * np.pi))

        chassis_mat = make_material(
            "robot_chassis_metal", rng, scattering=(0.15, 0.35), jitter=0.10
        )
        offset = 0.015
        mic_coords, ego_sources, ff_meta = FORM_FACTOR_BUILDERS[form_factor](
            scene, rng, cx, cy, yaw, n_mics, layout, chassis_mat, offset
        )
        if not add_ego_source:
            ego_sources = []

        min_mic_ego_dist = (
            min(
                float(np.min(np.linalg.norm(mic_coords - np.asarray(ep, dtype=float)[None, :], axis=1)))
                for _, ep in ego_sources
            )
            if ego_sources
            else None
        )
        if adapt_ray_tracing:
            configure_room_ray_tracing(
                scene.room,
                is_semi_outdoor=scene.spec.is_semi_outdoor,
                is_robot=True,
                min_room_span=float(min(scene.spec.room_dim)),
                min_chassis_dim=float(ff_meta["min_chassis_dim"]),
                min_mic_ego_dist=min_mic_ego_dist,
                has_directional_mics=has_dir_mics,
                energy_thres=1e-6,
            )
        rebuild_room_engine(scene.room)

        dir_meta: list[dict] | None = None
        if has_dir_mics:
            dir_meta = []
            for m in range(n_mics):
                az = float(np.arctan2(mic_coords[m, 1] - cy, mic_coords[m, 0] - cx))
                d_obj = make_mic_directivity(eff_directivity, azimuth_rad=az, colatitude_rad=float(np.pi / 2.0))
                scene.room.add_microphone([float(v) for v in mic_coords[m]], directivity=d_obj)
                dir_meta.append({"pattern": eff_directivity, "azimuth_rad": round(az, 4), "colatitude_rad": round(float(np.pi / 2.0), 4)})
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
            layout=ff_meta["layout"],
            n_mics=n_mics,
            form_factor=form_factor,
            housing_filter=eff_filter,
            aperture_m=round(aperture_m, 4),
            directivities=dir_meta,
            body_parts=list(ff_meta.get("body_parts", ["robot_chassis"])),
            robot_center_xy=(cx, cy),
            yaw_rad=yaw,
            chassis_lwh=ff_meta.get("chassis_lwh"),
            chassis_z_clearance=ff_meta.get("chassis_z_clearance"),
            ring_radius=ff_meta.get("ring_radius"),
        )

        z_bounds = src_z_range or (0.5, min(2.5, scene.spec.height - 0.5))
        mic_pts = [mic_coords[m] for m in range(n_mics)]
        event_src = None
        noise_src = None
        if add_event_noise_sources:
            def _pick_ff_src(min_dist_to: list) -> list[float]:
                if support_surfaces:
                    for _ in range(len(support_surfaces) * 3):
                        sp, zlo, zhi = support_surfaces[int(rng.integers(0, len(support_surfaces)))]
                        xs, ys = sp[:, 0], sp[:, 1]
                        em = min(wall_margin, 0.25 * min(float(xs.max() - xs.min()), float(ys.max() - ys.min())))
                        try:
                            return sample_free_point(
                                rng, sp, scene.spec.height, (zlo, zhi), scene.spec.obstacles,
                                wall_margin=max(0.15, em), obstacle_margin=0.18,
                                min_dist_to=min_dist_to, min_dist=min_src_mic_dist,
                            )
                        except RuntimeError:
                            continue
                return sample_free_point(
                    rng, scene.spec.footprint_xy, scene.spec.height, z_bounds, scene.spec.obstacles,
                    wall_margin=wall_margin, obstacle_margin=0.18,
                    min_dist_to=min_dist_to, min_dist=min_src_mic_dist,
                )

            event_src = _pick_ff_src(mic_pts)
            noise_src = _pick_ff_src(mic_pts + [event_src])
            event_srcs: list[list[float]] = [event_src]
            for _k in range(1, n_events):
                try:
                    ev_k = _pick_ff_src(mic_pts + event_srcs + [noise_src])
                except RuntimeError:
                    ev_k = _pick_ff_src(mic_pts)
                event_srcs.append(ev_k)

            scene.room.add_source(event_src)
            scene.spec.sources.append(SourceSpec(index=len(scene.room.sources) - 1, role="event", position=tuple(event_src), label="Target event"))
            scene.room.add_source(noise_src)
            scene.spec.sources.append(SourceSpec(index=len(scene.room.sources) - 1, role="noise", position=tuple(noise_src), label="Background noise"))
            for k, ev_k in enumerate(event_srcs[1:], start=1):
                scene.room.add_source(ev_k)
                scene.spec.sources.append(SourceSpec(index=len(scene.room.sources) - 1, role="event", position=tuple(ev_k), label=f"Target event {k}"))
        else:
            event_srcs = []

        for lbl, ep in ego_sources:
            scene.room.add_source(ep)
            scene.spec.sources.append(SourceSpec(index=len(scene.room.sources) - 1, role="ego", position=tuple(ep), label=lbl))

        scene.populate_geometry_acoustics()
        return {
            "n_mics": n_mics,
            "n_events": len(event_srcs),
            "form_factor": form_factor,
            "array_layout": ff_meta["layout"],
            "chassis_lwh": list(ff_meta.get("chassis_lwh") or (0.0, 0.0, 0.0)),
            "chassis_z_clearance": ff_meta.get("chassis_z_clearance"),
            "yaw_deg": round(float(np.degrees(yaw)), 1),
            "robot_center": [round(cx, 3), round(cy, 3)],
            "mic_coords": mic_coords,
            "event_src": event_src,
            "event_srcs": event_srcs,
            "noise_src": noise_src,
            "ego_src": ego_sources[0][1] if ego_sources else None,
            "ego_sources": ego_sources,
        }

    if n_mics is None:
        n_mics = int(rng.integers(2, 9))
    if n_mics < 1:
        raise ValueError("n_mics must be >= 1")

    if layout is None:
        if n_mics == 1:
            layout = str(rng.choice(["top_ring_turret", "perimeter_faces"]))
        else:
            layout = str(
                rng.choice(
                    ["top_ring_turret", "perimeter_faces", "front_linear_bar"],
                    p=[0.55, 0.30, 0.15],
                )
            )
    if layout not in ROBOT_LAYOUTS:
        raise ValueError(f"Unknown layout {layout!r}; expected one of {ROBOT_LAYOUTS}")

    if chassis_lwh is not None:
        L, W, H = (float(chassis_lwh[0]), float(chassis_lwh[1]), float(chassis_lwh[2]))
    else:
        L = float(rng.uniform(0.45, 0.90))
        W = float(rng.uniform(0.35, 0.70))
        H = float(rng.uniform(0.30, 0.75))
    z_clear = float(rng.uniform(0.06, 0.10))
    body_h = max(0.18, H - z_clear)
    z_top = z_clear + body_h
    offset = 0.015  # 1.5 cm mic proud offset outside chassis
    gap = 0.004     # 4 mm inter-part clearance (prevents coplanar faces in libroom)
    floor_gap = 0.003

    # Realistic two-tier AMR dimensions strictly inside the (L, W, z_top) envelope
    bumper_d = float(np.clip(0.06 * L, 0.028, 0.042))
    wheel_w = float(min(np.clip(0.11 * W, 0.040, 0.064), max(0.025, 0.20 * W)))
    lower_h = max(0.09, min(0.42 * body_h, 0.22))
    z_lower_top = z_clear + lower_h
    upper_z0 = z_lower_top + gap
    upper_h = max(0.08, z_top - upper_z0)

    base_l = max(0.18, L - bumper_d - gap)
    base_cx = -0.5 * (bumper_d + gap)
    base_w = max(0.12, W - 2.0 * (wheel_w + gap))

    wheel_h = max(0.04, min(max(0.10, 0.22 * L), z_lower_top - floor_gap - 0.012))
    wheel_l = min(0.17, max(0.08, 1.08 * wheel_h), max(0.06, 0.36 * base_l))
    wheel_x = min(0.28 * base_l, max(0.02, 0.5 * base_l - 0.5 * wheel_l - 0.015))
    wheel_y = 0.5 * base_w + gap + 0.5 * wheel_w
    wheel_cz = floor_gap + 0.5 * wheel_h

    bumper_w = min(W * 0.88, base_w + 1.1 * wheel_w)
    bumper_h = max(0.055, min(0.68 * lower_h, 0.12))
    bumper_cx = 0.5 * L - 0.5 * bumper_d
    bumper_cz = z_clear + 0.5 * bumper_h

    upper_l = 0.88 * L
    upper_w = 0.94 * W
    upper_cx = -0.025 * L
    upper_cz = upper_z0 + 0.5 * upper_h

    bar_span = min(upper_w * 0.82, max(0.04 * (n_mics - 1), 0.12))
    visor_d = 0.018
    visor_w = (
        min(upper_w * 0.88, max(0.56 * upper_w, bar_span + 0.03))
        if layout == "front_linear_bar"
        else 0.56 * upper_w
    )
    visor_h = min(0.085, 0.40 * upper_h)
    visor_cx = upper_cx + 0.5 * upper_l + gap + 0.5 * visor_d
    visor_cz = upper_z0 + 0.62 * upper_h
    visor_x_front = visor_cx + 0.5 * visor_d

    turret_w: float | None = None
    turret_h: float | None = None
    ring_radius: float | None = None
    total_h = z_top + offset
    if layout in ("top_ring_turret", "turret_and_perimeter"):
        tw_hi = min(0.15, 0.34 * min(upper_l, upper_w))
        tw_lo = min(0.10, max(0.06, tw_hi - 0.01))
        turret_w = float(rng.uniform(tw_lo, max(tw_lo + 1e-4, tw_hi)))
        th_hi = min(0.16, max(0.10, 0.26 * body_h))
        th_lo = min(0.09, max(0.06, th_hi - 0.01))
        turret_h = float(rng.uniform(th_lo, max(th_lo + 1e-4, th_hi)))
        total_h = z_top + gap + turret_h + offset

    # Exact yaw-aware polygon & obstacle containment (H4 fix)
    fp_lwh = (L + 2.0 * offset, W + 2.0 * offset, total_h - floor_gap)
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

    chassis_mat = make_material(
        "robot_chassis_metal",
        rng,
        scattering=(0.15, 0.35),
        jitter=0.10,
    )
    rubber_mat = make_material(
        "robot_rubber_tire",
        rng,
        scattering=(0.25, 0.45),
        jitter=0.10,
    )
    visor_mat = make_material(
        "laminate_countertop",
        rng,
        scattering=(0.10, 0.22),
        jitter=0.08,
    )

    R = rot2d(yaw)
    center_xy = np.array([cx, cy], dtype=float)

    def _world_pt(lx: float, ly: float) -> tuple[float, float]:
        wxy = np.array([lx, ly], dtype=float) @ R.T + center_xy
        return float(wxy[0]), float(wxy[1])

    body_parts: list[str] = []

    def _add_box_part(
        name: str,
        lx: float,
        ly: float,
        lz: float,
        size: tuple[float, float, float],
        *,
        kind: str,
        role: str,
        mat: pra.Material,
        mat_name: str,
    ) -> None:
        wx, wy = _world_pt(lx, ly)
        box = OrientedBox(
            name=name,
            kind=kind,
            center=(wx, wy, lz),
            size=size,
            yaw_rad=yaw,
            material_name=mat_name,
        )
        append_obstacle_to_room(
            scene.room,
            box,
            mat,
            scene.spec.wall_tags,
            scene.spec.obstacles,
            role=role,
            material_name=mat_name,
            inward=True,
            skip_bottom=False,
        )
        body_parts.append(name)

    # 1. Stepped two-tier AMR body, 4 outboard rubber wheels, front bumper, and sensor visor
    _add_box_part(
        "robot_chassis", base_cx, 0.0, z_clear + 0.5 * lower_h, (base_l, base_w, lower_h),
        kind="robot_chassis", role="robot_chassis", mat=chassis_mat, mat_name="robot_chassis_metal",
    )
    _add_box_part(
        "robot_upper_body", upper_cx, 0.0, upper_cz, (upper_l, upper_w, upper_h),
        kind="robot_chassis", role="robot_chassis", mat=chassis_mat, mat_name="robot_chassis_metal",
    )
    _add_box_part(
        "robot_bumper_front", bumper_cx, 0.0, bumper_cz, (bumper_d, bumper_w, bumper_h),
        kind="robot_chassis", role="robot_chassis", mat=rubber_mat, mat_name="robot_rubber_tire",
    )
    for w_name, wx_loc, wy_loc in (
        ("robot_wheel_fl", base_cx + wheel_x, wheel_y),
        ("robot_wheel_fr", base_cx + wheel_x, -wheel_y),
        ("robot_wheel_rl", base_cx - wheel_x, wheel_y),
        ("robot_wheel_rr", base_cx - wheel_x, -wheel_y),
    ):
        _add_box_part(
            w_name, wx_loc, wy_loc, wheel_cz, (wheel_l, wheel_w, wheel_h),
            kind="robot_chassis", role="robot_chassis", mat=rubber_mat, mat_name="robot_rubber_tire",
        )
    _add_box_part(
        "robot_sensor_visor", visor_cx, 0.0, visor_cz, (visor_d, visor_w, visor_h),
        kind="robot_turret", role="robot_turret", mat=visor_mat, mat_name="laminate_countertop",
    )

    lower_belt_z = upper_z0 + 0.30 * upper_h

    # 2. Optional cylindrical (8-sided) LiDAR turret on riser neck + mic positions
    if layout in ("top_ring_turret", "turret_and_perimeter"):
        assert turret_w is not None and turret_h is not None
        turret_r = 0.5 * turret_w
        neck_z0 = z_top + gap
        neck_h = max(0.028, 0.36 * turret_h)
        neck_r = 0.58 * turret_r
        head_z0 = neck_z0 + neck_h + gap
        head_h = max(0.040, turret_h - neck_h - gap)
        head_z1 = head_z0 + head_h

        t_wx, t_wy = _world_pt(upper_cx, 0.0)
        for p_name, p_r, p_h, p_cz in (
            ("robot_turret_neck", neck_r, neck_h, neck_z0 + 0.5 * neck_h),
            ("robot_turret", turret_r, head_h, head_z0 + 0.5 * head_h),
        ):
            prism = OrientedPrism(
                name=p_name,
                kind="robot_turret",
                center=(t_wx, t_wy, p_cz),
                radius=p_r,
                height=p_h,
                n_sides=8,
                yaw_rad=yaw,
                material_name="robot_chassis_metal",
            )
            append_prism_to_room(
                scene.room,
                prism,
                chassis_mat,
                scene.spec.wall_tags,
                scene.spec.obstacles,
                role="robot_turret",
                material_name="robot_chassis_metal",
                inward=True,
                skip_bottom=False,
            )
            body_parts.append(p_name)

        # L3 fix: generous turret clearance (>= 0.85 * turret_w and >= turret_r + 4.5 cm)
        min_r = max(turret_w * 0.85, turret_r + 0.045)
        max_r = max(min_r + 0.008, min(upper_l, upper_w) * 0.43)
        ring_radius = float(rng.uniform(min_r, max_r))
        if layout == "turret_and_perimeter" and n_mics >= 2:
            n_top = max(1, n_mics // 2)
            n_perim = n_mics - n_top
            angles_top = np.linspace(0.0, 2.0 * np.pi, n_top, endpoint=False)
            crown_r = 0.78 * turret_r
            top_xy = np.stack(
                [upper_cx + crown_r * np.cos(angles_top), crown_r * np.sin(angles_top)],
                axis=1,
            )
            perim_xy = sample_perimeter_points(n_perim, upper_l, upper_w, offset)
            perim_xy[:, 0] += upper_cx
            local_xy = np.vstack([top_xy, perim_xy])
            world_xy = local_xy @ R.T + center_xy
            zs = np.concatenate([
                np.full(n_top, head_z1 + offset),
                np.full(n_perim, lower_belt_z),
            ])
            mic_coords = np.column_stack([world_xy, zs])
        else:
            angles = np.linspace(0.0, 2.0 * np.pi, n_mics, endpoint=False)
            local_xy = np.stack(
                [upper_cx + ring_radius * np.cos(angles), ring_radius * np.sin(angles)],
                axis=1,
            )
            world_xy = local_xy @ R.T + center_xy
            mic_coords = np.column_stack([world_xy, np.full(n_mics, z_top + offset)])

    elif layout == "front_linear_bar":
        y_offsets = np.array([0.0]) if n_mics == 1 else np.linspace(-0.5 * bar_span, 0.5 * bar_span, n_mics)
        local_xy = np.column_stack([np.full(n_mics, visor_x_front + offset), y_offsets])
        world_xy = local_xy @ R.T + center_xy
        mic_coords = np.column_stack([world_xy, np.full(n_mics, visor_cz)])

    else:  # perimeter_faces
        local_xy = sample_perimeter_points(n_mics, upper_l, upper_w, offset)
        local_xy[:, 0] += upper_cx
        world_xy = local_xy @ R.T + center_xy
        mic_coords = np.column_stack([world_xy, np.full(n_mics, lower_belt_z)])

    # Pre-sample ego source so configure_room_ray_tracing can enforce r_recv <= 0.70 * d_ego
    ego_src: list[float] | None = None
    min_mic_ego_dist: float | None = None
    if add_ego_source:
        # C3 fix: motor/drive ego-noise radiates from open underbody channel between wheels
        ego_local_xy = np.array(
            [
                base_cx + rng.uniform(-0.22 * base_l, 0.22 * base_l),
                rng.uniform(-0.28 * base_w, 0.28 * base_w),
            ],
            dtype=float,
        )
        ego_world_xy = ego_local_xy @ R.T + center_xy
        ego_z = float(rng.uniform(0.02, max(0.025, z_clear - 0.015)))
        ego_src = [float(ego_world_xy[0]), float(ego_world_xy[1]), ego_z]
        min_mic_ego_dist = float(
            np.min(np.linalg.norm(mic_coords - np.asarray(ego_src, dtype=float)[None, :], axis=1))
        )

    # 3. Configure robot-appropriate ray tracing & cap polygonal max_order <= 2 (H1, H2)
    if adapt_ray_tracing:
        spans = scene.spec.room_dim
        configure_room_ray_tracing(
            scene.room,
            is_semi_outdoor=scene.spec.is_semi_outdoor,
            is_robot=True,
            min_room_span=float(min(spans)),
            min_chassis_dim=min(L, W),
            min_mic_ego_dist=min_mic_ego_dist,
            has_directional_mics=has_dir_mics,
            energy_thres=1e-6,
        )

    # 4. Rebuild C++ libroom engine BEFORE adding mics/sources!
    rebuild_room_engine(scene.room)

    # 5. Add microphones (via add_microphone to bypass pra 0.11.1 add_microphone_array RT guard)
    dir_meta: list[dict] | None = None
    if has_dir_mics:
        dir_meta = []
        for m in range(n_mics):
            az = float(np.arctan2(mic_coords[m, 1] - cy, mic_coords[m, 0] - cx))
            d_obj = make_mic_directivity(eff_directivity, azimuth_rad=az, colatitude_rad=float(np.pi / 2.0))
            scene.room.add_microphone([float(v) for v in mic_coords[m]], directivity=d_obj)
            dir_meta.append({"pattern": eff_directivity, "azimuth_rad": round(az, 4), "colatitude_rad": round(float(np.pi / 2.0), 4)})
    else:
        for m in range(n_mics):
            scene.room.add_microphone([float(v) for v in mic_coords[m]])

    # Compute array aperture (max pairwise mic distance)
    aperture_m = 0.0
    if n_mics >= 2:
        diffs = mic_coords[:, None, :] - mic_coords[None, :, :]
        aperture_m = float(np.max(np.linalg.norm(diffs, axis=2)))

    scene.spec.mic_array = MicArraySpec(
        positions=mic_coords.astype(float),
        layout=layout,
        n_mics=n_mics,
        form_factor=form_factor,
        housing_filter=eff_filter,
        aperture_m=round(aperture_m, 4),
        directivities=dir_meta,
        body_parts=body_parts,
        robot_center_xy=(cx, cy),
        yaw_rad=yaw,
        chassis_lwh=(round(L, 4), round(W, 4), round(z_top, 4)),
        chassis_z_clearance=round(z_clear, 4),
        turret_w=round(turret_w, 4) if turret_w is not None else None,
        turret_h=round(turret_h, 4) if turret_h is not None else None,
        ring_radius=round(ring_radius, 4) if ring_radius is not None else None,
    )

    # 6. Add event, noise, and ego sources (all strictly in free air!)
    z_bounds = src_z_range or (0.5, min(2.5, scene.spec.height - 0.5))
    mic_pts = [mic_coords[m] for m in range(n_mics)]
    event_src = None
    noise_src = None

    def _pick_source(min_dist_to: list) -> list[float]:
        if support_surfaces:
            for _ in range(len(support_surfaces) * 3):
                surf_poly, z_lo, z_hi = support_surfaces[int(rng.integers(0, len(support_surfaces)))]
                xs, ys = surf_poly[:, 0], surf_poly[:, 1]
                eff_margin = min(wall_margin, 0.25 * min(float(xs.max() - xs.min()), float(ys.max() - ys.min())))
                try:
                    return sample_free_point(
                        rng,
                        surf_poly,
                        scene.spec.height,
                        (z_lo, z_hi),
                        scene.spec.obstacles,
                        wall_margin=max(0.15, eff_margin),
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
            scene.spec.obstacles,
            wall_margin=wall_margin,
            obstacle_margin=0.18,
            min_dist_to=min_dist_to,
            min_dist=min_src_mic_dist,
        )

    if add_event_noise_sources:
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
                position=(event_src[0], event_src[1], event_src[2]),
                label="Target event",
            )
        )
        scene.room.add_source(noise_src)
        scene.spec.sources.append(
            SourceSpec(
                index=len(scene.room.sources) - 1,
                role="noise",
                position=(noise_src[0], noise_src[1], noise_src[2]),
                label="Background noise",
            )
        )
        for k, ev_k in enumerate(event_srcs[1:], start=1):
            scene.room.add_source(ev_k)
            scene.spec.sources.append(
                SourceSpec(
                    index=len(scene.room.sources) - 1,
                    role="event",
                    position=(ev_k[0], ev_k[1], ev_k[2]),
                    label=f"Target event {k}",
                )
            )
    else:
        event_srcs = []

    if ego_src is not None:
        scene.room.add_source(ego_src)
        scene.spec.sources.append(
            SourceSpec(
                index=len(scene.room.sources) - 1,
                role="ego",
                position=(ego_src[0], ego_src[1], ego_src[2]),
                label="Robot ego noise",
            )
        )

    scene.populate_geometry_acoustics()

    return {
        "n_mics": n_mics,
        "n_events": len(event_srcs),
        "array_layout": layout,
        "chassis_lwh": [round(L, 3), round(W, 3), round(z_top, 3)],
        "chassis_z_clearance": round(z_clear, 3),
        "turret_w": round(turret_w, 3) if turret_w is not None else None,
        "turret_h": round(turret_h, 3) if turret_h is not None else None,
        "ring_radius": round(ring_radius, 3) if ring_radius is not None else None,
        "yaw_deg": round(float(np.degrees(yaw)), 1),
        "robot_center": [round(cx, 3), round(cy, 3)],
        "mic_coords": mic_coords,
        "event_src": event_src,
        "event_srcs": event_srcs,
        "noise_src": noise_src,
        "ego_src": ego_src,
    }
